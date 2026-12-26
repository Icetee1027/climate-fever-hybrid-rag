"""Run RAG queries and resumable human-evaluation batches."""

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time

from src.rag.citation import validate_citations
from src.rag.ollama_client import OllamaClient, OllamaError
from src.rag.prompt import ContextDoc, build_no_rag_prompt, build_rag_prompt, prepare_context_docs
from src.rag.stance import is_low_relevance_result
from src.retrieval.base import Retriever


@dataclass
class RagResponse:
    query: str
    mode: str
    status: str
    answer: str
    error_message: str | None
    model: str
    temperature: float
    top_k: int
    prompt: str
    context_docs: list[ContextDoc]
    context_meta: dict
    citation_check: dict | None
    retrieval_latency_ms: float
    generation_latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RagResponse":
        values = dict(data)
        values["context_docs"] = [doc if isinstance(doc, ContextDoc) else ContextDoc(**doc) for doc in values["context_docs"]]
        return cls(**values)


class RagPipeline:
    def __init__(self, retrievers: dict[str, Retriever], llm_client, config: dict):
        self.retrievers, self.llm_client = retrievers, llm_client
        self.config = config.get("rag", config)

    def run(self, query: str, mode: str = "rrf", top_k: int | None = None) -> RagResponse:
        if mode not in ("no_rag", "tfidf", "dense", "rrf"):
            raise ValueError(f"Unsupported mode: {mode}")
        k = self.config.get("top_k", 5) if top_k is None else top_k
        response = RagResponse(query, mode, "ok", "", None,
                               getattr(self.llm_client, "model", self.config.get("model", "llama3.1:8b")),
                               getattr(self.llm_client, "temperature", self.config.get("temperature", 0.1)),
                               k, "", [], {}, None, 0.0, 0.0)
        if mode == "no_rag":
            response.prompt = build_no_rag_prompt(query)
        else:
            start = time.perf_counter()
            results = self.retrievers[mode].search(query, top_k=k)
            response.retrieval_latency_ms = (time.perf_counter() - start) * 1000
            response.context_docs, response.context_meta = prepare_context_docs(
                results, self.config.get("max_doc_chars", 1500), self.config.get("max_context_chars", 8000))
            if not response.context_docs:
                response.status = "no_results"
                response.answer = "No retrieved evidence is available to answer the question."
                return response
            all_low_relevance = bool(results) and all(
                is_low_relevance_result(item.method, item.score, item.component_scores) for item in results
            )
            response.context_meta["low_relevance"] = all_low_relevance
            response.prompt = build_rag_prompt(query, response.context_docs, low_relevance=all_low_relevance)
        start = time.perf_counter()
        try:
            response.answer = self.llm_client.generate(response.prompt)
        except OllamaError as exc:
            response.status = "model_error"
            response.error_message = str(exc)
        finally:
            response.generation_latency_ms = (time.perf_counter() - start) * 1000
        if response.status == "ok" and mode != "no_rag":
            response.citation_check = validate_citations(response.answer, [doc.doc_id for doc in response.context_docs])
        return response


CSV_FIELDS = ["query_id", "query", "mode", "status", "answer", "provided_doc_ids", "any_truncated",
              "cited_ids", "invalid_cited_ids", "all_citations_in_context", "citation_supports_claim",
              "unsupported_major_claims", "acknowledges_insufficient_evidence", "rater_notes"]


def _csv_row(record: dict) -> dict:
    citation = record.get("citation_check") or {}
    return {"query_id": record["query_id"], "query": record["query"], "mode": record["mode"],
            "status": record["status"], "answer": record["answer"],
            "provided_doc_ids": json.dumps([doc["doc_id"] for doc in record.get("context_docs", [])], ensure_ascii=False),
            "any_truncated": record.get("context_meta", {}).get("any_truncated", False),
            "cited_ids": json.dumps(citation.get("cited_ids", []), ensure_ascii=False),
            "invalid_cited_ids": json.dumps(citation.get("invalid_cited_ids", []), ensure_ascii=False),
            "all_citations_in_context": citation.get("all_citations_in_context", ""),
            "citation_supports_claim": "", "unsupported_major_claims": "",
            "acknowledges_insufficient_evidence": "", "rater_notes": ""}


def summarize_rag_eval_jsonl(jsonl_path: str | Path, summary_json_path: str | Path | None = None,
                             seed: int | None = None) -> dict:
    """Summarize persisted evaluation records, including nested citation checks."""
    with Path(jsonl_path).open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    modes = {}
    for mode in dict.fromkeys(row["mode"] for row in records):
        rows = [row for row in records if row["mode"] == mode]
        ok = [row for row in rows if row.get("status") == "ok"]
        counts = {}
        for row in rows:
            status = row.get("status")
            counts[status] = counts.get(status, 0) + 1
        modes[mode] = {
            "n": len(rows), "status_counts": counts,
            "auto_citation_existence_rate": (sum(bool((row.get("citation_check") or {}).get("valid_cited_ids"))
                                                 for row in ok) / len(ok) if ok and mode != "no_rag" else 0.0),
            "all_citations_in_context_rate": (sum(bool((row.get("citation_check") or {}).get("all_citations_in_context", True))
                                                  for row in ok) / len(ok) if ok else 0.0),
            "invalid_citation_count": sum(len((row.get("citation_check") or {}).get("invalid_cited_ids", [])) for row in rows),
            "truncation_rate": sum(bool(row.get("truncated") or (row.get("context_meta") or {}).get("any_truncated"))
                                   for row in rows) / len(rows),
            "mean_latency_ms": round(sum(row.get("latency_ms", row.get("retrieval_latency_ms", 0.0) +
                                               row.get("generation_latency_ms", 0.0)) for row in rows) / len(rows), 2),
        }
    summary = {"num_queries": len({str(row["query_id"]) for row in records if "query_id" in row}),
               "seed": seed, "modes": modes}
    if summary_json_path is not None:
        path = Path(summary_json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def run_rag_batch_eval(queries: list[dict], modes: list[str], pipeline: RagPipeline,
                       output_jsonl: str | Path, output_csv: str | Path, top_k: int = 5) -> dict:
    jsonl_path, csv_path = Path(output_jsonl), Path(output_csv)
    records = []
    if jsonl_path.exists():
        with jsonl_path.open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
    completed = {(str(record["query_id"]), record["mode"]) for record in records}
    old_rows = {}
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as stream:
            old_rows = {(row["query_id"], row["mode"]): row for row in csv.DictReader(stream)}
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    with jsonl_path.open("a", encoding="utf-8") as stream:
        for query in queries:
            for mode in modes:
                key = (str(query["query_id"]), mode)
                if key in completed:
                    continue
                record = {"query_id": query["query_id"], **pipeline.run(query.get("text", query.get("query", "")), mode, top_k).to_dict()}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                records.append(record)
                completed.add(key)
                added += 1
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for record in records:
            row = _csv_row(record)
            previous = old_rows.get((str(record["query_id"]), record["mode"]), {})
            for field in CSV_FIELDS[-4:]:
                row[field] = previous.get(field, "")
            writer.writerow(row)
    summarize_rag_eval_jsonl(jsonl_path, jsonl_path.parent / "rag_eval_summary.json")
    return {"total_records": len(records), "new_records": added, "skipped_records": len(queries) * len(modes) - added}


def sample_test_queries(queries: list[dict], n: int = 50, seed: int = 42) -> list[dict]:
    if n < 0:
        raise ValueError("n must be nonnegative")
    return random.Random(seed).sample(queries, min(n, len(queries)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--mode", choices=["no_rag", "tfidf", "dense", "rrf"], default="rrf")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--data-dir")
    parser.add_argument("--index-dir")
    args = parser.parse_args()
    from contextlib import ExitStack
    from src.config import load_config
    config = load_config(args.config)
    cfg = config.get("rag", {})
    client = OllamaClient(cfg.get("ollama_url", "http://localhost:11434/api/generate"),
                          cfg.get("model", "llama3.1:8b"), cfg.get("temperature", 0.1),
                          cfg.get("timeout_sec", 180), cfg.get("seed"))
    with ExitStack() as stack:
        retrievers = {}
        if args.mode != "no_rag":
            from src.data.docstore import DocStore
            subset = config.get("subset_name", "")
            data_dir = Path(args.data_dir or config["paths"]["data_dir"]) / subset
            index_dir = Path(args.index_dir or config["paths"]["index_dir"]) / subset
            store_path = data_dir / "docstore.sqlite"
            if not store_path.is_file():
                parser.error(f"Document store not found: {store_path}")
            store = stack.enter_context(DocStore(store_path))
            if args.mode in ("tfidf", "rrf"):
                from src.retrieval.tfidf import TfidfRetriever
                retrievers["tfidf"] = TfidfRetriever.load(index_dir / "tfidf", store)
            if args.mode in ("dense", "rrf"):
                from src.retrieval.dense import DenseRetriever
                retrievers["dense"] = DenseRetriever.load(index_dir / "dense", store)
            if args.mode == "rrf":
                from src.retrieval.rrf import RrfRetriever
                retrievers["rrf"] = RrfRetriever(retrievers["tfidf"], retrievers["dense"], **config.get("rrf", {}))
        print(json.dumps(RagPipeline(retrievers, client, config).run(args.query, args.mode, args.top_k).to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
