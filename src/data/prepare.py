"""Prepare a reproducible Climate-FEVER subset for retrieval experiments."""

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Iterable

from src.config import load_config
from src.data.docstore import DocStore, join_title_text
from src.data.validate import validate_data
from src.retrieval.base import Document


def _load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_queries(path: str | Path) -> list[dict]:
    return _load_jsonl(path)


def load_qrels(path: str | Path) -> list[dict]:
    return _load_jsonl(path)


def select_and_split_queries(queries: Iterable[dict], qrels: Iterable[dict], max_queries: int | None,
                             seed: int, dev_ratio: float, test_ratio: float) -> tuple[list[dict], list[dict], list[dict]]:
    if not (0 <= dev_ratio <= 1 and 0 <= test_ratio <= 1 and abs(dev_ratio + test_ratio - 1) < 1e-9):
        raise ValueError("dev_ratio and test_ratio must be nonnegative and sum to 1")
    if max_queries is not None and max_queries < 0:
        raise ValueError("max_queries must be nonnegative")
    queries = sorted(queries, key=lambda query: query["query_id"])
    if max_queries is not None:
        qrel_ids = {qrel["query_id"] for qrel in qrels}
        eligible = [q for q in queries if q["query_id"] in qrel_ids]
        queries = random.Random(seed).sample(eligible, min(max_queries, len(eligible)))
        queries.sort(key=lambda query: query["query_id"])
    shuffled = queries.copy()
    random.Random(seed).shuffle(shuffled)
    dev_count = int(len(shuffled) * dev_ratio)
    return queries, shuffled[:dev_count], shuffled[dev_count:]


def sample_corpus(corpus: Iterable[dict], referenced_ids: set[str], target_size: int,
                  seed: int, separator: str = "\n\n") -> list[Document]:
    """Keep every referenced document and reservoir-sample the remaining stream."""
    if target_size < 0:
        raise ValueError("target_size must be nonnegative")
    rng = random.Random(seed)
    positives, reservoir = [], []
    negatives_seen = 0
    for row in corpus:
        title, text = row.get("title") or "", row.get("text") or ""
        doc = Document(row["_id"], title, text, join_title_text(title, text, separator))
        if doc.doc_id in referenced_ids:
            positives.append(doc)
        else:
            negatives_seen += 1
            if len(reservoir) < target_size:
                reservoir.append(doc)
            else:
                index = rng.randrange(negatives_seen)
                if index < target_size:
                    reservoir[index] = doc
    return sorted(positives + reservoir[:max(0, target_size - len(positives))], key=lambda doc: doc.doc_id)


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(config: dict, data_dir: str | Path | None = None) -> dict:
    from datasets import load_dataset

    settings = config["dataset"]
    name, seed = settings["name"], settings["seed"]
    raw_qrels = load_dataset(name, "default", split="test")
    raw_queries = load_dataset(name, "queries", split="queries")
    qrels = [{"query_id": row["query-id"], "doc_id": row["corpus-id"], "relevance": row["score"]} for row in raw_qrels]
    queries = [{"query_id": row["_id"], "text": row["text"]} for row in raw_queries]
    queries, dev, test = select_and_split_queries(queries, qrels, config.get("max_queries"), seed,
                                                   settings["dev_ratio"], settings["test_ratio"])
    selected_ids = {q["query_id"] for q in queries}
    qrels = sorted((q for q in qrels if q["query_id"] in selected_ids), key=lambda q: (q["query_id"], q["doc_id"], q["relevance"]))
    referenced = {q["doc_id"] for q in qrels}
    corpus = load_dataset(name, "corpus", split="corpus", streaming=True)
    docs = sample_corpus(corpus, referenced, config["target_corpus_size"], seed, settings["title_text_separator"])
    report = validate_data(docs, queries, qrels, dev, test)
    out = Path(data_dir if data_dir is not None else config["paths"]["data_dir"]) / config["subset_name"]
    out.mkdir(parents=True, exist_ok=True)
    with DocStore(out / "docstore.sqlite") as store:
        # Replace stale rows from earlier runs without changing the database schema.
        with store.connection:
            store.connection.execute("DELETE FROM docs")
        store.insert_many(docs)
        (out / "doc_ids.txt").write_text("".join(f"{doc_id}\n" for doc_id in store.all_doc_ids()), encoding="utf-8")
    for filename, rows in (("queries_all.jsonl", queries), ("queries_dev.jsonl", dev),
                           ("queries_test.jsonl", test), ("qrels.jsonl", qrels)):
        _write_jsonl(out / filename, rows)
    metadata = {"dataset": name, "hf_revision": None, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "seed": seed, "title_text_separator": settings["title_text_separator"],
                "column_mapping": {"corpus": {"_id": "doc_id", "title": "title", "text": "text"},
                                   "queries": {"_id": "query_id", "text": "text"},
                                   "qrels": {"query-id": "query_id", "corpus-id": "doc_id", "score": "relevance"}},
                "counts": {"corpus": len(docs), "queries": len(queries), "qrels": len(qrels), "dev": len(dev), "test": len(test)},
                "target_corpus_size": config["target_corpus_size"], "max_queries": config.get("max_queries"),
                "notes": ["Corpus is a sampled subset containing all available referenced documents and sampled negatives.",
                          "Dev and test are self-created query splits from the official test qrels, not official splits."]}
    for filename, obj in (("validation_report.json", report), ("metadata.json", metadata)):
        (out / filename).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir")
    args = parser.parse_args()
    report = prepare(load_config(args.config), args.data_dir)
    if not report["passed"]:
        raise SystemExit("Validation failed: " + "; ".join(report["errors"]))


if __name__ == "__main__":
    main()
