"""Evaluate top-K context costs and held-out cross-encoder reranking."""

import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path

from src.config import load_config
from src.data.docstore import DocStore
from src.data.prepare import load_qrels, load_queries
from src.evaluation.metrics import evaluate_rankings
from src.rag.prompt import prepare_context_docs
from src.retrieval.reranker import CrossEncoderReranker, RerankRetriever


def _qrel_map(qrels):
    result = {}
    for row in qrels:
        scores = result.setdefault(row["query_id"], {})
        doc_id, relevance = row["doc_id"], row["relevance"]
        scores[doc_id] = max(scores.get(doc_id, relevance), relevance)
    return result


def evaluate_topk(queries, qrels, retrievers, ks=(1, 3, 5, 10), *, split,
                  max_doc_chars=1500, max_context_chars=8000):
    """Return one row per method and K; latency measures the shared max-K search."""
    qrel_map = _qrel_map(qrels)
    rows = []
    for method, retriever in retrievers.items():
        searches = []
        for query in queries:
            start = time.perf_counter()
            results = retriever.search(query["text"], top_k=max(ks))
            searches.append((query, results, (time.perf_counter() - start) * 1000))
        for k in ks:
            rankings, tokens, truncated, dropped, latencies = {}, [], [], [], []
            for query, full_results, latency in searches:
                results = full_results[:k]
                latencies.append(latency)
                rankings[query["query_id"]] = [r.doc_id for r in results]
                _, stats = prepare_context_docs(results, max_doc_chars, max_context_chars)
                tokens.append(stats["approx_context_tokens"])
                truncated.append(stats["any_truncated"])
                dropped.append(bool(stats["dropped_doc_ids"]))
            quality = evaluate_rankings(rankings, qrel_map, (k,))
            mean = lambda values: statistics.mean(values) if values else None
            rows.append({"split": split, "method": method, "k": k, "num_queries": len(queries),
                         "num_evaluated_queries": quality["num_evaluated_queries"],
                         **quality["metrics"], "avg_approx_context_tokens": mean(tokens),
                         "any_truncated_rate": mean(truncated), "dropped_doc_query_rate": mean(dropped),
                         "mean_latency_ms": mean(latencies)})
    return rows


def evaluate_reranker(queries, qrels, bases, scorer, candidate_n=50):
    """Compare both methods on the same held-out queries; score time excludes base retrieval."""
    qrel_map = _qrel_map(qrels)
    rows = []
    class TimedScorer:
        def __init__(self, wrapped):
            self.wrapped, self.times = wrapped, []
        def score(self, query, texts):
            start = time.perf_counter()
            try:
                return self.wrapped.score(query, texts)
            finally:
                self.times.append((time.perf_counter() - start) * 1000)

    for name, base in bases.items():
        timed = TimedScorer(scorer)
        for method, retriever in ((name, base), (f"{name}+rerank", RerankRetriever(base, timed, candidate_n))):
            rankings = {}
            for query in queries:
                results = retriever.search(query["text"], top_k=10)
                rankings[query["query_id"]] = [r.doc_id for r in results]
            quality = evaluate_rankings(rankings, qrel_map, (5, 10))
            rows.append({"split": "test", "method": method, "num_queries": len(queries),
                         "num_evaluated_queries": quality["num_evaluated_queries"],
                         "model_name": scorer.model_name, "candidate_n": candidate_n,
                         "max_length": scorer.max_length, "device": scorer.device,
                         "mean_rerank_latency_ms": (sum(timed.times) / len(queries) if queries else None)
                         if method.endswith("+rerank") else 0.0,
                         **{key: quality["metrics"][key] for key in ("recall@5", "recall@10", "ndcg@10")},
                         "caveat": "The reranker cannot recover documents absent from the top-N candidates."})
    return rows


def _save(rows, output, name):
    (output / f"{name}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--index-dir")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10])
    parser.add_argument("--candidate-n", type=int, default=50)
    parser.add_argument("--rerank-max-queries", type=int, default=200)
    args = parser.parse_args(argv)
    if any(k <= 0 for k in args.ks) or args.candidate_n <= 0 or args.rerank_max_queries < 0:
        parser.error("K and candidate-n must be positive; rerank-max-queries must be nonnegative")
    config = load_config(args.config)
    data = Path(args.data_dir or config["paths"]["data_dir"]) / config["subset_name"]
    index = Path(args.index_dir or config["paths"]["index_dir"]) / config["subset_name"]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    qrels = load_qrels(data / "qrels.jsonl")
    splits = {split: load_queries(data / f"queries_{split}.jsonl") for split in ("dev", "test")}
    # Import heavy index dependencies only when running the experiment.
    from src.retrieval.dense import DenseRetriever
    from src.retrieval.rrf import RrfRetriever
    from src.retrieval.tfidf import TfidfRetriever
    tuning_path = Path(__file__).resolve().parents[2] / "experiments/rrf_dev_tuning.json"
    locked = json.loads(tuning_path.read_text(encoding="utf-8"))["best"] if tuning_path.is_file() else {"candidate_n": 200, "rrf_c": 20}
    with DocStore(data / "docstore.sqlite") as store:
        tfidf = TfidfRetriever.load(index / "tfidf", store)
        dense = DenseRetriever.load(index / "dense", store)
        rrf = RrfRetriever(tfidf, dense, candidate_n=locked["candidate_n"], rrf_c=locked["rrf_c"])
        rag = config.get("rag", {})
        rows = []
        for split, queries in splits.items():
            rows.extend(evaluate_topk(queries, qrels, {"tfidf": tfidf, "dense": dense, "rrf": rrf}, args.ks,
                                      split=split, max_doc_chars=rag.get("max_doc_chars", 1500),
                                      max_context_chars=rag.get("max_context_chars", 8000)))
        _save(rows, output, "topk_summary")
        queries = splits["test"]
        if args.rerank_max_queries and args.rerank_max_queries < len(queries):
            queries = random.Random(42).sample(queries, args.rerank_max_queries)
        scorer = CrossEncoderReranker()
        reranker_rows = evaluate_reranker(queries, qrels, {"dense": dense, "rrf": rrf}, scorer, args.candidate_n)
        for row in reranker_rows:
            row["seed"] = 42
        _save(reranker_rows, output, "reranker_summary")


if __name__ == "__main__":
    main()
