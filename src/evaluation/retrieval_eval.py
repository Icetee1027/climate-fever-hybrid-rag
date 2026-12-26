"""Evaluate retrieval quality, index costs, and in-process query latency."""

import argparse
import csv
import json
import os
import platform
import statistics
import time
from pathlib import Path

from src.config import load_config
from src.data.docstore import DocStore
from src.data.prepare import load_qrels, load_queries
from src.evaluation.metrics import evaluate_rankings
from src.retrieval.dense import DenseRetriever
from src.retrieval.rrf import RrfRetriever
from src.retrieval.tfidf import TfidfRetriever


def _distribution(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None}
    ordered = sorted(values)
    def percentile(p):
        pos = (len(ordered) - 1) * p
        lo = int(pos)
        hi = min(lo + 1, len(ordered) - 1)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
    return {"count": len(values), "mean_ms": statistics.mean(values),
            "p50_ms": percentile(.5), "p95_ms": percentile(.95)}


def evaluate_retrieval(queries: list[dict], qrels: list[dict], retrievers: dict,
                       index_stats: dict, output_dir: str | Path, *, top_k: int = 10,
                       latency_sample: int = 50, latency_repeats: int = 3,
                       config_metadata: dict | None = None) -> dict:
    """Evaluate supplied retrievers against the same query set and qrels."""
    if top_k < 10 or latency_sample < 0 or latency_repeats < 0:
        raise ValueError("top_k must be at least 10; latency sample and repeats must be nonnegative")
    if set(retrievers) not in ({"tfidf", "dense", "rrf"}, {"tfidf", "dense", "rrf", "weighted_rrf"}):
        raise ValueError("retrievers must contain tfidf, dense, rrf, and optionally weighted_rrf")
    if len({q["query_id"] for q in queries}) != len(queries):
        raise ValueError("query IDs must be unique")
    methods = tuple(method for method in ("tfidf", "dense", "rrf", "weighted_rrf") if method in retrievers)
    latency = {}
    for method in methods:
        cold, warm = [], []
        for query in queries[:latency_sample]:
            for iteration in range(latency_repeats + 1):
                start = time.perf_counter()
                retrievers[method].search(query["text"], top_k)
                elapsed = (time.perf_counter() - start) * 1000
                (cold if iteration == 0 else warm).append(elapsed)
        latency[method] = {"cold": _distribution(cold), "warm": _distribution(warm)}
    qrel_map = {}
    for row in qrels:
        scores = qrel_map.setdefault(row["query_id"], {})
        doc_id, score = row["doc_id"], row["relevance"]
        scores[doc_id] = max(scores.get(doc_id, score), score)
    rankings = {method: {} for method in methods}
    for query in queries:
        for method in methods:
            rankings[method][query["query_id"]] = [result.doc_id for result in retrievers[method].search(query["text"], top_k)]
    quality = {method: evaluate_rankings(rankings[method], qrel_map) for method in methods}
    rows = []
    cases = {key: [] for key in ("dense_beats_tfidf", "tfidf_beats_dense", "rrf_beats_both", "weighted_rrf_beats_dense", "all_failed_top10")}
    for query in queries:
        qid = query["query_id"]
        row = {"query_id": qid, "text": query["text"], "methods": {
            method: {"metrics": quality[method]["per_query"][qid], "top_10_doc_ids": rankings[method][qid][:10]}
            for method in methods}}
        rows.append(row)
        scores = {method: row["methods"][method]["metrics"]["ndcg@10"] for method in methods}
        if scores["dense"] is None:
            continue
        categories = []
        if scores["dense"] > scores["tfidf"]: categories.append("dense_beats_tfidf")
        if scores["tfidf"] > scores["dense"]: categories.append("tfidf_beats_dense")
        if scores["rrf"] > max(scores["tfidf"], scores["dense"]): categories.append("rrf_beats_both")
        if "weighted_rrf" in scores and scores["weighted_rrf"] > scores["dense"]: categories.append("weighted_rrf_beats_dense")
        if all(scores[method] == 0 for method in methods): categories.append("all_failed_top10")
        for category in categories:
            if len(cases[category]) < 5:
                cases[category].append(row)
    summary = {"config": _relative_metadata(config_metadata or {}), "hardware": {"platform": platform.platform(),
               "machine": platform.machine(), "processor": platform.processor()},
               "quality": quality, "index_cost": index_stats,
               "latency": {"methodology": "First call per query is cold; subsequent calls immediately repeat the same query in the same loaded process. No cache flush or process restart; methods run in tfidf, dense, rrf, weighted_rrf order when present; fusion retrievers share component retrievers. Timing includes the full search call, excludes index loading.",
                           "sample_selection": "first queries in split file order", "sample_size": min(latency_sample, len(queries)),
                           "warm_repeats_per_query": latency_repeats, "methods": latency}}
    summary = _relative_metadata(summary)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for filename, data in (("summary.json", summary), ("case_analysis.json", cases)):
        (output / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "per_query_metrics.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["method", "recall@5", "ndcg@5", "recall@10", "ndcg@10", "cold_mean_ms", "cold_p50_ms", "cold_p95_ms", "warm_mean_ms", "warm_p50_ms", "warm_p95_ms", "build_time_sec", "index_size_bytes", "device", "platform", "truncated_docs"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method in methods:
            stats = index_stats.get(method, {})
            record = {"method": method, **{key: quality[method]["metrics"][key] for key in ("recall@5", "ndcg@5", "recall@10", "ndcg@10")}}
            record.update({f"{kind}_{metric}": latency[method][kind][metric] for kind in ("cold", "warm") for metric in ("mean_ms", "p50_ms", "p95_ms")})
            record.update({key: stats.get(key) for key in ("build_time_sec", "index_size_bytes", "device", "platform", "truncated_docs")})
            writer.writerow(record)
    return summary


def _relative_metadata(value):
    """Avoid persisting machine-specific absolute paths in evaluation metadata."""
    if isinstance(value, dict):
        return {key: _relative_metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_relative_metadata(item) for item in value]
    if isinstance(value, str) and os.path.isabs(value):
        parts = Path(value).parts
        for marker in ("data", "indexes"):
            if marker in parts:
                return str(Path(*parts[len(parts) - 1 - parts[::-1].index(marker):]))
        return os.path.relpath(value)
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--index-dir")
    parser.add_argument("--rrf-tuning-file")
    parser.add_argument("--candidate-n", type=int)
    parser.add_argument("--rrf-c", type=int)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--latency-sample", type=int, default=50)
    parser.add_argument("--latency-repeats", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    settings = {}
    tuning = {}
    if args.rrf_tuning_file:
        tuning = json.loads(Path(args.rrf_tuning_file).read_text(encoding="utf-8"))
        settings = tuning["best"]
    candidate_n = args.candidate_n if args.candidate_n is not None else settings.get("candidate_n")
    rrf_c = args.rrf_c if args.rrf_c is not None else settings.get("rrf_c")
    if candidate_n is None or rrf_c is None:
        parser.error("Provide --rrf-tuning-file or both --candidate-n and --rrf-c")
    data_dir = Path(args.data_dir or config["paths"]["data_dir"]) / config["subset_name"]
    index_dir = Path(args.index_dir or config["paths"]["index_dir"]) / config["subset_name"]
    stats = {method: json.loads((index_dir / method / "build_stats.json").read_text(encoding="utf-8")) for method in ("tfidf", "dense")}
    queries = load_queries(data_dir / f"queries_{args.split}.jsonl")
    qrels = load_qrels(data_dir / "qrels.jsonl")
    with DocStore(data_dir / "docstore.sqlite") as store:
        tfidf = TfidfRetriever.load(index_dir / "tfidf", store)
        dense = DenseRetriever.load(index_dir / "dense", store)
        rrf = RrfRetriever(tfidf, dense, candidate_n=candidate_n, rrf_c=rrf_c)
        retrievers = {"tfidf": tfidf, "dense": dense, "rrf": rrf}
        if "best_weighted" in tuning:
            weighted = tuning["best_weighted"]
            retrievers["weighted_rrf"] = RrfRetriever(
                tfidf, dense, candidate_n=weighted["candidate_n"], rrf_c=weighted["rrf_c"],
                weights=weighted["weights"], name="weighted_rrf")
        evaluate_retrieval(queries, qrels, retrievers, stats,
                           args.output_dir, top_k=args.top_k, latency_sample=args.latency_sample,
                           latency_repeats=args.latency_repeats,
                           config_metadata=_relative_metadata({"config_path": args.config, "config": config, "split": args.split,
                                            "data_dir": str(data_dir), "index_dir": str(index_dir),
                                            "rrf_tuning_file": args.rrf_tuning_file, "candidate_n": candidate_n,
                                            "rrf_c": rrf_c, "weighted_rrf": tuning.get("best_weighted"), "top_k": args.top_k}))


if __name__ == "__main__":
    main()
