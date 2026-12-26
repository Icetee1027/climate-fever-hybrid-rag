"""Reciprocal rank fusion and dev-only tuning.

Evaluation uses binary relevance (qrel relevance > 0), macro-averaged over dev
queries. Queries without relevant documents contribute zero to each metric.
"""

import argparse
import json
import math
from pathlib import Path

from src.config import load_config
from src.data.docstore import DocStore
from src.data.prepare import load_qrels, load_queries
from src.retrieval.base import Retriever, SearchResult, sort_and_rank_results
from src.retrieval.dense import DenseRetriever
from src.retrieval.tfidf import TfidfRetriever


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[SearchResult]], rrf_c: int = 60, top_k: int | None = None,
    weights: dict[str, float] | None = None, method_name: str = "rrf"
) -> list[SearchResult]:
    """Fuse ranked lists, counting each document at most once per method."""
    if rrf_c < 0:
        raise ValueError("rrf_c must be nonnegative")
    if weights is not None and any(weight < 0 for weight in weights.values()):
        raise ValueError("weights must be nonnegative")
    if top_k is not None and top_k <= 0:
        return []
    scores: dict[str, float] = {}
    contents: dict[str, tuple[str, str]] = {}
    ranks: dict[str, dict[str, int]] = {}
    components: dict[str, dict[str, float]] = {}
    for method, results in ranked_lists.items():
        seen: set[str] = set()
        for rank, result in enumerate(results, start=1):
            doc_id = result.doc_id
            if doc_id in seen:
                continue
            seen.add(doc_id)
            contents.setdefault(doc_id, (result.text, result.title))
            scores[doc_id] = scores.get(doc_id, 0.0) + (weights or {}).get(method, 1.0) / (rrf_c + rank)
            ranks.setdefault(doc_id, {})[method] = rank
            components.setdefault(doc_id, {})[method] = result.score
    items = [(doc_id, score, *contents[doc_id]) for doc_id, score in scores.items()]
    return sort_and_rank_results(items, method=method_name, top_k=top_k,
                                 component_ranks_map=ranks, component_scores_map=components)


class RrfRetriever(Retriever):
    def __init__(self, tfidf_retriever: Retriever, dense_retriever: Retriever,
                 candidate_n: int = 100, rrf_c: int = 60,
                 weights: dict[str, float] | None = None, name: str | None = None):
        if candidate_n <= 0 or rrf_c < 0:
            raise ValueError("candidate_n must be positive and rrf_c nonnegative")
        self.tfidf_retriever = tfidf_retriever
        self.dense_retriever = dense_retriever
        self.candidate_n = candidate_n
        self.rrf_c = rrf_c
        if weights is not None and any(weight < 0 for weight in weights.values()):
            raise ValueError("weights must be nonnegative")
        self.weights = weights
        self._method_name = name if name is not None else ("weighted_rrf" if weights and len(set(weights.values())) > 1 else "rrf")

    @property
    def method_name(self) -> str:
        return self._method_name

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            return []
        fetch_k = max(self.candidate_n, top_k)
        return reciprocal_rank_fusion({
            "tfidf": self.tfidf_retriever.search(query, fetch_k),
            "dense": self.dense_retriever.search(query, fetch_k),
        }, self.rrf_c, top_k, weights=self.weights, method_name=self.method_name)


def _metrics(results: list[SearchResult], relevant: set[str]) -> tuple[float, float, float]:
    hits = [int(result.doc_id in relevant) for result in results[:10]]
    recall5 = sum(hits[:5]) / len(relevant) if relevant else 0.0
    recall10 = sum(hits) / len(relevant) if relevant else 0.0
    dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, 1))
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), 10) + 1))
    return recall5, recall10, dcg / ideal if ideal else 0.0


def tune_dev(queries: list[dict], qrels: list[dict], tfidf_retriever: Retriever,
             dense_retriever: Retriever) -> dict:
    """Evaluate the grid from cached top-200 results; inputs must be dev queries."""
    if not queries:
        raise ValueError("Dev queries must not be empty")
    relevant: dict[str, set[str]] = {q["query_id"]: set() for q in queries}
    for qrel in qrels:
        if qrel["query_id"] in relevant and qrel["relevance"] > 0:
            relevant[qrel["query_id"]].add(qrel["doc_id"])
    cached = [(q["query_id"], tfidf_retriever.search(q["text"], 200),
               dense_retriever.search(q["text"], 200)) for q in queries]

    def evaluate(method: str, candidate_n: int | None = None, rrf_c: int | None = None, weights: dict[str, float] | None = None) -> dict:
        totals = [0.0, 0.0, 0.0]
        for query_id, sparse, dense in cached:
            if method == "rrf":
                assert candidate_n is not None and rrf_c is not None
                results = reciprocal_rank_fusion({"tfidf": sparse[:candidate_n], "dense": dense[:candidate_n]}, rrf_c, 10, weights=weights)
            else:
                results = sparse[:10] if method == "tfidf" else dense[:10]
            totals = [a + b for a, b in zip(totals, _metrics(results, relevant[query_id]))]
        row = {"method": method, "recall@5": totals[0] / len(cached),
               "recall@10": totals[1] / len(cached), "ndcg@10": totals[2] / len(cached)}
        if method == "rrf":
            row.update(candidate_n=candidate_n, rrf_c=rrf_c)
        return row

    table = [evaluate(method) for method in ("tfidf", "dense")]
    table.extend(evaluate("rrf", n, c, {"tfidf": 1.0, "dense": 1.0}) for n in (50, 100, 200) for c in (20, 60, 100))
    weighted_grid = []
    for n in (100, 200):
        for c in (20, 60):
            for dense_weight in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9):
                weights = {"tfidf": round(1.0 - dense_weight, 4), "dense": dense_weight}
                row = evaluate("rrf", n, c, weights)
                row.update(method="weighted_rrf", weights=weights)
                weighted_grid.append(row)
    weighted_best = max(weighted_grid, key=lambda row: (row["ndcg@10"], row["recall@10"]))
    best = max(table[2:], key=lambda row: (row["ndcg@10"], row["recall@10"]))
    return {"evaluation": "Dev macro average; binary relevance is qrel relevance > 0; queries with no relevant documents score 0.",
            "num_queries": len(queries), "table": table, "baselines": table[:2], "grid": table[2:],
            "weighted_grid": weighted_grid,
            "best_weighted": {"candidate_n": weighted_best["candidate_n"], "rrf_c": weighted_best["rrf_c"],
                              "weights": weighted_best["weights"],
                              "metrics": {key: weighted_best[key] for key in ("recall@5", "recall@10", "ndcg@10")}},
            "best": {"candidate_n": best["candidate_n"], "rrf_c": best["rrf_c"],
                     "ndcg@10": best["ndcg@10"], "recall@10": best["recall@10"]}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--index-dir")
    parser.add_argument("--tune-dev", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--query")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if not args.tune_dev and args.query is None:
        parser.error("Specify --tune-dev and/or --query")
    if args.tune_dev and not args.output:
        parser.error("--tune-dev requires --output")
    config = load_config(args.config)
    subset = config["subset_name"]
    data_dir = Path(args.data_dir or config["paths"]["data_dir"]) / subset
    index_dir = Path(args.index_dir or config["paths"]["index_dir"]) / subset
    docstore_path = data_dir / "docstore.sqlite"
    if not docstore_path.is_file():
        raise FileNotFoundError(f"Document store not found: {docstore_path}")
    with DocStore(docstore_path) as store:
        tfidf = TfidfRetriever.load(index_dir / "tfidf", store)
        dense = DenseRetriever.load(index_dir / "dense", store)
        if args.tune_dev:
            report = tune_dev(load_queries(data_dir / "queries_dev.jsonl"),
                              load_qrels(data_dir / "qrels.jsonl"), tfidf, dense)
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.query is not None:
            retriever = RrfRetriever(tfidf, dense, **config.get("rrf", {}))
            print(json.dumps([result.to_dict() for result in retriever.search(args.query, args.top_k)],
                             indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
