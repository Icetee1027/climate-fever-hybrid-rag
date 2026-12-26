"""Retrieval metrics with positive-relevance query filtering."""

import math


def recall_at_k(ranked_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float | None:
    if not relevant_doc_ids:
        return None
    return len(set(ranked_doc_ids[:max(k, 0)]) & relevant_doc_ids) / len(relevant_doc_ids)


def ndcg_at_k(ranked_doc_ids: list[str], qrel_scores: dict[str, float], k: int) -> float | None:
    if k <= 0:
        return None
    ideal = sorted((score for score in qrel_scores.values() if score > 0), reverse=True)[:k]
    idcg = sum((2 ** score - 1) / math.log2(rank + 1) for rank, score in enumerate(ideal, 1))
    if not idcg:
        return None
    unique = list(dict.fromkeys(ranked_doc_ids[:k]))
    dcg = sum((2 ** max(qrel_scores.get(doc_id, 0), 0) - 1) / math.log2(rank + 1)
              for rank, doc_id in enumerate(unique, 1))
    return dcg / idcg


def evaluate_rankings(rankings_by_qid: dict[str, list[str]], qrels_by_qid: dict[str, dict[str, float]],
                      ks: tuple[int, ...] = (5, 10)) -> dict:
    names = [f"{metric}@{k}" for k in ks for metric in ("recall", "ndcg")]
    per_query = {}
    for qid, ranking in rankings_by_qid.items():
        scores = qrels_by_qid.get(qid, {})
        relevant = {doc_id for doc_id, score in scores.items() if score > 0}
        per_query[qid] = {name: value for k in ks for name, value in (
            (f"recall@{k}", recall_at_k(ranking, relevant, k)),
            (f"ndcg@{k}", ndcg_at_k(ranking, scores, k)))}
    evaluated = sum(any(score > 0 for score in qrels_by_qid.get(qid, {}).values()) for qid in rankings_by_qid)
    averages = {}
    for name in names:
        values = [row[name] for row in per_query.values() if row[name] is not None]
        averages[name] = sum(values) / len(values) if values else None
    return {"num_total_queries": len(rankings_by_qid), "num_evaluated_queries": evaluated,
            "num_skipped_no_relevant": len(rankings_by_qid) - evaluated,
            "relevance_mode": "graded_dcg_positive_gt_0", "metrics": averages, "per_query": per_query}
