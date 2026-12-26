"""Retrieval evaluation metrics and entrypoints."""

from src.evaluation.metrics import evaluate_rankings, ndcg_at_k, recall_at_k

_EXPORTS = {"evaluate_retrieval": "retrieval_eval", "main": "retrieval_eval",
            "evaluate_topk": "topk_reranker_eval", "evaluate_reranker": "topk_reranker_eval",
            "align_evidence": "stance_eval", "calculate_metrics": "stance_eval",
            "categorize_query": "query_analysis", "aggregate_groups": "query_analysis",
            "analyze_query_types": "query_analysis",
            "generate_dual_rater_sheets": "human_eval",
            "evaluate_inter_rater_agreement": "human_eval", "summarize_adjudicated": "human_eval"}
__all__ = ["recall_at_k", "ndcg_at_k", "evaluate_rankings", *_EXPORTS]


def __getattr__(name: str):
    from importlib import import_module
    if name not in _EXPORTS:
        raise AttributeError(name)
    module = import_module(f"{__name__}.{_EXPORTS[name]}")
    return getattr(module, "analyze" if name == "analyze_query_types" else name)
