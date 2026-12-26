"""Retrieval evaluation metrics and entrypoints."""

from src.evaluation.metrics import evaluate_rankings, ndcg_at_k, recall_at_k

__all__ = ["recall_at_k", "ndcg_at_k", "evaluate_rankings", "evaluate_retrieval", "main"]


def __getattr__(name: str):
    if name in {"evaluate_retrieval", "main"}:
        from src.evaluation import retrieval_eval
        return getattr(retrieval_eval, name)
    raise AttributeError(name)
