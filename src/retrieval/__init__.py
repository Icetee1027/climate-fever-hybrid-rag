"""Public retrieval interfaces and implementations."""

from importlib import import_module

from src.retrieval.base import Document, Retriever, SearchResult, sort_and_rank_results

__all__ = ["Document", "SearchResult", "Retriever", "sort_and_rank_results",
           "TfidfRetriever", "DenseRetriever", "RrfRetriever", "reciprocal_rank_fusion", "CrossEncoderReranker", "RerankRetriever"]


def __getattr__(name: str):
    modules = {"TfidfRetriever": "tfidf", "DenseRetriever": "dense",
               "RrfRetriever": "rrf", "reciprocal_rank_fusion": "rrf",
               "CrossEncoderReranker": "reranker", "RerankRetriever": "reranker"}
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{modules[name]}"), name)
