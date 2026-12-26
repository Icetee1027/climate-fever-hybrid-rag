"""Cross-encoder reranking over candidates from an existing retriever."""

from typing import Protocol

from src.retrieval.base import Retriever, SearchResult, sort_and_rank_results


class RerankScorer(Protocol):
    model_name: str
    max_length: int
    device: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 max_length: int = 512, batch_size: int = 128, device: str | None = None):
        if max_length <= 0 or batch_size <= 0:
            raise ValueError("max_length and batch_size must be positive")
        import torch
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device if device is not None else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = CrossEncoder(model_name, max_length=max_length, device=self.device)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(score) for score in self.model.predict(
            [(query, text) for text in texts], batch_size=self.batch_size)]


class RerankRetriever(Retriever):
    def __init__(self, base: Retriever, scorer: RerankScorer, candidate_n: int = 50):
        if candidate_n <= 0:
            raise ValueError("candidate_n must be positive")
        self.base, self.scorer, self.candidate_n = base, scorer, candidate_n

    @property
    def method_name(self) -> str:
        return f"{self.base.method_name}+rerank"

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            return []
        candidates = self.base.search(query, top_k=max(self.candidate_n, top_k))
        if not candidates:
            return []
        scores = self.scorer.score(query, [result.text for result in candidates])
        if len(scores) != len(candidates):
            raise ValueError("Scorer must return one score per candidate")
        ranks = {r.doc_id: {**(r.component_ranks or {}), self.base.method_name: r.rank} for r in candidates}
        components = {r.doc_id: {**(r.component_scores or {}), self.base.method_name: r.score} for r in candidates}
        items = [(r.doc_id, float(score), r.text, r.title) for r, score in zip(candidates, scores)]
        return sort_and_rank_results(items, self.method_name, top_k, ranks, components)
