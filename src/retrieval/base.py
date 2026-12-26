"""Shared retrieval types and ranking contract."""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    full_text: str


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    rank: int
    score: float
    text: str
    method: str
    title: str = ""
    component_ranks: dict[str, int] | None = None
    component_scores: dict[str, float] | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SearchResult":
        return cls(**data)


def sort_and_rank_results(
    scored_items: list[tuple[str, float, str, str]],
    method: str,
    top_k: int | None = None,
    component_ranks_map: dict[str, dict[str, int]] | None = None,
    component_scores_map: dict[str, dict[str, float]] | None = None,
) -> list[SearchResult]:
    items = sorted(scored_items, key=lambda item: (-item[1], item[0]))
    if top_k is not None:
        items = items[:top_k]
    return [
        SearchResult(
            doc_id=doc_id,
            rank=rank,
            score=score,
            text=text,
            method=method,
            title=title,
            component_ranks=component_ranks_map.get(doc_id) if component_ranks_map is not None else None,
            component_scores=component_scores_map.get(doc_id) if component_scores_map is not None else None,
        )
        for rank, (doc_id, score, text, title) in enumerate(items, start=1)
    ]


class Retriever(ABC):
    @property
    @abstractmethod
    def method_name(self) -> str:
        """Name used to identify this retrieval method."""

    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return ranked results for a query."""
