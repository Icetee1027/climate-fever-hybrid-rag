"""Offline checks for reranking and bounded context evaluation."""

import pytest

from src.evaluation.topk_reranker_eval import evaluate_reranker, evaluate_topk
from src.retrieval.base import Retriever, SearchResult
from src.retrieval.reranker import RerankRetriever


class FakeRetriever(Retriever):
    def __init__(self, results):
        self.results = results
        self.calls = []

    @property
    def method_name(self):
        return "base"

    def search(self, query, top_k=5):
        self.calls.append(top_k)
        return self.results[:top_k]


class FakeScorer:
    model_name = "fake"
    max_length = 512
    device = "cpu"

    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def score(self, query, texts):
        self.calls.append((query, texts))
        return [self.scores[text] for text in texts]


def result(doc_id, rank, text=None):
    return SearchResult(doc_id, rank, 1 / rank, text or doc_id, "base", title=doc_id,
                        component_ranks={"original": rank + 10}, component_scores={"original": 0.25})


def test_reordering_ties_and_components():
    base = FakeRetriever([result("c", 1), result("b", 2), result("a", 3)])
    scorer = FakeScorer({"c": 0.1, "b": 0.9, "a": 0.9})
    ranked = RerankRetriever(base, scorer, 3).search("question", 3)
    assert [r.doc_id for r in ranked] == ["a", "b", "c"]
    assert [r.rank for r in ranked] == [1, 2, 3]
    assert ranked[0].component_ranks == {"original": 13, "base": 3}
    assert ranked[0].component_scores == {"original": 0.25, "base": 1 / 3}
    assert ranked[0].method == "base+rerank"
    assert scorer.calls == [("question", ["c", "b", "a"])]


def test_empty_and_candidate_boundary():
    scorer = FakeScorer({str(i): i for i in range(1, 7)})
    empty = FakeRetriever([])
    assert RerankRetriever(empty, scorer).search("q") == []
    assert scorer.calls == []
    base = FakeRetriever([result(str(i), i) for i in range(1, 7)])
    reranker = RerankRetriever(base, scorer, candidate_n=3)
    assert [r.doc_id for r in reranker.search("q", 2)] == ["3", "2"]
    assert base.calls[-1] == 3
    assert len(reranker.search("q", 5)) == 5
    assert base.calls[-1] == 5
    assert reranker.search("q", 0) == []
    with pytest.raises(ValueError):
        RerankRetriever(base, scorer, 0)


def test_context_statistics_for_each_k():
    base = FakeRetriever([result(str(i), i, "x" * 8) for i in range(1, 11)])
    rows = evaluate_topk([{"query_id": "q", "text": "query"}],
                         [{"query_id": "q", "doc_id": "1", "relevance": 1}],
                         {"base": base}, split="dev", max_doc_chars=6, max_context_chars=12)
    assert [row["k"] for row in rows] == [1, 3, 5, 10]
    assert [row["avg_approx_context_tokens"] for row in rows] == [1, 3, 3, 3]
    assert [row["any_truncated_rate"] for row in rows] == [1, 1, 1, 1]
    assert [row["dropped_doc_query_rate"] for row in rows] == [0, 1, 1, 1]
    assert all(row[f"recall@{row['k']}"] == 1 for row in rows)
    assert base.calls == [1, 3, 5, 10]


def test_reranker_report_pairs_same_queries():
    base = FakeRetriever([result("a", 1), result("b", 2)])
    rows = evaluate_reranker([{"query_id": "q", "text": "query"}],
                             [{"query_id": "q", "doc_id": "b", "relevance": 1}],
                             {"base": base}, FakeScorer({"a": 0, "b": 1}), 2)
    assert [row["method"] for row in rows] == ["base", "base+rerank"]
    assert rows[1]["ndcg@10"] > rows[0]["ndcg@10"]
    assert rows[1]["num_queries"] == 1
    assert rows[1]["mean_rerank_latency_ms"] >= 0
    assert "absent" in rows[1]["caveat"]
