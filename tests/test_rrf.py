import pytest

from src.retrieval.base import Retriever, SearchResult
from src.retrieval.rrf import RrfRetriever, reciprocal_rank_fusion, tune_dev


def result(doc_id, score, text=None, title="title"):
    return SearchResult(doc_id, 99, score, text or doc_id, "source", title)


def test_fusion_scores_and_explanations():
    sparse = [result("a", 0.8, "first", "first title"), result("b", 0.3)]
    dense = [result("b", 0.9), result("c", 0.5), result("a", 0.2, "later")]
    fused = reciprocal_rank_fusion({"tfidf": sparse, "dense": dense}, rrf_c=1)
    by_id = {r.doc_id: r for r in fused}
    assert by_id["a"].score == pytest.approx(1 / 2 + 1 / 4)
    assert by_id["b"].score == pytest.approx(1 / 3 + 1 / 2)
    assert by_id["c"].score == pytest.approx(1 / 3)
    assert by_id["a"].component_ranks == {"tfidf": 1, "dense": 3}
    assert by_id["a"].component_scores == {"tfidf": 0.8, "dense": 0.2}
    assert (by_id["a"].text, by_id["a"].title) == ("first", "first title")
    assert by_id["c"].component_ranks == {"dense": 2}
    assert all(r.method == "rrf" for r in fused)


def test_tie_break_and_duplicates():
    fused = reciprocal_rank_fusion({"x": [result("b", 1), result("a", 2), result("b", 3)],
                                   "y": [result("a", 4), result("b", 5)]})
    assert [r.doc_id for r in fused] == ["a", "b"]
    assert fused[0].score == fused[1].score
    assert fused[1].component_ranks == {"x": 1, "y": 2}
    assert [r.rank for r in fused] == [1, 2]


def test_empty_and_one_side():
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"a": [], "b": []}) == []
    assert [r.doc_id for r in reciprocal_rank_fusion({"a": [], "b": [result("x", 2)]})] == ["x"]
    assert reciprocal_rank_fusion({"a": [result("x", 2)]}, top_k=0) == []


class MockRetriever(Retriever):
    method_name = "mock"

    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, top_k=5):
        self.calls.append((query, top_k))
        return self.results[:top_k]


def test_wrapper_fetches_maximum():
    sparse, dense = MockRetriever([result("a", 1)]), MockRetriever([])
    retriever = RrfRetriever(sparse, dense, candidate_n=3)
    assert retriever.method_name == "rrf"
    assert retriever.search("q", 5)[0].doc_id == "a"
    retriever.search("other", 1)
    assert sparse.calls == dense.calls == [("q", 5), ("other", 3)]
    assert RrfRetriever(MockRetriever([]), MockRetriever([])).search("q") == []


def test_tuning_caches_and_evaluates_binary_metrics():
    sparse = MockRetriever([result("a", 1), result("b", 0.5)])
    dense = MockRetriever([result("b", 1)])
    report = tune_dev([{"query_id": "q", "text": "query"}],
                      [{"query_id": "q", "doc_id": "a", "relevance": 1},
                       {"query_id": "q", "doc_id": "b", "relevance": 0},
                       {"query_id": "test", "doc_id": "b", "relevance": 1}], sparse, dense)
    assert sparse.calls == dense.calls == [("query", 200)]
    assert len(report["table"]) == 11
    assert report["table"][0]["ndcg@10"] == 1
    assert report["table"][1]["recall@10"] == 0
    assert report["best"]["candidate_n"] in (50, 100, 200)


def test_weighted_scores_ranking_and_validation():
    lists = {"tfidf": [result("a", 1), result("b", 1)],
             "dense": [result("b", 1), result("a", 1)]}
    fused = reciprocal_rank_fusion(lists, rrf_c=1, weights={"tfidf": .2, "dense": .8}, method_name="weighted_rrf")
    assert [r.doc_id for r in fused] == ["b", "a"]
    assert fused[0].score == pytest.approx(.2 / 3 + .8 / 2)
    assert fused[1].score == pytest.approx(.2 / 2 + .8 / 3)
    assert all(r.method == "weighted_rrf" for r in fused)
    assert reciprocal_rank_fusion(lists, rrf_c=1, weights={"tfidf": .8, "dense": .2})[0].doc_id == "a"
    assert reciprocal_rank_fusion(lists, rrf_c=1, weights={"tfidf": 0})[0].score == pytest.approx(1 / 2)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(lists, top_k=0, weights={"unused": -1})
    sparse, dense = MockRetriever(lists["tfidf"]), MockRetriever(lists["dense"])
    retriever = RrfRetriever(sparse, dense, rrf_c=1, weights={"tfidf": .2, "dense": .8})
    assert retriever.method_name == "weighted_rrf"
    assert retriever.search("q")[0].method == "weighted_rrf"
    assert RrfRetriever(sparse, dense, weights={"tfidf": 1, "dense": 1}, name="custom").method_name == "custom"
    with pytest.raises(ValueError):
        RrfRetriever(sparse, dense, weights={"dense": -1})


def test_tuning_weighted_grid():
    sparse, dense = MockRetriever([result("a", 1)]), MockRetriever([result("b", 1)])
    report = tune_dev([{"query_id": "q", "text": "query"}],
                      [{"query_id": "q", "doc_id": "b", "relevance": 1}], sparse, dense)
    assert len(report["baselines"]) == 2
    assert len(report["grid"]) == 9
    assert len(report["weighted_grid"]) == 24
    assert report["best_weighted"]["weights"] == {"tfidf": .4, "dense": .6}
    assert report["best_weighted"]["metrics"]["ndcg@10"] == 1
