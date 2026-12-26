import csv
import json
import math
from types import SimpleNamespace

import pytest

from src.evaluation import evaluate_rankings, ndcg_at_k, recall_at_k
from src.evaluation.retrieval_eval import evaluate_retrieval


def test_recall_and_deduplication():
    assert recall_at_k(["a", "a", "b"], {"a", "b", "c"}, 3) == pytest.approx(2 / 3)
    assert recall_at_k(["a"], {"a", "b"}, 10) == .5
    assert recall_at_k(["a"], {"a"}, 0) == 0.0
    assert recall_at_k(["a"], set(), 5) is None


def test_ndcg_binary_graded_and_duplicate():
    assert ndcg_at_k(["a"], {"a": 1}, 10) == 1
    assert ndcg_at_k(["x", "y", "a"], {"a": 1}, 3) == pytest.approx(1 / math.log2(4))
    ideal = 3 + 1 / math.log2(3)
    assert ndcg_at_k(["b", "a"], {"a": 2, "b": 1}, 10) == pytest.approx((1 + 3 / math.log2(3)) / ideal)
    assert ndcg_at_k(["a", "a", "b"], {"a": 2, "b": 1}, 3) == pytest.approx(1)
    assert ndcg_at_k(["a"], {"a": 0}, 10) is None
    assert ndcg_at_k(["a"], {"a": 1}, 0) is None


def test_macro_excludes_no_positive_relevance():
    result = evaluate_rankings({"one": ["a"], "two": ["x"], "skip": []},
                               {"one": {"a": 1}, "two": {"b": 1}, "skip": {"c": 0}})
    assert result["num_total_queries"] == 3
    assert result["num_evaluated_queries"] == 2
    assert result["num_skipped_no_relevant"] == 1
    assert result["metrics"]["recall@5"] == .5
    assert result["metrics"]["ndcg@10"] == .5
    assert result["per_query"]["skip"]["ndcg@10"] is None


def test_mock_end_to_end(tmp_path):
    class MockRetriever:
        def __init__(self, ids):
            self.ids = ids
        def search(self, query, top_k=10):
            return [SimpleNamespace(doc_id=doc_id) for doc_id in self.ids[query][:top_k]]
    queries = [{"query_id": "q1", "text": "first"}, {"query_id": "q2", "text": "second"}]
    qrels = [{"query_id": "q1", "doc_id": "a", "relevance": 1},
             {"query_id": "q2", "doc_id": "b", "relevance": 1}]
    methods = {"tfidf": MockRetriever({"first": ["x"], "second": ["x"]}),
               "dense": MockRetriever({"first": ["a"], "second": ["x"]}),
               "rrf": MockRetriever({"first": ["a"], "second": ["x"]})}
    evaluate_retrieval(queries, qrels, methods, {"tfidf": {"build_time_sec": 1}, "dense": {}}, tmp_path,
                       latency_sample=2, latency_repeats=3)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["quality"]["dense"]["metrics"]["recall@10"] == .5
    assert summary["latency"]["methods"]["rrf"]["cold"]["count"] == 2
    assert summary["latency"]["methods"]["rrf"]["warm"]["count"] == 6
    assert summary["latency"]["warm_repeats_per_query"] == 3
    with (tmp_path / "summary.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 3
    rows = [json.loads(line) for line in (tmp_path / "per_query_metrics.jsonl").read_text().splitlines()]
    assert rows[0]["methods"]["dense"]["top_10_doc_ids"] == ["a"]
    cases = json.loads((tmp_path / "case_analysis.json").read_text())
    assert cases["dense_beats_tfidf"][0]["query_id"] == "q1"
    assert cases["all_failed_top10"][0]["query_id"] == "q2"


def test_four_method_output_and_relative_metadata(tmp_path):
    class MockRetriever:
        def __init__(self, ids):
            self.ids = ids
        def search(self, query, top_k=10):
            return [SimpleNamespace(doc_id=doc_id) for doc_id in self.ids[:top_k]]
    methods = {name: MockRetriever(ids) for name, ids in {
        "tfidf": ["x"], "dense": ["x"], "rrf": ["x"], "weighted_rrf": ["a"]}.items()}
    summary = evaluate_retrieval([{"query_id": "q", "text": "query"}],
        [{"query_id": "q", "doc_id": "a", "relevance": 1}], methods, {}, tmp_path,
        latency_sample=1, latency_repeats=2,
        config_metadata={"data_dir": "/Users/ipad/project/data/subset_main", "index_dir": "/Users/ipad/project/indexes/subset_main"})
    assert summary["config"]["data_dir"] == "data/subset_main"
    assert summary["config"]["index_dir"] == "indexes/subset_main"
    assert summary["quality"]["weighted_rrf"]["metrics"]["ndcg@5"] == 1
    assert summary["latency"]["methods"]["weighted_rrf"]["warm"]["count"] == 2
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert rows[-1]["ndcg@5"] == "1.0"
    assert json.loads((tmp_path / "per_query_metrics.jsonl").read_text())["methods"]["weighted_rrf"]["top_10_doc_ids"] == ["a"]
    cases = json.loads((tmp_path / "case_analysis.json").read_text())
    assert cases["weighted_rrf_beats_dense"][0]["query_id"] == "q"
    assert not cases["all_failed_top10"]
    assert "/Users/ipad/" not in (tmp_path / "summary.json").read_text()
