import json
import math
import subprocess
import sys

import pytest
from scipy import sparse

from src.data.docstore import DocStore
from src.retrieval.base import Document
from src.retrieval.tfidf import TfidfRetriever


@pytest.fixture
def corpus(tmp_path):
    with DocStore(tmp_path / "docs.sqlite") as store:
        store.insert_many([
            Document("z", "Z title", "apple apple banana", "apple apple banana"),
            Document("a", "A title", "apple carrot", "apple carrot"),
            Document("m", "M title", "banana carrot carrot", "banana carrot carrot"),
        ])
        yield store


def test_hand_calculated_scores_and_order(corpus):
    retriever = TfidfRetriever.build_from_docstore(corpus, {})
    assert sparse.isspmatrix_csr(retriever.matrix)
    assert retriever.matrix.dtype.name == "float64"
    results = retriever.search("apple apple banana", 3)
    w = 1 + math.log(2)
    expected = {"z": 1.0, "a": w / (math.sqrt(w*w + 1) * math.sqrt(2)),
                "m": 1 / (w*w + 1)}
    assert [r.doc_id for r in results] == ["z", "a", "m"]
    for result in results:
        assert result.score == pytest.approx(expected[result.doc_id], abs=1e-12)
        assert result.rank == results.index(result) + 1
        assert result.text == corpus.get(result.doc_id).full_text
        assert result.title == corpus.get(result.doc_id).title
        assert result.method == "tfidf"


@pytest.mark.parametrize("query", ["and", "or", "not", "(climate)", '"global warming"', "warm*"])
def test_no_boolean_syntax_and_top_k(tmp_path, query):
    with DocStore(tmp_path / "docs.sqlite") as store:
        store.insert_many([Document(str(i), "", text, text) for i, text in enumerate([
            "and or not climate global warming warm", "and or not climate global warming warm", "unrelated"] )])
        retriever = TfidfRetriever.build_from_docstore(store, {})
        assert [r.doc_id for r in retriever.search(query, 1)] == ["0"]
        assert [r.doc_id for r in retriever.search(query, 2)] == ["0", "1"]


@pytest.mark.parametrize("query", ["", "  ", "!@#$%^&*()", "unknown"])
def test_empty_queries(corpus, query):
    assert TfidfRetriever.build_from_docstore(corpus, {}).search(query) == []


def test_ties_and_round_trip(corpus, tmp_path):
    retriever = TfidfRetriever.build_from_docstore(corpus, {})
    assert [r.doc_id for r in retriever.search("carrot")] == ["m", "a"]
    retriever.save(tmp_path / "index")
    loaded = TfidfRetriever.load(tmp_path / "index", corpus)
    assert loaded.search("apple banana", 3) == retriever.search("apple banana", 3)
    stats = json.loads((tmp_path / "index" / "build_stats.json").read_text())
    assert stats["method"] == "tfidf"
    assert stats["num_docs"] == 3
    assert stats["vocab_size"] == 3
    assert stats["nnz"] == 6
    assert stats["index_size_bytes"] > 0
    assert stats["build_time_sec"] >= 0
    assert stats["config_snapshot"] == {}
    assert stats["platform"]


def test_cli_build_and_load(tmp_path):
    data = tmp_path / "data" / "smoke"
    data.mkdir(parents=True)
    with DocStore(data / "docstore.sqlite") as store:
        store.insert_many([Document("x", "title", "climate", "climate"), Document("y", "", "weather", "weather")])
    cmd = [sys.executable, "-m", "src.retrieval.tfidf", "--config", "config/smoke.yaml",
           "--data-dir", str(tmp_path / "data"), "--index-dir", str(tmp_path / "indexes"),
           "--query", "climate", "--top-k", "1"]
    for extra in ([], ["--load-only"]):
        result = subprocess.run(cmd + extra, check=True, text=True, capture_output=True)
        assert '"doc_id": "x"' in result.stdout
    assert (tmp_path / "indexes" / "smoke" / "tfidf" / "build_stats.json").exists()


def test_tie_break_by_doc_id(tmp_path):
    with DocStore(tmp_path / "ties.sqlite") as store:
        store.insert_many([Document("z", "", "same", "same"),
                           Document("a", "", "same", "same"),
                           Document("other", "", "different", "different")])
        results = TfidfRetriever.build_from_docstore(store, {}).search("same")
        assert [result.doc_id for result in results] == ["a", "z"]
        assert results[0].score == results[1].score


def test_title_only_full_text(tmp_path):
    with DocStore(tmp_path / "title.sqlite") as store:
        store.insert_many([Document("title", "Climate", "", "Climate"),
                           Document("other", "Weather", "", "Weather")])
        result = TfidfRetriever.build_from_docstore(store, {}).search("climate")[0]
        assert result.text == "Climate"
