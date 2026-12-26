import json
import sys
from types import SimpleNamespace

import pytest

from src.config import load_config
from src.data.docstore import DocStore, join_title_text
from src.data.prepare import load_qrels, load_queries, prepare, sample_corpus, select_and_split_queries
from src.data.validate import validate_data
from src.retrieval.base import Document


@pytest.mark.parametrize(("title", "text", "expected"), [
    (None, None, ""), (" ", " text ", "text"), (" title ", "  ", "title"),
    (" A ", " B ", "A\n\nB"), ("", "", ""),
])
def test_join(title, text, expected):
    assert join_title_text(title, text) == expected
    assert join_title_text(" a ", " b ", " | ") == "a | b"


def test_docstore(tmp_path):
    docs = [Document(str(i), "title", f"text {i}", f"full {i}") for i in range(1200)]
    with DocStore(tmp_path / "docs.sqlite") as store:
        store.insert_many(iter(docs))
        replacement = Document("4", "new", "body", "new\n\nbody")
        store.insert_many([replacement, replacement])
        assert store.count() == 1200
        assert store.get("4") == replacement
        assert store.get("missing") is None
        assert len(store.get_many([d.doc_id for d in docs])) == 1200
        assert store.get_ordered(["8", "4", "missing", "8"]) == [docs[8], replacement, docs[8]]
        assert len(list(store.iter_all())) == len(store.all_doc_ids()) == 1200
    with DocStore(tmp_path / "docs.sqlite") as store:
        assert store.get("4") == replacement


def test_validation():
    doc = Document("d", "", " ", "")
    query = {"query_id": "q", "text": "query"}
    report = validate_data([doc, doc], [query, query, {"query_id": "empty", "text": ""}],
                           [{"query_id": "q", "doc_id": "missing", "relevance": 1.0}], [query], [query])
    assert not report["passed"]
    assert report["stats"]["duplicate_corpus_ids"] == 1
    assert report["stats"]["duplicate_query_ids"] == 1
    assert report["stats"]["empty_document_texts"] == 2
    assert report["stats"]["empty_queries"] == 1
    assert report["stats"]["missing_qrel_doc_ids"] == 1
    assert report["stats"]["split_overlap"] == 1
    assert "2 empty documents" in report["errors"]
    assert "2 empty document texts" in report["warnings"]

    title_only = validate_data([Document("title-only", "Title", " ", "Title")], [], [])
    assert title_only["passed"]
    assert title_only["stats"]["empty_document_texts"] == 1
    assert "1 empty document texts" in title_only["warnings"]


def test_sampling_and_splitting():
    queries = [{"query_id": f"q{i}", "text": "query"} for i in range(20)]
    qrels = [{"query_id": f"q{i}", "doc_id": f"d{i}", "relevance": 1.0} for i in range(20)]
    selected, dev, test = select_and_split_queries(queries, qrels, 10, 42, .3, .7)
    assert (selected, dev, test) == select_and_split_queries(queries, qrels, 10, 42, .3, .7)
    assert not {q["query_id"] for q in dev} & {q["query_id"] for q in test}
    ids = {q["query_id"] for q in selected}
    referenced = {q["doc_id"] for q in qrels if q["query_id"] in ids}
    corpus = [{"_id": f"d{i}", "title": "", "text": "body"} for i in range(100)]
    sampled = sample_corpus(iter(corpus), referenced, 30, 42)
    assert sampled == sample_corpus(iter(corpus), referenced, 30, 42)
    assert referenced <= {doc.doc_id for doc in sampled}
    assert len(sampled) == 30
    assert len(sample_corpus(iter(corpus), referenced, 3, 42)) == len(referenced)


def test_prepare_offline(tmp_path, monkeypatch):
    data = {
        "default": [{"query-id": f"q{i}", "corpus-id": f"d{i}", "score": 1.0} for i in range(10)],
        "queries": [{"_id": f"q{i}", "text": "question"} for i in range(10)],
        "corpus": [{"_id": f"d{i}", "title": "title", "text": "body"} for i in range(30)],
    }
    def load(name, subset, *, split, **kwargs):
        assert name == "mteb/climate-fever"
        assert split == {"default": "test", "queries": "queries", "corpus": "corpus"}[subset]
        if subset == "corpus":
            assert kwargs["streaming"] is True
        return iter(data[subset])
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load))
    config = load_config("config/smoke.yaml")
    config.update(target_corpus_size=15, max_queries=10)
    assert prepare(config, tmp_path)["passed"]
    out = tmp_path / "smoke"
    queries = load_queries(out / "queries_all.jsonl")
    qrels = load_qrels(out / "qrels.jsonl")
    with DocStore(out / "docstore.sqlite") as store:
        assert store.count() == 15
        assert {q["doc_id"] for q in qrels} <= set(store.all_doc_ids())
    assert len(queries) == 10
    assert json.loads((out / "metadata.json").read_text())["counts"]["dev"] == 3
    assert prepare(config, tmp_path)["passed"]
    assert load_queries(out / "queries_all.jsonl") == queries
