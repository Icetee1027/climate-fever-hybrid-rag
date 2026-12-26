import json

import faiss
import numpy as np
import pytest

from src.data.docstore import DocStore
from src.retrieval.base import Document
from src.retrieval.dense import DenseRetriever


class FakeEncoder:
    device = "cpu"

    def __init__(self):
        self.calls = []
        self.counted = None

    def encode(self, texts, *, batch_size, normalize_embeddings):
        self.calls.append((list(texts), batch_size, normalize_embeddings))
        vectors = {"D:alpha": [10, 0], "D:beta": [2, 0], "D:gamma long text": [1, 1], "Q:find": [3, 0]}
        return np.array([vectors[text] for text in texts], dtype=np.float32)

    def count_truncated(self, texts, max_length):
        self.counted = (list(texts), max_length)
        return sum(len(text.split()) > max_length for text in texts)

    def get_sentence_embedding_dimension(self):
        return 2


@pytest.fixture
def setup_retriever(tmp_path):
    with DocStore(tmp_path / "docs.sqlite") as store:
        store.insert_many([Document("z", "Z", "z text", "alpha"),
                           Document("a", "A", "a text", "beta"),
                           Document("g", "G", "g text", "gamma long text")])
        encoder = FakeEncoder()
        config = {"dense": {"query_prefix": "Q:", "doc_prefix": "D:", "batch_size": 2, "max_length": 2}}
        retriever = DenseRetriever.build_from_docstore(store, config, encoder)
        yield retriever, encoder, store


def test_prefixes_cosine_and_ties(setup_retriever):
    retriever, encoder, _ = setup_retriever
    assert encoder.calls[0] == (["D:beta", "D:gamma long text", "D:alpha"], 2, True)
    assert encoder.counted == (encoder.calls[0][0], 2)
    assert isinstance(retriever.index, faiss.IndexFlatIP)
    results = retriever.search("find", 2)
    assert encoder.calls[1][0] == ["Q:find"]
    assert [r.doc_id for r in results] == ["a", "z"]
    assert [r.score for r in results] == pytest.approx([1, 1])
    assert [r.rank for r in results] == [1, 2]
    assert results[0].text == "beta" and results[0].title == "A"
    assert retriever.search("find", 3)[2].score == pytest.approx(1 / np.sqrt(2))
    assert retriever.search("find", 1)[0].doc_id == "a"


def test_empty_query(setup_retriever):
    retriever, encoder, _ = setup_retriever
    assert retriever.search("") == []
    assert retriever.search(" \n ") == []
    assert retriever.search("find", 0) == []
    assert len(encoder.calls) == 1


def test_save_load_and_stats(setup_retriever, tmp_path):
    retriever, _, store = setup_retriever
    path = tmp_path / "index"
    before = retriever.search("find", 3)
    retriever.save(path)
    stats = json.loads((path / "build_stats.json").read_text())
    assert stats["truncated_docs"] == 1
    assert stats["truncated_ratio"] == pytest.approx(1 / 3)
    assert stats["index_size_bytes"] == (path / "index.faiss").stat().st_size
    loaded = DenseRetriever.load(path, store, FakeEncoder())
    assert loaded.search("find", 3) == before


def test_title_only_full_text(tmp_path):
    with DocStore(tmp_path / "title.sqlite") as store:
        store.insert_many([Document("title", "alpha", "", "alpha")])
        retriever = DenseRetriever.build_from_docstore(store, {"dense": {"query_prefix": "Q:", "doc_prefix": "D:"}}, FakeEncoder())
        assert retriever.search("find")[0].text == "alpha"
