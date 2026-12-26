from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from src.config import load_config
from src.retrieval.base import Document, SearchResult, sort_and_rank_results


@pytest.mark.parametrize(
    ("filename", "subset", "size", "queries"),
    [("smoke.yaml", "smoke", 2000, 30), ("subset_main.yaml", "subset_main", 50000, None)],
)
def test_config_defaults_and_subsets(filename, subset, size, queries):
    default = load_config("config/default.yaml")
    config = load_config(Path("config") / filename)
    assert default["dataset"]["name"] == "mteb/climate-fever"
    assert default["dataset"]["title_text_separator"] == "\n\n"
    assert config["subset_name"] == subset
    assert config["target_corpus_size"] == size
    assert config["max_queries"] == queries
    for key, value in default.items():
        assert config[key] == value


def test_config_deep_merge(tmp_path):
    override = tmp_path / "override.yaml"
    override.write_text("dataset:\n  seed: 7\nrag:\n  top_k: 2\n", encoding="utf-8")
    config = load_config(override)
    assert config["dataset"]["seed"] == 7
    assert config["dataset"]["name"] == "mteb/climate-fever"
    assert config["rag"]["top_k"] == 2
    assert config["rag"]["model"] == "llama3.1:8b"


def test_search_result_round_trip():
    result = SearchResult("doc", 1, 0.75, "text", "rrf", "title", {"dense": 2}, {"dense": 0.9})
    data = result.to_dict()
    assert SearchResult.from_dict(data) == result
    data["component_ranks"]["dense"] = 10
    assert result.component_ranks == {"dense": 2}
    with pytest.raises(FrozenInstanceError):
        result.rank = 2
    with pytest.raises(FrozenInstanceError):
        Document("d", "title", "text", "full").title = "changed"


def test_sort_rank_and_components():
    items = [("z", 0.5, "z text", "Z"), ("b", 0.9, "b text", "B"), ("a", 0.9, "a text", "A")]
    results = sort_and_rank_results(
        items, "rrf", top_k=2,
        component_ranks_map={"a": {"dense": 1}},
        component_scores_map={"a": {"dense": 0.8}},
    )
    assert [result.doc_id for result in results] == ["a", "b"]
    assert [result.rank for result in results] == [1, 2]
    assert results[0].component_ranks == {"dense": 1}
    assert results[0].component_scores == {"dense": 0.8}
    assert results[0].title == "A"
    assert results[0].method == "rrf"
    assert results[1].component_ranks is None
    assert results[1].component_scores is None
    assert len(sort_and_rank_results(items, "tfidf")) == 3
    assert sort_and_rank_results(items, "tfidf", top_k=0) == []
    assert sort_and_rank_results([], "tfidf") == []
