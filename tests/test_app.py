import ast
from pathlib import Path

import pytest

from src.app import (ClimateRagAppService, build_settings_signature, format_evidence_cards,
                     is_likely_non_english, is_result_stale)
from src.rag import OllamaError, prepare_context_docs
from src.retrieval import SearchResult

ROOT = Path(__file__).resolve().parents[1]


class FakeRetriever:
    method_name = "fake"

    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, top_k=5):
        self.calls.append((query, top_k))
        return self.results[:top_k]


class FakeLLM:
    model = "fake"
    temperature = 0.1

    def __init__(self, error=False):
        self.prompts = []
        self.error = error

    def generate(self, prompt):
        self.prompts.append(prompt)
        if self.error:
            raise OllamaError("offline", "connection_error")
        return "Evidence supports this [doc1]; unknown [missing]."

    def check_health(self):
        return {"reachable": True, "model_available": True}


@pytest.fixture
def result():
    return SearchResult("doc1", 1, 0.4, "abcdefghij", "rrf", "Title",
                        {"tfidf": 2, "dense": 1}, {"tfidf": 0.3, "dense": 0.8})


def make_service(result, llm=None):
    retrievers = {mode: FakeRetriever(result) for mode in ("tfidf", "dense", "rrf")}
    service = ClimateRagAppService(retrievers=retrievers, llm_client=llm or FakeLLM(),
                                   config={"rag": {"max_doc_chars": 4, "max_context_chars": 50}})
    return service, retrievers


def test_language():
    assert not is_likely_non_english("The Earth is warming.")
    assert is_likely_non_english("地球正在暖化")


def test_settings_signature_and_staleness():
    settings = build_settings_signature("subset_main", "單一方法", "rrf", 5, True)
    assert settings == ("subset_main", "單一方法", "rrf", 5, True, False, False)
    assert not is_result_stale(settings, build_settings_signature("subset_main", "單一方法", "rrf", 5, True))
    assert is_result_stale(None, settings)
    for index, value in enumerate(("smoke", "三方法比較模式", "dense", 6, False)):
        changed = list(settings)
        changed[index] = value
        assert is_result_stale(settings, build_settings_signature(*changed))


def test_cards(result):
    docs, _ = prepare_context_docs([result], 4, 50)
    cards = format_evidence_cards(docs, {"valid_cited_ids": ["doc1"]})
    assert cards[0]["provided_text"] == docs[0].provided_text == "abcd"
    assert cards[0]["was_truncated"] and cards[0]["is_cited"]
    assert cards[0]["component_ranks"] is None  # ContextDoc does not retain retrieval metadata.
    assert (cards[0]["provided_chars"], cards[0]["original_chars"]) == (4, 10)


def test_retrieval_only(result):
    llm = FakeLLM()
    service, _ = make_service([result], llm)
    output = service.run_query("climate", "rrf", run_llm=False)
    assert output["status"] == "retrieval_only" and not llm.prompts
    assert output["evidence_cards"][0]["component_ranks"] == {"tfidf": 2, "dense": 1}
    assert output["evidence_cards"][0]["provided_text"] == "abcd"
    assert output["generation_latency_ms"] == 0


def test_rag_and_citations(result):
    llm = FakeLLM()
    service, _ = make_service([result], llm)
    output = service.run_query("climate", "rrf")
    assert output["status"] == "ok" and output["evidence_cards"][0]["is_cited"]
    assert output["citation_check"]["invalid_cited_ids"] == ["missing"]
    assert output["evidence_cards"][0]["provided_text"] in llm.prompts[0]
    assert output["evidence_cards"][0]["component_ranks"]["dense"] == 1


def test_empty_and_error(result):
    llm = FakeLLM()
    service, _ = make_service([], llm)
    assert service.run_query("q", "rrf")["status"] == "no_results"
    assert service.run_query("q", "rrf", run_llm=False)["status"] == "no_results"
    assert not llm.prompts
    service, _ = make_service([result], FakeLLM(error=True))
    output = service.run_query("q", "rrf")
    assert output["status"] == "model_error" and "offline" in output["error_message"]


def test_comparison(result):
    service, retrievers = make_service([result])
    outputs = service.run_comparison("same", ["tfidf", "dense", "rrf"], top_k=3, run_llm=False)
    assert set(outputs) == set(retrievers)
    assert all(r.calls == [("same", 3)] for r in retrievers.values())
    assert all(v["status"] == "retrieval_only" for v in outputs.values())


def test_no_rag(result):
    llm = FakeLLM()
    service, retrievers = make_service([result], llm)
    assert service.run_query("q", "no_rag", run_llm=False)["status"] == "retrieval_only"
    assert service.run_query("q", "no_rag")["status"] == "ok"
    assert all(not r.calls for r in retrievers.values())


def test_benchmark():
    summary = ClimateRagAppService.load_benchmark_summary(ROOT / "experiments")
    assert summary["quality"]["tfidf"]["num_total_queries"] == 1075
    assert summary["case_analysis"]["dense_beats_tfidf"]


def test_streamlit_syntax():
    ast.parse((ROOT / "src/app/streamlit_app.py").read_text(encoding="utf-8"))


def test_optional_models(result, monkeypatch):
    from src.rag.stance import StanceClassifier
    from tests.test_stance import FakeNliBackend
    service, retrievers = make_service([result])
    class Scorer:
        def score(self, query, texts):
            return [0.9] * len(texts)
    monkeypatch.setattr("src.retrieval.reranker.CrossEncoderReranker", Scorer)
    service._stance_classifier = StanceClassifier(FakeNliBackend())
    output = service.run_query("q", "rrf", run_llm=False, enable_reranker=True, enable_stance=True)
    assert retrievers["rrf"].calls == [("q", 50)]
    assert output["stance_groups"]["likely_supports"]["items"][0]["text"] == "abcd"
    assert output["stance_groups"]["likely_refutes"]["empty_message"] == "目前未找到"
    assert service.run_query("q", "no_rag", run_llm=False, enable_reranker=True, enable_stance=True).get("stance_groups") is None
    settings = build_settings_signature("smoke", "view", "rrf", 5, False)
    assert is_result_stale(settings, build_settings_signature("smoke", "view", "rrf", 5, False, True))
    assert is_result_stale(settings, build_settings_signature("smoke", "view", "rrf", 5, False, False, True))
