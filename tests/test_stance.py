import pytest

from src.evaluation.stance_eval import align_evidence, calculate_metrics
from src.rag.stance import DISCLAIMER, StanceClassifier
from src.retrieval.base import Document, SearchResult


class FakeNliBackend:
    model_name = "fake"

    def __init__(self):
        self.pairs = []

    def predict_proba(self, pairs):
        self.pairs.extend(pairs)
        return [dict(zip(("entailment", "contradiction", "neutral"), values)) for values in
                [(0.8, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.8)][:len(pairs)]]


def test_stance_mapping_and_nli_direction():
    backend = FakeNliBackend()
    docs = [SearchResult("a", 1, 1, "first", "test"), {"doc_id": "b", "text": "second"},
            {"doc_id": "c", "rank": 8, "text": "third"}]
    result = StanceClassifier(backend).classify_batch("claim", docs)
    assert [x.label for x in result] == ["likely_supports", "likely_refutes", "not_enough_info"]
    assert [x.rank for x in result] == [1, 2, 8]
    assert backend.pairs == [("first", "claim"), ("second", "claim"), ("third", "claim")]
    assert all(x.is_model_prediction and x.confidence == 0.8 for x in result)
    assert result[0].to_dict()["label_zh"] == "可能支持"
    assert "entailment=0.80" in result[0].reason


def test_group_empty_categories_and_disclaimer():
    classifier = StanceClassifier(FakeNliBackend())
    groups = classifier.group_by_stance(classifier.classify_batch("claim", [{"text": "evidence"}]))
    assert groups["likely_supports"]["empty_message"] is None
    assert len(groups["likely_supports"]["items"]) == 1
    assert groups["likely_refutes"]["empty_message"] == "目前未找到"
    assert groups["not_enough_info"]["empty_message"] == "目前未找到"
    assert all(group["disclaimer"] == DISCLAIMER for group in groups.values())


def test_alignment_accounts_for_all_evidence_and_requires_claim_id_and_text():
    rows = [{"claim_id": "1", "claim": "Claim", "claim_label": 3, "evidences": [
        {"article": "Page", "evidence": "A  SENTENCE", "evidence_label": 0},
        {"article": "Page", "evidence": "missing", "evidence_label": 1},
        {"article": "Absent", "evidence": "text", "evidence_label": 2}]},
        {"claim_id": "2", "claim": "Other", "claim_label": 0, "evidences": [
            {"article": "id", "evidence": "a sentence", "evidence_label": 2}]}]
    docs = [Document("id", "Page", "A sentence", "Page\n\nA sentence")]
    report, aligned = align_evidence(rows, [{"query_id": "1", "text": "Claim"},
                                           {"query_id": "2", "text": "wrong"}], docs)
    assert report["total_claims"] == 2
    assert report["test_split_matched_claims"] == 1
    assert report["claim_label_distribution"]["DISPUTED"] == 1
    assert report["total_evidence_items"] == 4
    assert report["page_matched_count"] == 3
    assert report["sentence_in_doc_matched_count"] == 2
    assert report["unaligned_count"] == 2
    assert report["sentence_match_rate"] == 0.5
    assert len(aligned) == 1 and aligned[0]["gold_label"] == "likely_supports"
    _, exact, page = align_evidence(rows, [{"query_id": "1", "text": "Claim"}], docs, include_page_matches=True)
    assert len(exact) == 1 and len(page) == 2
    assert page[1]["text"] == "missing"


def test_metrics():
    a, b, c = "likely_supports", "likely_refutes", "not_enough_info"
    metrics = calculate_metrics([a, a, b, c], [a, b, b, b])
    assert metrics["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [0, 1, 0]]
    assert metrics["per_class"][a]["precision"] == 1
    assert metrics["per_class"][a]["recall"] == 0.5
    assert metrics["per_class"][a]["f1"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 1 / 2) / 3)
    assert metrics["weighted_f1"] == pytest.approx((2 * 2 / 3 + 1 / 2) / 4)


def test_truncation_propagation_and_legacy_backend():
    docs = [{"text": "one"}, {"text": "two"}]
    backend = FakeNliBackend()
    assert [x.was_truncated for x in StanceClassifier(backend).classify_batch("claim", docs)] == [False, False]
    backend.last_truncated = [False, True]
    judgments = StanceClassifier(backend).classify_batch("claim", docs)
    assert [x.to_dict()["was_truncated"] for x in judgments] == [False, True]


def test_transformers_backend_detects_pair_truncation(monkeypatch):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    class Tensor:
        def __init__(self, rows):
            self.rows = rows
        def to(self, device):
            return self
        def cpu(self):
            return self
        def tolist(self):
            return self.rows
        def __len__(self):
            return len(self.rows)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        no_grad=nullcontext, softmax=lambda logits, dim: logits))
    from src.rag.stance import TransformersNliBackend

    class Tokenizer:
        def __call__(self, premises, hypotheses, **kwargs):
            ids = [[0] * (len(p.split()) + len(h.split()) + 3) for p, h in zip(premises, hypotheses)]
            if not kwargs["truncation"]:
                return {"input_ids": ids}
            return {"input_ids": Tensor([row[:kwargs["max_length"]] for row in ids])}

    class Model:
        def __call__(self, **inputs):
            return type("Output", (), {"logits": Tensor([[1 / 3] * 3 for _ in range(len(inputs["input_ids"]))])})()

    backend = TransformersNliBackend.__new__(TransformersNliBackend)
    backend.tokenizer, backend.model = Tokenizer(), Model()
    backend.max_length, backend.batch_size, backend.device = 6, 2, "cpu"
    backend.label_indices = {"entailment": 0, "contradiction": 1, "neutral": 2}
    pairs = [("one two three", "claim"), ("one two", "claim"),
             ("one", "claim"), ("one two three four", "claim"), ("one", "claim")]
    assert len(backend.predict_proba(pairs)) == len(pairs)
    assert backend.last_truncated == [True, False, False, True, False]
    backend.predict_proba([("one", "claim")])
    assert backend.last_truncated == [False]
