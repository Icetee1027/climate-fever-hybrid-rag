"""Evidence-level NLI stance predictions for retrieved documents."""

from dataclasses import asdict, dataclass
import re
from typing import Any, Protocol

from src.retrieval.base import SearchResult

LABEL_ZH = {
    "likely_supports": "可能支持",
    "likely_refutes": "可能反駁",
    "not_enough_info": "相關但不足以判斷",
}
DISCLAIMER = "以上立場標籤為模型自動判斷，非人工真實標註；空類別僅代表目前檢索結果未找到，不代表該立場不存在。"
NLI_TO_STANCE = {"entailment": "likely_supports", "contradiction": "likely_refutes", "neutral": "not_enough_info"}

RERANK_RELEVANCE_MIN = -4.0
DENSE_RELEVANCE_MIN = 0.70
TFIDF_RELEVANCE_MIN = 0.20

_AUX_QUESTION_RE = re.compile(
    r"^(can|could|would|should|is|are|am|was|were|do|does|did|will|might)\b"
    r"|^may\s+(i|we|you|they|he|she|it|one|there)\b",
    re.IGNORECASE,
)
_WH_QUESTION_RE = re.compile(
    r"^(what|why|how|where|when|who|whom|whose|which)\s+"
    r"(is|are|am|was|were|do|does|did|can|could|will|would|should|have|has|had|many|much|long|far|often)\b",
    re.IGNORECASE,
)


def is_question_query(text: str) -> bool:
    """Detect interrogative queries that should not be fed directly to claim-trained NLI."""
    cleaned = text.strip()
    if not cleaned:
        return False
    if cleaned.endswith(("?", "？")):
        return True
    return bool(_AUX_QUESTION_RE.match(cleaned) or _WH_QUESTION_RE.match(cleaned))


def is_low_relevance_result(method: str, score: float, component_scores: dict[str, float] | None = None) -> bool:
    """Check whether a retrieved document falls below the background relevance floor."""
    method_name = (method or "").lower()
    if "+rerank" in method_name:
        return float(score) < RERANK_RELEVANCE_MIN
    if method_name == "dense":
        return float(score) < DENSE_RELEVANCE_MIN
    if component_scores and "dense" in component_scores:
        return float(component_scores["dense"]) < DENSE_RELEVANCE_MIN
    if method_name == "tfidf":
        return float(score) < TFIDF_RELEVANCE_MIN
    return False


@dataclass(frozen=True)
class StanceJudgment:
    doc_id: str
    rank: int
    label: str
    label_zh: str
    confidence: float
    reason: str
    model_name: str
    is_model_prediction: bool = True
    text: str = ""
    was_truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NliBackend(Protocol):
    model_name: str

    def predict_proba(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]: ...


class TransformersNliBackend:
    def __init__(self, model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
                 max_length: int = 512, batch_size: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if max_length <= 0 or batch_size <= 0:
            raise ValueError("max_length and batch_size must be positive")
        self.model_name, self.max_length, self.batch_size = model_name, max_length, batch_size
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.label_indices = {str(label).lower(): int(index) for index, label in self.model.config.id2label.items()}
        if set(self.label_indices) != set(NLI_TO_STANCE):
            raise ValueError(f"Expected NLI labels {list(NLI_TO_STANCE)}, got {self.model.config.id2label}")

    def predict_proba(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        import torch

        results = []
        self.last_truncated = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start:start + self.batch_size]
            lengths = self.tokenizer([p for p, _ in batch], [h for _, h in batch],
                                     padding=False, truncation=False)["input_ids"]
            self.last_truncated.extend(len(ids) > self.max_length for ids in lengths)
            inputs = self.tokenizer([p for p, _ in batch], [h for _, h in batch], padding=True,
                                    truncation=True, max_length=self.max_length, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.no_grad():
                probabilities = torch.softmax(self.model(**inputs).logits, dim=-1).cpu().tolist()
            results.extend({label: float(row[index]) for label, index in self.label_indices.items()}
                           for row in probabilities)
        return results


class StanceClassifier:
    def __init__(self, backend: NliBackend | None = None):
        self._backend = backend

    def classify_batch(self, claim: str, docs: list[SearchResult] | list[dict[str, Any]]) -> list[StanceJudgment]:
        if not docs:
            return []
        if self._backend is None:
            self._backend = TransformersNliBackend()
        def field(doc: SearchResult | dict[str, Any], name: str, default: Any) -> Any:
            return doc.get(name, default) if isinstance(doc, dict) else getattr(doc, name, default)
        pairs = [(field(doc, "text", "") or "", claim) for doc in docs]
        scores = self._backend.predict_proba(pairs)
        if len(scores) != len(docs):
            raise ValueError("NLI backend returned a different number of predictions than inputs")
        truncated = getattr(self._backend, "last_truncated", None)
        judgments = []
        for index, (doc, probabilities) in enumerate(zip(docs, scores), start=1):
            winner = max(NLI_TO_STANCE, key=lambda label: probabilities[label])
            label = NLI_TO_STANCE[winner]
            reason = "NLI " + ", ".join(f"{name}={probabilities[name]:.2f}" for name in NLI_TO_STANCE)
            judgments.append(StanceJudgment(str(field(doc, "doc_id", "")), field(doc, "rank", index),
                                           label, LABEL_ZH[label], float(probabilities[winner]), reason,
                                           self._backend.model_name, text=pairs[index - 1][0],
                                           was_truncated=bool(truncated[index - 1]) if truncated is not None else False))
        return judgments

    def group_by_stance(self, judgments: list[StanceJudgment]) -> dict[str, dict[str, Any]]:
        groups = {label: {"label_zh": zh, "items": [], "empty_message": None, "disclaimer": DISCLAIMER}
                  for label, zh in LABEL_ZH.items()}
        for judgment in judgments:
            groups[judgment.label]["items"].append(judgment.to_dict())
        for group in groups.values():
            if not group["items"]:
                group["empty_message"] = "目前未找到"
        return groups


def guard_stance_judgments(query: str, docs: list[dict[str, Any]],
                           classifier: StanceClassifier) -> list[StanceJudgment]:
    """Run NLI stance classification with silent question and low-relevance guardrails."""
    if not docs:
        return []
    if is_question_query(query):
        return [
            StanceJudgment(
                doc_id=str(doc.get("doc_id", "")),
                rank=int(doc.get("rank", idx)),
                label="not_enough_info",
                label_zh=LABEL_ZH["not_enough_info"],
                confidence=0.0,
                reason="查詢為問句形式，未進行極性判斷",
                model_name="guardrail:question",
                is_model_prediction=False,
                text=str(doc.get("text", "")),
                was_truncated=False,
            )
            for idx, doc in enumerate(docs, start=1)
        ]

    guarded: dict[int, StanceJudgment] = {}
    eligible_indices: list[int] = []
    eligible_docs: list[dict[str, Any]] = []
    for idx, doc in enumerate(docs):
        if "method" in doc and "score" in doc and is_low_relevance_result(
            str(doc["method"]), float(doc["score"]), doc.get("component_scores")
        ):
            guarded[idx] = StanceJudgment(
                doc_id=str(doc.get("doc_id", "")),
                rank=int(doc.get("rank", idx + 1)),
                label="not_enough_info",
                label_zh=LABEL_ZH["not_enough_info"],
                confidence=0.0,
                reason="檢索相關性不足，未進行極性判斷",
                model_name="guardrail:low_relevance",
                is_model_prediction=False,
                text=str(doc.get("text", "")),
                was_truncated=False,
            )
        else:
            eligible_indices.append(idx)
            eligible_docs.append(doc)

    if eligible_docs:
        predicted = classifier.classify_batch(query, eligible_docs)
        for idx, judgment in zip(eligible_indices, predicted):
            guarded[idx] = judgment

    return [guarded[idx] for idx in range(len(docs))]


def group_by_stance(judgments: list[StanceJudgment]) -> dict[str, dict[str, Any]]:
    """Group model predictions, including empty stance categories."""
    return StanceClassifier().group_by_stance(judgments)
