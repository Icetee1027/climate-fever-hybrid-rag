"""Evaluate sentence-level Climate-FEVER evidence on the held-out query split."""

import argparse
import csv
import json
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.config import load_config
from src.data.docstore import DocStore
from src.data.prepare import load_queries
from src.rag.stance import LABEL_ZH, StanceClassifier
from src.retrieval.base import Document

LABEL_MAPPING = {"SUPPORTS": "likely_supports", "REFUTES": "likely_refutes", "NOT_ENOUGH_INFO": "not_enough_info"}
CLAIM_LABELS = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "DISPUTED"]
EVIDENCE_LABELS = CLAIM_LABELS[:3]


def _label(value: Any, names: list[str]) -> str:
    if isinstance(value, int):
        if value < 0 or value >= len(names):
            raise ValueError(f"Unknown label index: {value}")
        return names[value]
    if value not in names:
        raise ValueError(f"Unknown label: {value!r}")
    return value


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _evidences(row: dict) -> list[dict]:
    evidence = row.get("evidences") or []
    # Some datasets versions expose a sequence of structs as a struct of lists.
    if isinstance(evidence, dict):
        keys = list(evidence)
        lengths = {len(evidence[key]) for key in keys}
        if len(lengths) > 1:
            raise ValueError("Evidence fields have inconsistent lengths")
        return [dict(zip(keys, values)) for values in zip(*(evidence[key] for key in keys))]
    return evidence


def align_evidence(rows: Iterable[dict], queries: Iterable[dict], docs: Iterable[Document], *, include_page_matches=False):
    """Account for every source evidence item; return eligible sentence matches separately."""
    query_pairs = {(str(q["query_id"]), q["text"]) for q in queries}
    pages = defaultdict(list)
    for doc in docs:
        for key in {doc.doc_id, doc.title}:
            if key:
                pages[key].append(doc)
    counts = Counter()
    distribution = Counter({label: 0 for label in CLAIM_LABELS})
    aligned, page_matched = [], []
    for row in rows:
        counts["total_claims"] += 1
        claim_label = _label(row["claim_label"], CLAIM_LABELS)
        distribution[claim_label] += 1
        claim_id, claim = str(row["claim_id"]), row["claim"]
        matched_claim = (claim_id, claim) in query_pairs
        counts["test_split_matched_claims"] += matched_claim
        for evidence in _evidences(row):
            counts["total_evidence_items"] += 1
            candidates = pages.get(evidence.get("article", ""), [])
            counts["page_matched_count"] += bool(candidates)
            sentence = evidence.get("evidence") or ""
            normalized = _normalize(sentence)
            matches = [doc for doc in candidates if normalized and normalized in _normalize(doc.full_text)]
            counts["sentence_in_doc_matched_count"] += bool(matches)
            if not matches:
                counts["unaligned_count"] += 1
            if matched_claim:
                counts["test_split_evidence_items"] += 1
                if candidates and sentence.strip():
                    item = {"claim_id": claim_id, "claim": claim, "doc_id": candidates[0].doc_id,
                            "evidence_id": evidence.get("evidence_id", ""), "text": sentence,
                            "gold_label": LABEL_MAPPING[_label(evidence["evidence_label"], EVIDENCE_LABELS)]}
                    page_matched.append(item)
                    if matches:
                        counts["test_split_sentence_matched_count"] += 1
                        aligned.append({**item, "doc_id": matches[0].doc_id})
    total = counts["total_evidence_items"]
    report = {key: counts[key] for key in ("total_claims", "test_split_matched_claims", "total_evidence_items",
              "page_matched_count", "sentence_in_doc_matched_count", "unaligned_count", "test_split_evidence_items",
              "test_split_sentence_matched_count")}
    report.update({"claim_label_distribution": dict(distribution),
                   "page_match_rate": counts["page_matched_count"] / total if total else 0.0,
                   "sentence_match_rate": counts["sentence_in_doc_matched_count"] / total if total else 0.0,
                   "label_mapping": LABEL_MAPPING,
                   "notes": ["Claim labels include DISPUTED and are not mapped to the three evidence classes.",
                             "Alignment counts cover all source evidence; scoring requires an exact held-out claim ID and text match and a sentence match within the matching page.",
                             "Unaligned means no sentence match, including evidence with no matching page."]})
    return (report, aligned, page_matched) if include_page_matches else (report, aligned)


def calculate_metrics(gold: list[str], predicted: list[str]) -> dict:
    labels = list(LABEL_ZH)
    if len(gold) != len(predicted):
        raise ValueError("Gold and predicted labels must have the same length")
    if set(gold + predicted) - set(labels):
        raise ValueError("Unknown stance label")
    precision, recall, f1, support = precision_recall_fscore_support(gold, predicted, labels=labels, average=None, zero_division=0)
    _, _, macro, _ = precision_recall_fscore_support(gold, predicted, labels=labels, average="macro", zero_division=0)
    _, _, weighted, _ = precision_recall_fscore_support(gold, predicted, labels=labels, average="weighted", zero_division=0)
    return {"sample_count": len(gold), "labels": labels,
            "per_class": {label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
                          for label, p, r, f, s in zip(labels, precision, recall, f1, support)},
            "macro_f1": float(macro), "weighted_f1": float(weighted),
            "confusion_matrix": confusion_matrix(gold, predicted, labels=labels).tolist(),
            "confusion_matrix_axes": "rows=gold, columns=predicted"}


def _data_path(config: dict, data_dir: str | None) -> Path:
    base = Path(data_dir or config["paths"]["data_dir"])
    if (base / "docstore.sqlite").is_file() and (base / "queries_test.jsonl").is_file():
        return base
    return base / config["subset_name"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--output-dir", default="experiments/stance_eval")
    parser.add_argument("--max-samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_samples < 0:
        parser.error("--max-samples must be nonnegative")
    data_path = _data_path(load_config(args.config), args.data_dir)
    for filename in ("docstore.sqlite", "queries_test.jsonl"):
        if not (data_path / filename).is_file():
            raise FileNotFoundError(data_path / filename)
    from datasets import load_dataset
    rows = load_dataset("tdiggelm/climate_fever", split="test")
    with DocStore(data_path / "docstore.sqlite") as store:
        report, aligned, page_matched = align_evidence(rows, load_queries(data_path / "queries_test.jsonl"), store.iter_all(), include_page_matches=True)
    sample = random.Random(args.seed).sample(page_matched, min(args.max_samples, len(page_matched)))
    classifier = StanceClassifier()
    def evaluate(items, description):
        predicted = [classifier.classify_batch(item["claim"], [{"doc_id": item["doc_id"], "rank": 1, "text": item["text"]}])[0].label for item in items]
        result = calculate_metrics([item["gold_label"] for item in items], predicted)
        result.update({"evaluation_unit": description, "seed": args.seed,
                       "model_name": classifier._backend.model_name if items else None})
        return result
    metrics = {"verbatim_in_abstract_eval": evaluate(aligned, "held-out gold evidence sentences found verbatim in corpus abstracts"),
               "sentence_level_gold_eval": evaluate(sample, "page-matched held-out gold evidence sentences; NLI evaluation independent of abstract granularity")}
    metrics["sentence_level_gold_eval"].update({"max_samples": args.max_samples, "eligible_evidence_items": len(page_matched)})
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in (("alignment_report.json", report), ("stance_metrics.json", metrics)):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / "stance_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["evaluation", "label", "precision", "recall", "f1", "support"])
        writer.writeheader()
        for name, evaluation in metrics.items():
            for label, values in evaluation["per_class"].items():
                writer.writerow({"evaluation": name, "label": label, **values})


if __name__ == "__main__":
    main()
