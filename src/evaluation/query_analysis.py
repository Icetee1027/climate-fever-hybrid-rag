"""Rule-based retrieval diagnostics.

Lexical overlap requires gold relevant document IDs and is an analysis-only
feature; it is not available at runtime for unseen queries.
"""
import argparse
import csv
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

TOKEN = re.compile(r"[A-Za-z0-9]+")
NUMERIC = re.compile(r"\d|%|°\s*[cf]|\b(?:ppm|billion|million|percent)\b", re.I)
COMPOUND = re.compile(r"\b(?:and|but|while|whereas|however|although|because)\b|;", re.I)
DIMENSIONS = ("length_bucket", "has_numeric", "is_compound", "lexical_overlap_bucket")
METHODS = ("tfidf", "dense", "rrf")
METRICS = ("recall@5", "recall@10", "ndcg@10")
LIMITATION = ("Rules are surface heuristics: markers need not indicate distinct clauses, "
              "numeric terms need not express quantities, and token coverage ignores meaning. "
              "Lexical overlap is a diagnostic requiring gold docids and is unavailable at runtime.")


def tokens(text):
    return TOKEN.findall(text.lower())


def categorize_query(text, gold_doc_texts=()):
    """Categorize a query; overlap uses gold documents and is not a runtime feature."""
    terms = tokens(text)
    query_set = set(terms)
    document_set = set(tokens(" ".join(gold_doc_texts)))
    overlap = len(query_set & document_set) / len(query_set) if query_set else 0.0
    return {"length_bucket": "short" if len(terms) < 12 else "medium" if len(terms) <= 20 else "long",
            "has_numeric": bool(NUMERIC.search(text)), "is_compound": bool(COMPOUND.search(text)),
            "lexical_overlap_bucket": "low" if overlap < .30 else "medium" if overlap < .60 else "high",
            "lexical_overlap": overlap}


def aggregate_groups(rows):
    """Aggregate per-query metrics by each independently classified dimension."""
    grouped = defaultdict(list)
    for row in rows:
        for dimension in DIMENSIONS:
            grouped[(dimension, str(row[dimension]).lower())].append(row)
    result = []
    for (dimension, bucket), members in sorted(grouped.items()):
        record = {"dimension": dimension, "bucket": bucket, "count": len(members),
                  "methods": {}, "examples": [{"query_id": r["query_id"], "text": r["text"]}
                                               for r in sorted(members, key=lambda x: str(x["query_id"]))[:2]],
                  "limitation": LIMITATION,
                  "warning": "Small sample (count < 30); estimates are uncertain." if len(members) < 30 else ""}
        for method in METHODS:
            record["methods"][method] = {metric: sum(float(r["methods"][method]["metrics"][metric])
                                                        for r in members) / len(members) for metric in METRICS}
        result.append(record)
    return result


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def analyze(data_dir, per_query_metrics, output_dir):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    queries = read_jsonl(data_dir / "queries_test.jsonl")
    query_map = {str(q["query_id"]): q for q in queries}
    if len(query_map) != len(queries):
        raise ValueError("Duplicate test query IDs")
    metrics = read_jsonl(per_query_metrics)
    ids = [str(r["query_id"]) for r in metrics]
    if len(set(ids)) != len(ids) or set(ids) != set(query_map):
        raise ValueError("Metrics must contain each test query exactly once")
    qrels_path = data_dir / "qrels_test.jsonl"
    if not qrels_path.exists():
        qrels_path = data_dir / "qrels.jsonl"
    gold = defaultdict(set)
    for qrel in read_jsonl(qrels_path):
        qid = str(qrel["query_id"])
        if qid in query_map and float(qrel.get("relevance", 1)) > 0:
            gold[qid].add(str(qrel["doc_id"]))
    store_path = data_dir / "docstore.sqlite"
    if not store_path.is_file():
        raise FileNotFoundError(store_path)
    rows = []
    with sqlite3.connect(f"{store_path.resolve().as_uri()}?mode=ro", uri=True) as connection:
        for record in metrics:
            qid = str(record["query_id"])
            text = query_map[qid]["text"]
            if "text" in record and record["text"] != text:
                raise ValueError(f"Query text mismatch for {qid}")
            if not gold[qid]:
                raise ValueError(f"No positive gold documents for {qid}")
            documents = []
            for doc_id in sorted(gold[qid]):
                doc = connection.execute("SELECT full_text FROM docs WHERE doc_id = ?", (doc_id,)).fetchone()
                if doc is None:
                    raise ValueError(f"Missing gold document {doc_id} for {qid}")
                documents.append(doc[0])
            rows.append({"query_id": qid, "text": text, **categorize_query(text, documents), "methods": record["methods"]})
    summary = aggregate_groups(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "query_type_summary.json").write_text(json.dumps({"limitation": LIMITATION, "groups": summary}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "query_groups.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps({k: v for k, v in row.items() if k != "methods"}, ensure_ascii=False) + "\n")
    with (output_dir / "query_type_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["dimension", "bucket", "count"] + [f"{m}_{metric}" for m in METHODS for metric in METRICS] + ["examples", "limitation", "warning"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for group in summary:
            writer.writerow({**{k: group[k] for k in ("dimension", "bucket", "count", "limitation", "warning")},
                             **{f"{m}_{metric}": group["methods"][m][metric] for m in METHODS for metric in METRICS},
                             "examples": json.dumps(group["examples"], ensure_ascii=False)})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--per-query-metrics", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    analyze(args.data_dir, args.per_query_metrics, args.output_dir)


if __name__ == "__main__":
    main()
