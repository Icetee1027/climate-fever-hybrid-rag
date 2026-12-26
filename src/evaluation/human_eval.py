"""Deterministic test-set sampling and dual-rater agreement utilities.

Each query is rated in all four modes. Pilot queries are included in the
expanded sample. Ratings are categorical strings; blank and N/A are excluded
pairwise from agreement, and adjudicated summaries exclude them per dimension.
"""
import csv
import json
import random
from collections import Counter
from pathlib import Path

from src.evaluation.query_analysis import DIMENSIONS, read_jsonl

MODES = ("no_rag", "tfidf", "dense", "rrf")
DIMENSION_FIELDS = ("citation_exists", "citation_support", "unsupported_major_claim",
                    "acknowledges_insufficient_evidence", "factual_correctness")
FIELDS = ("query_id", "query_text", "mode", *DIMENSIONS, "answer", "evidence", *DIMENSION_FIELDS, "notes")


def _rows(source):
    if isinstance(source, (str, Path)):
        return read_jsonl(source)
    return list(source)


def generate_dual_rater_sheets(queries_test, query_groups, output_dir, pilot_n=12, full_n=50, seed=42):
    """Sample test queries with balanced marginal category coverage, then write sheets.

    Inputs must be the held-out test queries and their group assignments. Sampling
    greedily favors underrepresented category values across all four dimensions;
    random tie breaks are seeded. The pilot is a subset of the expanded sample.
    """
    queries, groups = _rows(queries_test), _rows(query_groups)
    qmap = {str(q["query_id"]): q for q in queries}
    gmap = {str(g["query_id"]): g for g in groups}
    if len(qmap) != len(queries) or len(gmap) != len(groups) or set(qmap) != set(gmap):
        raise ValueError("Test queries and groups must contain matching unique query IDs")
    if not 0 <= pilot_n <= full_n <= len(qmap):
        raise ValueError("Require 0 <= pilot_n <= full_n <= number of test queries")
    for group in groups:
        if any(d not in group for d in DIMENSIONS):
            raise ValueError("Each query must have all group dimensions")
    rng = random.Random(seed)
    remaining = sorted(qmap)
    rng.shuffle(remaining)
    counts = Counter()
    chosen = []
    while len(chosen) < full_n:
        # Normalize against available category sizes to represent rare strata.
        available = Counter((d, str(gmap[qid][d])) for qid in remaining for d in DIMENSIONS)
        best = min(remaining, key=lambda qid: sum(counts[(d, str(gmap[qid][d]))] for d in DIMENSIONS)
                   + sum(1 / available[(d, str(gmap[qid][d]))] for d in DIMENSIONS) * 1e-6)
        remaining.remove(best)
        chosen.append(best)
        counts.update((d, str(gmap[best][d])) for d in DIMENSIONS)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in (("pilot", chosen[:pilot_n]), ("expanded", chosen)):
        rows = [{"query_id": qid, "query_text": qmap[qid]["text"], "mode": mode,
                 **{d: gmap[qid][d] for d in DIMENSIONS}} for qid in ids for mode in MODES]
        for rater in ("a", "b"):
            with (output_dir / f"{name}_rater_{rater}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
    return {"pilot_query_ids": chosen[:pilot_n], "expanded_query_ids": chosen}


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _valid(value):
    return str(value or "").strip().casefold() not in ("", "n/a")


def _ratings(value):
    return str(value).strip().casefold()


def _keyed(rows):
    result = {}
    for row in rows:
        key = (row.get("query_id", "").strip(), row.get("mode", "").strip())
        if not all(key) or key in result:
            raise ValueError(f"Missing or duplicate query_id/mode: {key}")
        result[key] = row
    return result


def evaluate_inter_rater_agreement(rater_a_csv, rater_b_csv, output_dir):
    """Return per-dimension pairwise agreement and write adjudication rows.

    Kappa is None when no paired ratings or when chance agreement is one.
    Missing/N/A versus a rated value is listed for adjudication but excluded from
    agreement. Two non-applicable/missing values are not disagreements.
    """
    a, b = _keyed(_read_csv(rater_a_csv)), _keyed(_read_csv(rater_b_csv))
    if set(a) != set(b):
        raise ValueError("Rater sheets must contain identical query_id/mode rows")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results, disagreements = {}, []
    for dimension in DIMENSION_FIELDS:
        pairs = []
        for key in sorted(a):
            if dimension not in a[key] or dimension not in b[key]:
                raise ValueError(f"Missing rating column: {dimension}")
            av, bv = a[key][dimension], b[key][dimension]
            va, vb = _valid(av), _valid(bv)
            if va and vb:
                pairs.append((_ratings(av), _ratings(bv)))
            if (va != vb) or (va and vb and _ratings(av) != _ratings(bv)):
                disagreements.append({"query_id": key[0], "mode": key[1], "query_text": a[key].get("query_text", ""),
                                      "dimension": dimension, "rater_a": av, "rater_b": bv, "adjudicated": ""})
        n = len(pairs)
        observed = sum(x == y for x, y in pairs) / n if n else None
        ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
        expected = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / n**2 if n else None
        kappa = (observed - expected) / (1 - expected) if n and expected < 1 else None
        results[dimension] = {"n": n, "exact_agreement": observed, "cohen_kappa": kappa}
    with (output_dir / "disagreements.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("query_id", "mode", "query_text", "dimension", "rater_a", "rater_b", "adjudicated"))
        writer.writeheader()
        writer.writerows(disagreements)
    (output_dir / "agreement.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def summarize_adjudicated(adjudicated_csv):
    """Return counts and proportions by mode, dimension and final rating.

    Input is a complete sheet with one adjudicated rating column per dimension,
    not merely the disagreement extract. N/A and blanks are excluded.
    """
    rows = _read_csv(adjudicated_csv)
    _keyed(rows)
    counts = Counter()
    totals = Counter()
    for row in rows:
        for dimension in DIMENSION_FIELDS:
            if dimension not in row:
                raise ValueError(f"Missing rating column: {dimension}")
            value = row[dimension]
            if _valid(value):
                key = (row["mode"], dimension)
                counts[(*key, _ratings(value))] += 1
                totals[key] += 1
    return [{"mode": mode, "dimension": dimension, "rating": rating, "count": count,
             "n": totals[(mode, dimension)], "proportion": count / totals[(mode, dimension)]}
            for (mode, dimension, rating), count in sorted(counts.items())]
