"""Check citation identifiers, without judging evidentiary support."""

import re

DISCLAIMER = "Programmatic citation check verifies only that cited IDs appear in the provided context; it does not prove that the cited passage supports the claim."


def extract_cited_doc_ids(answer: str) -> list[str]:
    ids = []
    seen = set()
    pattern = r'''\[([^\[\]\n]+)\]|\bdoc_id\s*=\s*(["'])(.*?)\2'''
    for match in re.finditer(pattern, answer):
        for part in (match.group(1).split(",") if match.group(1) is not None else [match.group(3)]):
            identifier = part.strip()
            if identifier and identifier not in seen:
                ids.append(identifier)
                seen.add(identifier)
    return ids


def validate_citations(answer: str, provided_doc_ids: list[str]) -> dict:
    cited = extract_cited_doc_ids(answer)
    provided = set(provided_doc_ids)
    valid = [identifier for identifier in cited if identifier in provided]
    invalid = [identifier for identifier in cited if identifier not in provided]
    return {"cited_ids": cited, "valid_cited_ids": valid, "invalid_cited_ids": invalid,
            "all_citations_in_context": not invalid, "has_any_citation": bool(cited),
            "disclaimer": DISCLAIMER}
