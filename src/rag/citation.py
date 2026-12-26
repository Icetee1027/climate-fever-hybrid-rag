"""Check citation identifiers, without judging evidentiary support."""

import re

DISCLAIMER = "Programmatic citation check verifies only that cited IDs appear in the provided context; it does not prove that the cited passage supports the claim."


def extract_cited_doc_ids(answer: str, provided_doc_ids: list[str] | None = None) -> list[str]:
    ids, seen = [], set()
    provided = set(provided_doc_ids or [])
    known = sorted((pid for pid in provided if pid), key=lambda pid: (-len(pid), pid))
    pattern = r"""\[([^\[\]\n]+)\]|\bdoc_id\s*=\s*(["'])(.*?)\2"""
    exact = []
    if provided_doc_ids is not None:
        for pid in known:
            for quote in ('"', "'"):
                token = f"doc_id={quote}{pid}{quote}"
                for match in re.finditer(re.escape(token), answer):
                    exact.append((match.start(), match.end(), pid))
    exact.sort(key=lambda entry: (entry[0], -(entry[1] - entry[0])))

    def emit(identifier):
        identifier = identifier.strip()
        if identifier and identifier not in seen:
            ids.append(identifier)
            seen.add(identifier)

    position = 0
    while position < len(answer):
        match = re.search(pattern, answer[position:])
        upcoming = next((entry for entry in exact if entry[0] >= position), None)
        if upcoming and (match is None or upcoming[0] <= position + match.start()):
            emit(upcoming[2])
            position = upcoming[1]
            continue
        if match is None:
            break
        position += match.end()
        inner = match.group(1)
        if inner is None:
            emit(match.group(3))
        elif provided_doc_ids is not None and inner.strip() in provided:
            emit(inner.strip())
        elif provided_doc_ids is None:
            for part in inner.split(","):
                emit(part)
        else:
            remaining = inner
            while remaining:
                remaining = remaining.lstrip(" ,\t\r")
                if not remaining:
                    break
                pid = next((pid for pid in known if remaining.startswith(pid)
                            and (len(remaining) == len(pid) or remaining[len(pid):].lstrip().startswith(","))), None)
                if pid is not None:
                    emit(pid)
                    remaining = remaining[len(pid):]
                else:
                    part, _, remaining = remaining.partition(",")
                    emit(part)
    return ids


def validate_citations(answer: str, provided_doc_ids: list[str]) -> dict:
    cited = extract_cited_doc_ids(answer, provided_doc_ids)
    provided = set(provided_doc_ids)
    valid = [identifier for identifier in cited if identifier in provided]
    invalid = [identifier for identifier in cited if identifier not in provided]
    return {"cited_ids": cited, "valid_cited_ids": valid, "invalid_cited_ids": invalid,
            "all_citations_in_context": not invalid, "has_any_citation": bool(cited),
            "disclaimer": DISCLAIMER}
