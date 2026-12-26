"""Pure checks for prepared documents, queries, relevance judgments and splits."""

from collections import Counter
from collections.abc import Iterable

from src.retrieval.base import Document


def validate_data(corpus: Iterable[Document], queries: Iterable[dict], qrels: Iterable[dict],
                  dev_queries: Iterable[dict] = (), test_queries: Iterable[dict] = ()) -> dict:
    errors, warnings = [], []
    doc_ids, query_ids = set(), set()
    duplicate_docs = duplicate_queries = empty_docs = empty_full_docs = titles = 0
    corpus_count = query_count = 0
    for doc in corpus:
        corpus_count += 1
        duplicate_docs += doc.doc_id in doc_ids
        doc_ids.add(doc.doc_id)
        empty_docs += not (doc.text or "").strip()
        empty_full_docs += not doc.full_text.strip()
        titles += bool((doc.title or "").strip())
    empty_queries = 0
    for query in queries:
        query_count += 1
        qid = query["query_id"]
        duplicate_queries += qid in query_ids
        query_ids.add(qid)
        empty_queries += not (query.get("text") or "").strip()
    for count, label in ((duplicate_docs, "duplicate corpus IDs"), (empty_full_docs, "empty documents"),
                         (duplicate_queries, "duplicate query IDs"), (empty_queries, "empty queries")):
        if count:
            errors.append(f"{count} {label}")
    if empty_docs:
        warnings.append(f"{empty_docs} empty document texts")
    if corpus_count and titles < corpus_count:
        warnings.append(f"{corpus_count - titles} documents have no title")
    missing_queries, missing_docs = set(), set()
    relevance, per_query = Counter(), Counter({qid: 0 for qid in query_ids})
    qrel_count = 0
    for qrel in qrels:
        qrel_count += 1
        qid, doc_id, value = qrel["query_id"], qrel["doc_id"], qrel["relevance"]
        if qid not in query_ids:
            missing_queries.add(qid)
        if doc_id not in doc_ids:
            missing_docs.add(doc_id)
        relevance[str(value)] += 1
        if value > 0 and qid in query_ids:
            per_query[qid] += 1
    if missing_queries:
        errors.append(f"{len(missing_queries)} qrel query IDs missing from queries: {sorted(missing_queries)[:10]}")
    if missing_docs:
        errors.append(f"{len(missing_docs)} qrel doc IDs missing from corpus: {sorted(missing_docs)[:10]}")
    dev_ids = {q["query_id"] for q in dev_queries}
    test_ids = {q["query_id"] for q in test_queries}
    overlap = dev_ids & test_ids
    if overlap:
        errors.append(f"{len(overlap)} query IDs overlap between dev and test: {sorted(overlap)[:10]}")
    stats = {"corpus_count": corpus_count, "query_count": query_count, "qrel_count": qrel_count,
             "duplicate_corpus_ids": duplicate_docs, "duplicate_query_ids": duplicate_queries,
             "empty_document_texts": empty_docs, "empty_queries": empty_queries,
             "titles_present": titles, "titles_missing": corpus_count - titles,
             "missing_qrel_query_ids": len(missing_queries), "missing_qrel_doc_ids": len(missing_docs),
             "relevance_distribution": dict(sorted(relevance.items())),
             "relevant_docs_per_query_distribution": dict(sorted(Counter(per_query.values()).items())),
             "dev_count": len(dev_ids), "test_count": len(test_ids), "split_overlap": len(overlap)}
    return {"passed": not errors, "errors": errors, "warnings": warnings, "stats": stats}
