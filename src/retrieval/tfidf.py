"""Sparse TF-IDF retrieval with the coursework's weighting and ranking rules."""

import argparse
import json
import math
import platform
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from src.config import load_config
from src.data.docstore import DocStore
from src.retrieval.base import Retriever, SearchResult, sort_and_rank_results


class TfidfRetriever(Retriever):
    method_name = "tfidf"

    def __init__(self, docstore, config, doc_ids, vocab, idf, matrix, doc_norms, build_time_sec=0.0):
        self.docstore = docstore
        self.config = config
        settings = config.get("tfidf", {})
        if any(settings.get(key, False) for key in ("remove_stopwords", "stemming", "lemmatization")):
            raise ValueError("TF-IDF stopword removal, stemming, and lemmatization are not supported")
        self.token_pattern = re.compile(settings.get("token_pattern", r"[A-Za-z0-9]+"))
        self.lowercase = settings.get("lowercase", True)
        self.doc_ids = doc_ids
        self.vocab = vocab
        self.idf = idf
        self.matrix = matrix
        self.doc_norms = doc_norms
        self.build_time_sec = build_time_sec

    def _tokens(self, text):
        if self.lowercase:
            text = text.lower()
        return [match.group() for match in self.token_pattern.finditer(text)]

    @classmethod
    def build_from_docstore(cls, docstore: DocStore, config: dict) -> "TfidfRetriever":
        start = time.perf_counter()
        obj = cls(docstore, config, [], {}, np.array([], dtype=np.float64),
                  sparse.csr_matrix((0, 0), dtype=np.float64), np.array([], dtype=np.float64))
        counts = []
        df = Counter()
        for doc in docstore.iter_all():
            obj.doc_ids.append(doc.doc_id)
            terms = Counter(obj._tokens(doc.full_text))
            counts.append(terms)
            df.update(terms.keys())
        n = len(obj.doc_ids)
        obj.vocab = {term: i for i, term in enumerate(sorted(df))}
        obj.idf = np.array([math.log(n / df[term]) if n > df[term] else 0.0
                            for term in obj.vocab], dtype=np.float64)
        rows, columns, values = [], [], []
        for row, terms in enumerate(counts):
            for term, tf in terms.items():
                col = obj.vocab[term]
                weight = (1.0 + math.log(tf)) * obj.idf[col]
                if weight:
                    rows.append(row)
                    columns.append(col)
                    values.append(weight)
        obj.matrix = sparse.csr_matrix((np.asarray(values, dtype=np.float64), (rows, columns)),
                                       shape=(n, len(obj.vocab)), dtype=np.float64)
        obj.doc_norms = np.sqrt(np.asarray(obj.matrix.multiply(obj.matrix).sum(axis=1)).ravel())
        obj.build_time_sec = time.perf_counter() - start
        return obj

    def save(self, index_dir: str | Path) -> None:
        path = Path(index_dir)
        path.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(path / "matrix.npz", self.matrix)
        np.savez_compressed(path / "weights.npz", idf=self.idf, doc_norms=self.doc_norms)
        (path / "metadata.json").write_text(json.dumps({"doc_ids": self.doc_ids, "vocab": self.vocab,
                                                        "config": self.config}, ensure_ascii=False), encoding="utf-8")
        size = sum((path / name).stat().st_size for name in ("matrix.npz", "weights.npz", "metadata.json"))
        stats = {"method": self.method_name, "num_docs": len(self.doc_ids), "vocab_size": len(self.vocab),
                 "nnz": int(self.matrix.nnz), "build_time_sec": self.build_time_sec, "index_size_bytes": size,
                 "config_snapshot": self.config, "platform": platform.platform()}
        (path / "build_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, index_dir: str | Path, docstore: DocStore) -> "TfidfRetriever":
        path = Path(index_dir)
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        stats = json.loads((path / "build_stats.json").read_text(encoding="utf-8"))
        with np.load(path / "weights.npz") as weights:
            return cls(docstore, metadata["config"], metadata["doc_ids"], metadata["vocab"],
                       weights["idf"], sparse.load_npz(path / "matrix.npz").tocsr(),
                       weights["doc_norms"], stats["build_time_sec"])

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            return []
        counts = Counter(self._tokens(query))
        weights = [(self.vocab[term], (1.0 + math.log(tf)) * self.idf[self.vocab[term]])
                   for term, tf in counts.items() if term in self.vocab]
        weights = [(col, weight) for col, weight in weights if weight]
        if not weights:
            return []
        cols, values = zip(*weights)
        query_norm = math.sqrt(sum(weight * weight for weight in values))
        if not query_norm:
            return []
        vector = sparse.csr_matrix((values, ([0] * len(cols), cols)), shape=(1, len(self.vocab)), dtype=np.float64)
        dots = (self.matrix @ vector.T).tocoo()
        scores = [(self.doc_ids[row], float(dot / (self.doc_norms[row] * query_norm)), "", "")
                  for row, dot in zip(dots.row, dots.data) if dot > 0 and self.doc_norms[row] > 0]
        ranked = sort_and_rank_results(scores, method=self.method_name, top_k=top_k)
        docs = self.docstore.get_ordered([result.doc_id for result in ranked])
        score_by_id = {result.doc_id: result.score for result in ranked}
        return sort_and_rank_results([(doc.doc_id, score_by_id[doc.doc_id], doc.full_text, doc.title) for doc in docs],
                                     method=self.method_name, top_k=top_k)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--index-dir")
    parser.add_argument("--query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--load-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    subset = config["subset_name"]
    data_path = Path(args.data_dir or config["paths"]["data_dir"]) / subset / "docstore.sqlite"
    index_path = Path(args.index_dir or config["paths"]["index_dir"]) / subset / "tfidf"
    if not data_path.is_file():
        parser.error(f"Document store not found: {data_path}")
    with DocStore(data_path) as store:
        if args.load_only:
            retriever = TfidfRetriever.load(index_path, store)
        else:
            retriever = TfidfRetriever.build_from_docstore(store, config)
            retriever.save(index_path)
        print((index_path / "build_stats.json").read_text(encoding="utf-8"))
        if args.query is not None:
            print(json.dumps([result.to_dict() for result in retriever.search(args.query, args.top_k)],
                             indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
