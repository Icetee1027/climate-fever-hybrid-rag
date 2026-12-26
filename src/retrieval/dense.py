"""Exact cosine retrieval over sentence-transformer embeddings."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from src.config import load_config
from src.data.docstore import DocStore
from src.retrieval.base import Retriever, SearchResult, sort_and_rank_results


class Encoder(Protocol):
    def encode(self, texts: list[str], *, batch_size: int, normalize_embeddings: bool) -> np.ndarray: ...
    def count_truncated(self, texts: list[str], max_length: int) -> int: ...
    def get_sentence_embedding_dimension(self) -> int: ...


class SentenceTransformerEncoder:
    """Small adapter that keeps model dependencies optional until construction."""

    def __init__(self, model_name: str, max_length: int = 512, device: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=self.device)
        self.model.max_seq_length = max_length

    def encode(self, texts: list[str], *, batch_size: int, normalize_embeddings: bool) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=batch_size, normalize_embeddings=normalize_embeddings), dtype=np.float32)

    def count_truncated(self, texts: list[str], max_length: int) -> int:
        # Tokenize without truncation, including the model's special tokens.
        count = 0
        for start in range(0, len(texts), 256):
            tokens = self.model.tokenizer(texts[start:start + 256], truncation=False, padding=False)
            count += sum(len(ids) > max_length for ids in tokens["input_ids"])
        return count

    def get_sentence_embedding_dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()


def _normalized(vectors: np.ndarray) -> np.ndarray:
    vectors = np.array(vectors, dtype=np.float32, order="C", copy=True)
    if vectors.ndim != 2:
        raise ValueError("Encoder must return a two-dimensional array")
    if not np.isfinite(vectors).all():
        raise ValueError("Encoder returned non-finite embeddings")
    faiss.normalize_L2(vectors)
    return vectors


class DenseRetriever(Retriever):
    def __init__(self, index, doc_ids: list[str], docstore: DocStore, encoder: Encoder, stats: dict):
        self.index = index
        self.doc_ids = doc_ids
        self.docstore = docstore
        self.encoder = encoder
        self.build_stats = stats

    @property
    def method_name(self) -> str:
        return "dense"

    @classmethod
    def build_from_docstore(cls, docstore: DocStore, config: dict, encoder: Encoder | None = None) -> DenseRetriever:
        start = time.perf_counter()
        cfg = config.get("dense", config)
        model_name = cfg.get("model_name", "BAAI/bge-small-en-v1.5")
        max_length = int(cfg.get("max_length", 512))
        batch_size = int(cfg.get("batch_size", 64))
        query_prefix = cfg.get("query_prefix", "Represent this sentence for searching relevant passages: ")
        doc_prefix = cfg.get("doc_prefix", "")
        normalize = cfg.get("normalize_embeddings", True)
        if batch_size <= 0 or max_length <= 0:
            raise ValueError("batch_size and max_length must be positive")
        if cfg.get("index_type", "IndexFlatIP") != "IndexFlatIP":
            raise ValueError("Dense retrieval requires IndexFlatIP")
        if encoder is None:
            encoder = SentenceTransformerEncoder(model_name, max_length, cfg.get("device"))
        docs = list(docstore.iter_all())
        texts = [doc_prefix + doc.full_text for doc in docs]
        truncated = encoder.count_truncated(texts, max_length)
        if texts:
            vectors = _normalized(encoder.encode(texts, batch_size=batch_size, normalize_embeddings=normalize))
            if len(vectors) != len(docs) or vectors.shape[1] == 0:
                raise ValueError("Encoder returned an invalid document embedding shape")
            dim = vectors.shape[1]
        else:
            dim = int(encoder.get_sentence_embedding_dimension())
            if dim <= 0:
                raise ValueError("Encoder embedding dimension must be positive")
            vectors = np.empty((0, dim), dtype=np.float32)
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        stats = dict(method="dense", model_name=model_name, embedding_dim=dim, index_type="IndexFlatIP",
                     device=getattr(encoder, "device", cfg.get("device", "unknown")), batch_size=batch_size,
                     max_length=max_length, query_prefix=query_prefix, doc_prefix=doc_prefix,
                     normalize_embeddings=normalize, num_docs=len(docs), truncated_docs=truncated,
                     truncated_ratio=truncated / len(docs) if docs else 0.0,
                     build_time_sec=time.perf_counter() - start, index_size_bytes=len(faiss.serialize_index(index)),
                     platform=platform.platform())
        return cls(index, [doc.doc_id for doc in docs], docstore, encoder, stats)

    def save(self, index_dir: str | Path) -> None:
        path = Path(index_dir)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "index.faiss"))
        self.build_stats["index_size_bytes"] = (path / "index.faiss").stat().st_size
        (path / "doc_ids.json").write_text(json.dumps(self.doc_ids, ensure_ascii=False, indent=2), encoding="utf-8")
        (path / "build_stats.json").write_text(json.dumps(self.build_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: str | Path, docstore: DocStore, encoder: Encoder | None = None) -> DenseRetriever:
        path = Path(index_dir)
        stats = json.loads((path / "build_stats.json").read_text(encoding="utf-8"))
        doc_ids = json.loads((path / "doc_ids.json").read_text(encoding="utf-8"))
        index = faiss.read_index(str(path / "index.faiss"))
        if index.ntotal != len(doc_ids) or index.d != stats["embedding_dim"]:
            raise ValueError("Dense index metadata does not match the index")
        if encoder is None:
            encoder = SentenceTransformerEncoder(stats["model_name"], stats["max_length"], stats.get("device"))
        return cls(index, doc_ids, docstore, encoder, stats)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if not query.strip() or top_k <= 0 or not self.index.ntotal:
            return []
        vector = _normalized(self.encoder.encode([self.build_stats["query_prefix"] + query],
                             batch_size=self.build_stats["batch_size"],
                             normalize_embeddings=self.build_stats["normalize_embeddings"]))
        if vector.shape != (1, self.index.d):
            raise ValueError("Encoder returned an invalid query embedding shape")
        scores, positions = self.index.search(vector, self.index.ntotal)
        ids = [self.doc_ids[int(pos)] for pos in positions[0] if pos >= 0]
        docs = {doc.doc_id: doc for doc in self.docstore.get_ordered(ids)}
        items = [(self.doc_ids[int(pos)], float(score), docs[self.doc_ids[int(pos)]].full_text,
                  docs[self.doc_ids[int(pos)]].title)
                 for score, pos in zip(scores[0], positions[0]) if pos >= 0 and self.doc_ids[int(pos)] in docs]
        return sort_and_rank_results(items, method="dense", top_k=top_k)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and query an exact dense index")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--index-dir")
    parser.add_argument("--query")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    config = load_config(args.config)
    subset = config["subset_name"]
    data_dir = Path(args.data_dir or config["paths"]["data_dir"]) / subset
    index_dir = Path(args.index_dir or config["paths"]["index_dir"]) / subset / "dense"
    docstore_path = data_dir / "docstore.sqlite"
    if not docstore_path.is_file():
        raise FileNotFoundError(f"Docstore does not exist: {docstore_path}")
    with DocStore(docstore_path) as docstore:
        retriever = DenseRetriever.build_from_docstore(docstore, config)
        retriever.save(index_dir)
        print(json.dumps(retriever.build_stats, indent=2))
        if args.query is not None:
            print(json.dumps([result.to_dict() for result in retriever.search(args.query, args.top_k)], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
