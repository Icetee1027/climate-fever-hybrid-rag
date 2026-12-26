"""UI-independent adapters for retrieval, RAG and benchmark results."""
from pathlib import Path
import json
import time

from src.config import load_config
from src.rag import RagPipeline, OllamaClient, prepare_context_docs
from src.rag.prompt import build_rag_prompt

ROOT = Path(__file__).resolve().parents[2]
SCORE_NOTES = {
    "tfidf": "TF-IDF cosine 相似度；與其他方法的分數尺度不同。",
    "dense": "Dense cosine 相似度；與其他方法的分數尺度不同。",
    "rrf": "RRF 排名融合分數；不是 cosine 相似度。",
    "comparison": "TF-IDF cosine、Dense cosine 與 RRF 排名融合分數的尺度不相容，不可直接比較數值。",
}


def build_settings_signature(subset: str, view: str, method: str, top_k: int, run_llm: bool, enable_reranker: bool = False, enable_stance: bool = False) -> tuple:
    return (subset, view, method, top_k, run_llm, enable_reranker, enable_stance)


def is_result_stale(last_settings: tuple | None, current_settings: tuple) -> bool:
    return last_settings != current_settings


def is_likely_non_english(query: str) -> bool:
    """Flag non-ASCII input; this is a heuristic, not language detection."""
    return not query.isascii()


def format_evidence_cards(context_docs: list, citation_check: dict | None) -> list[dict]:
    cited = set((citation_check or {}).get("valid_cited_ids", []))
    fields = ("doc_id", "rank", "score", "method", "title", "provided_text", "was_truncated", "original_chars", "provided_chars")
    return [dict(**{field: getattr(doc, field) for field in fields},
                 is_cited=doc.doc_id in cited,
                 component_ranks=getattr(doc, "component_ranks", None),
                 component_scores=getattr(doc, "component_scores", None)) for doc in context_docs]


class _CaptureRetriever:
    def __init__(self, retriever):
        self.retriever = retriever
        self.results = []

    def search(self, query, top_k=5):
        self.results = self.retriever.search(query, top_k=top_k)
        return self.results


class ClimateRagAppService:
    def __init__(self, subset: str = "subset_main", *, root: Path = ROOT,
                 retrievers: dict | None = None, llm_client=None, config: dict | None = None):
        if subset not in ("smoke", "subset_main"):
            raise ValueError(f"Unsupported subset: {subset}")
        self.root = Path(root)
        self.subset = subset
        self.config = config if config is not None else load_config(self.root / "config" / f"{subset}.yaml")
        cfg = self.config.get("rag", {})
        self.llm_client = llm_client or OllamaClient(cfg.get("ollama_url", "http://localhost:11434/api/generate"),
            cfg.get("model", "llama3.1:8b"), cfg.get("temperature", 0.1), cfg.get("timeout_sec", 180), cfg.get("seed"))
        self.docstore = None
        if retrievers is None:
            from src.data.docstore import DocStore
            from src.retrieval import TfidfRetriever, DenseRetriever, RrfRetriever
            paths = self.config["paths"]
            data_dir = self.root / paths["data_dir"] / subset
            index_dir = self.root / paths["index_dir"] / subset
            store_path = data_dir / "docstore.sqlite"
            if not store_path.is_file():
                raise FileNotFoundError(f"Document store not found: {store_path}")
            self.docstore = DocStore(store_path)
            try:
                tfidf = TfidfRetriever.load(index_dir / "tfidf", self.docstore)
                dense = DenseRetriever.load(index_dir / "dense", self.docstore)
                rrf_options = dict(self.config.get("rrf", {}))
                tuning_path = self.root / paths.get("experiments_dir", "experiments") / "rrf_dev_tuning.json"
                if tuning_path.is_file():
                    best = json.loads(tuning_path.read_text(encoding="utf-8")).get("best", {})
                    rrf_options.update({key: best[key] for key in ("candidate_n", "rrf_c") if key in best})
                retrievers = {"tfidf": tfidf, "dense": dense, "rrf": RrfRetriever(tfidf, dense, **rrf_options)}
            except Exception:
                self.docstore.close()
                raise
        self.retrievers = {name: _CaptureRetriever(retriever) for name, retriever in retrievers.items()}
        self.pipeline = RagPipeline(self.retrievers, self.llm_client, self.config)
        self._reranker = None
        self._stance_classifier = None

    def close(self):
        if self.docstore is not None:
            self.docstore.close()
            self.docstore = None

    def check_ollama_health(self) -> dict:
        return self.llm_client.check_health()

    def run_query(self, query: str, mode: str, top_k: int = 5, run_llm: bool = True,
                  enable_reranker: bool = False, enable_stance: bool = False) -> dict:
        if mode not in ("tfidf", "dense", "rrf", "no_rag"):
            raise ValueError(f"Unsupported mode: {mode}")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if mode != "no_rag" and enable_reranker:
            from src.retrieval import CrossEncoderReranker, RerankRetriever
            if self._reranker is None:
                self._reranker = CrossEncoderReranker()
            capture = self.retrievers[mode]
            original = capture.retriever
            capture.retriever = RerankRetriever(original, self._reranker, candidate_n=50)
            try:
                return self._run_query(query, mode, top_k, run_llm, enable_stance)
            finally:
                capture.retriever = original
        return self._run_query(query, mode, top_k, run_llm, enable_stance)

    def _run_query(self, query: str, mode: str, top_k: int, run_llm: bool, enable_stance: bool) -> dict:
        if mode not in ("tfidf", "dense", "rrf", "no_rag"):
            raise ValueError(f"Unsupported mode: {mode}")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if run_llm:
            response = self.pipeline.run(query, mode, top_k)
            result = response.to_dict()
            cards = format_evidence_cards(response.context_docs, response.citation_check)
        else:
            docs, meta, elapsed, prompt = [], {}, 0.0, ""
            if mode != "no_rag":
                start = time.perf_counter()
                found = self.retrievers[mode].search(query, top_k=top_k)
                elapsed = (time.perf_counter() - start) * 1000
                cfg = self.pipeline.config
                docs, meta = prepare_context_docs(found, cfg.get("max_doc_chars", 1500), cfg.get("max_context_chars", 8000))
                if docs:
                    prompt = build_rag_prompt(query, docs)
            result = {"query": query, "mode": mode, "status": "no_results" if mode != "no_rag" and not docs else "retrieval_only",
                      "answer": "", "error_message": None, "prompt": prompt, "context_docs": [doc.to_dict() for doc in docs],
                      "context_meta": meta, "citation_check": None, "retrieval_latency_ms": elapsed, "generation_latency_ms": 0.0,
                      "top_k": top_k}
            cards = format_evidence_cards(docs, None)
        if mode != "no_rag":
            components = {item.doc_id: item for item in self.retrievers[mode].results}
            for card in cards:
                item = components.get(card["doc_id"])
                if item is not None:
                    card["component_ranks"] = item.component_ranks
                    card["component_scores"] = item.component_scores
        if enable_stance and mode != "no_rag":
            from src.rag import StanceClassifier, group_by_stance
            if self._stance_classifier is None:
                self._stance_classifier = StanceClassifier()
            docs = [{"doc_id": card["doc_id"], "rank": card["rank"], "text": card["provided_text"]} for card in cards]
            result["stance_groups"] = group_by_stance(self._stance_classifier.classify_batch(query, docs))
        result["evidence_cards"] = cards
        return result

    def run_comparison(self, query: str, modes: list[str], top_k: int = 5, run_llm: bool = True,
                       enable_reranker: bool = False, enable_stance: bool = False) -> dict[str, dict]:
        return {mode: self.run_query(query, mode, top_k, run_llm, enable_reranker, enable_stance) for mode in modes}

    @staticmethod
    def load_benchmark_summary(experiments_dir: Path) -> dict | None:
        directory = Path(experiments_dir) / "retrieval_eval_subset_main"
        summary_path = directory / "summary.json"
        if not summary_path.is_file():
            return None
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        cases = directory / "case_analysis.json"
        summary["case_analysis"] = json.loads(cases.read_text(encoding="utf-8")) if cases.is_file() else None
        return summary
