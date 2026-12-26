"""UI-independent adapters for retrieval, RAG and benchmark results."""
from pathlib import Path
import html
import json
import inspect
import re
import time

from src.config import load_config
from src.rag import RagPipeline, OllamaClient, prepare_context_docs
from src.rag.prompt import build_rag_prompt

ROOT = Path(__file__).resolve().parents[2]
SCORE_NOTES = {
    "tfidf": "TF-IDF cosine 相似度；與其他方法的分數尺度不同。",
    "dense": "Dense cosine 相似度；與其他方法的分數尺度不同。",
    "rrf": "RRF 排名融合分數；不是 cosine 相似度。",
    "weighted_rrf": "加權 RRF 排名融合分數；不是 cosine 相似度。",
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
            self.docstore = DocStore(store_path, check_same_thread=False)
            try:
                tfidf = TfidfRetriever.load(index_dir / "tfidf", self.docstore)
                dense = DenseRetriever.load(index_dir / "dense", self.docstore)
                rrf_options = dict(self.config.get("rrf", {}))
                tuning_path = self.root / paths.get("experiments_dir", "experiments") / "rrf_dev_tuning.json"
                tuning = json.loads(tuning_path.read_text(encoding="utf-8")) if tuning_path.is_file() else {}
                if tuning:
                    best = tuning.get("best", {})
                    rrf_options.update({key: best[key] for key in ("candidate_n", "rrf_c") if key in best})
                retrievers = {"tfidf": tfidf, "dense": dense, "rrf": RrfRetriever(tfidf, dense, **rrf_options)}
                weighted = tuning.get("best_weighted")
                if weighted and "weights" in inspect.signature(RrfRetriever).parameters:
                    options = dict(rrf_options)
                    options.update({key: weighted[key] for key in ("candidate_n", "rrf_c", "weights") if key in weighted})
                    if "weights" in options:
                        retrievers["weighted_rrf"] = RrfRetriever(tfidf, dense, **options)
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
        if mode != "no_rag" and mode not in self.retrievers:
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
        if mode != "no_rag" and mode not in self.retrievers:
            raise ValueError(f"Unsupported mode: {mode}")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if run_llm:
            if mode == "weighted_rrf":
                original = self.pipeline.retrievers["rrf"]
                self.pipeline.retrievers["rrf"] = self.retrievers[mode]
                try:
                    response = self.pipeline.run(query, "rrf", top_k)
                finally:
                    self.pipeline.retrievers["rrf"] = original
                response.mode = mode
            else:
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
                    from src.rag.stance import is_low_relevance_result
                    all_low_rel = bool(found) and all(
                        is_low_relevance_result(item.method, item.score, item.component_scores) for item in found
                    )
                    meta["low_relevance"] = all_low_rel
                    prompt = build_rag_prompt(query, docs, low_relevance=all_low_rel)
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
            from src.rag import StanceClassifier, group_by_stance, guard_stance_judgments
            if self._stance_classifier is None:
                self._stance_classifier = StanceClassifier()
            docs = [
                {
                    "doc_id": card["doc_id"],
                    "rank": card["rank"],
                    "text": card["provided_text"],
                    "method": card["method"],
                    "score": card["score"],
                    "component_scores": card.get("component_scores"),
                }
                for card in cards
            ]
            result["stance_groups"] = group_by_stance(guard_stance_judgments(query, docs, self._stance_classifier))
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


def make_text_preview(text: str, max_chars: int = 220) -> str:
    """Make a compact, whitespace-normalized preview without changing the source."""
    text = ' '.join(text.split())
    return text if len(text) <= max_chars else text[:max(0, max_chars - 1)].rstrip() + '…'


def format_settings_summary(settings_tuple: tuple) -> str:
    subset, view, method, top_k, llm, reranker, stance = settings_tuple
    mode = '三方法比較 (TF-IDF / Dense / RRF)' if view == '三方法比較模式' else f'單一方法 ({method})'
    flag = lambda value: '開' if value else '關'
    return (f'子集: {subset} / 模式: {mode} / Top-K: {top_k} / '
            f'Reranker: {flag(reranker)} / 立場標示: {flag(stance)} / LLM: {flag(llm)}')


def build_comparison_overview_rows(results: dict) -> tuple[list[dict], dict]:
    rows, appearances = [], {}
    for method, result in results.items():
        ids = [card['doc_id'] for card in result.get('evidence_cards', [])]
        for doc_id in set(ids):
            appearances.setdefault(doc_id, []).append(method.upper())
        citation = result.get('citation_check') or {}
        rows.append({'方法': method.upper(), '狀態': result['status'],
                     '檢索耗時 (ms)': round(result['retrieval_latency_ms'], 1),
                     '生成耗時 (ms)': round(result['generation_latency_ms'], 1),
                     '有效引用數': len(citation.get('valid_cited_ids', [])),
                     '無效引用數': len(citation.get('invalid_cited_ids', [])),
                     'Top-K 排名文件 IDs': ', '.join(ids) or '無'})
    return rows, {doc_id: methods for doc_id, methods in appearances.items() if len(methods) > 1}


def load_all_benchmark_tables(experiments_dir: Path) -> dict:
    """Return flat display rows for the five benchmark sections."""
    base = Path(experiments_dir)
    def read(path):
        return json.loads((base / path).read_text(encoding='utf-8'))
    def flat(value, prefix=''):
        out = {}
        for key, v in value.items():
            name = f'{prefix}.{key}' if prefix else key
            if isinstance(v, dict):
                out.update(flat(v, name))
            elif isinstance(v, list):
                out[name] = json.dumps(v, ensure_ascii=False) if v else ''
            elif key.endswith('_bytes') and isinstance(v, (float, int)):
                out[name[:-6] + '_MiB'] = round(v / 1048576, 4)
            else:
                out[name] = round(v, 4) if isinstance(v, float) else v
        return out
    summary = read('retrieval_eval_subset_main/summary.json')
    core = []
    for method, values in summary['quality'].items():
        cost = summary['index_cost'].get(method, {})
        latency = summary['latency']['methods'].get(method, {})
        core.append(flat({'method': method, **values['metrics'],
                          'build_time_sec': cost.get('build_time_sec'),
                          'index_size_bytes': cost.get('index_size_bytes'),
                          'cold_mean_ms': latency.get('cold', {}).get('mean_ms'),
                          'warm_mean_ms': latency.get('warm', {}).get('mean_ms')}))
    topk = read('topk_reranker_subset_main/topk_summary.json')
    if isinstance(topk, dict):
        topk = [{'split': split, 'method': method, 'k': k, **values}
                for split, methods in topk.items() for method, ks in methods.items()
                for k, values in ks.items()]
    topk_rows = [flat({'evaluation': 'Top-K', **row}) for row in topk]
    topk_rows += [flat({'evaluation': 'Reranker', **row}) for row in read('topk_reranker_subset_main/reranker_summary.json')]
    alignment = read('stance_eval/alignment_report.json')
    stance = [flat({'evaluation': 'alignment', **alignment})]
    for name, evaluation in read('stance_eval/stance_metrics.json').items():
        for label, metrics in evaluation['per_class'].items():
            stance.append(flat({'evaluation': name, 'label': label, 'sample_count': evaluation['sample_count'],
                                'macro_f1': evaluation['macro_f1'], 'weighted_f1': evaluation['weighted_f1'], **metrics}))
    query_data = read('query_type_analysis/query_type_summary.json')
    queries = [flat({'dimension': group['dimension'], 'bucket': group['bucket'], 'count': group['count'],
                     'method': method, **metrics})
               for group in query_data['groups'] for method, metrics in group['methods'].items()]
    cases_path = base / 'retrieval_eval_subset_main/case_analysis.json'
    if cases_path.is_file():
        for category, cases in json.loads(cases_path.read_text(encoding='utf-8')).items():
            for case in cases[:3]:
                for method, values in case['methods'].items():
                    queries.append(flat({'dimension': category, 'bucket': '案例', 'query': case['text'],
                                         'method': method, **values['metrics']}))
    rag = read('rag_eval_pilot/rag_eval_summary.json')
    rag_rows = [flat({'method': method, 'num_queries': rag['num_queries'], **values})
                for method, values in rag['modes'].items()]
    return {'core': core, 'topk_reranker': topk_rows, 'stance_alignment': stance,
            'query_types': queries, 'rag_pilot': rag_rows}


def format_benchmark_display_tables(experiments_dir: Path) -> dict:
    """Load chart inputs and format the existing flat benchmark rows for display."""
    base = Path(experiments_dir)
    files = {'summary': 'retrieval_eval_subset_main/summary.json',
             'topk': 'topk_reranker_subset_main/topk_summary.json',
             'reranker': 'topk_reranker_subset_main/reranker_summary.json',
             'alignment_report': 'stance_eval/alignment_report.json',
             'stance_metrics': 'stance_eval/stance_metrics.json',
             'query_type': 'query_type_analysis/query_type_summary.json',
             'rag_summary': 'rag_eval_pilot/rag_eval_summary.json'}
    raw = {key: json.loads((base / path).read_text(encoding='utf-8')) for key, path in files.items()}
    case_path = base / 'retrieval_eval_subset_main/case_analysis.json'
    raw['cases'] = json.loads(case_path.read_text(encoding='utf-8')) if case_path.is_file() else {}
    tables = load_all_benchmark_tables(base)
    def formatted(key, value):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if 'rate' in key: return f'{value:.2%}'
            if key.endswith('_ms'): return f'{value:.1f} ms'
            if key.endswith('_MiB'): return f'{value:.4f} MiB'
            if isinstance(value, float): return f'{value:.4f}'
        return value
    return {'raw': raw, **{name: [{k: formatted(k, v) for k, v in row.items()} for row in rows] for name, rows in tables.items()}}


def highlight_inline_citations(answer: str, citation_check: dict | None) -> str:
    """Escape answer text to safe HTML and highlight bracketed valid/invalid citation IDs as pills."""
    if not answer:
        return ""
    valid = set((citation_check or {}).get("valid_cited_ids", []))
    invalid = set((citation_check or {}).get("invalid_cited_ids", []))
    safe = html.escape(answer)
    if not valid and not invalid:
        return safe.replace("\n", "<br>")
    targets = sorted(valid | invalid, key=len, reverse=True)
    escaped_map = {html.escape(doc_id): ("valid" if doc_id in valid else "invalid") for doc_id in targets}
    if escaped_map:
        pattern = re.compile(r"\[([^\[\]]+)\]")
        def _replace(match):
            inner = match.group(1)
            stripped = inner.strip()
            if stripped in escaped_map:
                cls = escaped_map[stripped]
                return f'<span class="cite-pill {cls}">[{stripped}]</span>'
            # Check if multi-citation bracket contains known escaped IDs
            out = inner
            replaced_any = False
            for esc_id, cls in escaped_map.items():
                if esc_id in out:
                    out = out.replace(esc_id, f'<span class="cite-pill {cls}">{esc_id}</span>')
                    replaced_any = True
            return f"[{out}]" if replaced_any else match.group(0)
        safe = pattern.sub(_replace, safe)
    return safe.replace("\n", "<br>")
