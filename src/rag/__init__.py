"""Public RAG interfaces, loaded lazily to support module execution."""
from importlib import import_module

_EXPORTS = {"ContextDoc": "prompt", "prepare_context_docs": "prompt", "build_rag_prompt": "prompt",
            "build_no_rag_prompt": "prompt", "OllamaClient": "ollama_client", "OllamaError": "ollama_client",
            "extract_cited_doc_ids": "citation", "validate_citations": "citation", "RagResponse": "pipeline",
            "StanceClassifier": "stance", "StanceJudgment": "stance", "group_by_stance": "stance",
            "guard_stance_judgments": "stance", "is_question_query": "stance", "is_low_relevance_result": "stance",
            "RagPipeline": "pipeline", "run_rag_batch_eval": "pipeline", "summarize_rag_eval_jsonl": "pipeline", "sample_test_queries": "pipeline"}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
