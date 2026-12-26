"""Climate RAG application service exports."""
from .service import (ClimateRagAppService, SCORE_NOTES, build_settings_signature,
                      format_evidence_cards, is_likely_non_english, is_result_stale)

__all__ = ["ClimateRagAppService", "SCORE_NOTES", "build_settings_signature",
           "format_evidence_cards", "is_likely_non_english", "is_result_stale",
           "make_text_preview", "format_settings_summary", "build_comparison_overview_rows",
           "load_all_benchmark_tables"]

from .service import (make_text_preview, format_settings_summary, build_comparison_overview_rows,
                      load_all_benchmark_tables)

from .service import format_benchmark_display_tables, highlight_inline_citations
