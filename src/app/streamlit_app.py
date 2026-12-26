"""Modern editorial Traditional Chinese Streamlit UI for Climate-RAG."""
import html
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from src.app import (
    ClimateRagAppService,
    SCORE_NOTES,
    build_comparison_overview_rows,
    build_settings_signature,
    format_benchmark_display_tables,
    format_settings_summary,
    highlight_inline_citations,
    is_likely_non_english,
    is_result_stale,
    make_text_preview,
)
from src.app.charts import (
    build_latency_tradeoff_chart,
    build_query_type_chart,
    build_rag_pilot_chart,
    build_reranker_comparison_chart,
    build_retrieval_quality_chart,
    build_stance_confusion_heatmap,
    build_topk_tradeoff_chart,
)
from src.config import load_config
from src.rag import OllamaClient

EXAMPLE_CLAIMS = [
    ("🌍 人類活動與暖化", "Human activity is causing global warming."),
    ("🌊 暖化與海平面上升", "Sea levels are rising as the climate warms."),
    ("☀️ 太陽活動解釋暖化", "Solar activity explains recent global warming."),
    ("🚫 否定人類主因（反駁）", "Humans are not the primary cause of global warming."),
]

METHOD_META = {
    "weighted_rrf": ("Weighted RRF", "#0F766E", "加權混合（最佳）"),
    "dense": ("Dense", "#0284C7", "語意向量"),
    "rrf": ("Equal RRF", "#D97706", "等權混合"),
    "tfidf": ("TF-IDF", "#64748B", "HW2 關鍵字"),
    "no_rag": ("No-RAG", "#94A3B8", "純模型對照"),
}

CUSTOM_CSS = """
<style>
  /* Compact top spacing & hide noisy Streamlit deploy button */
  .block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1380px;
  }
  [data-testid="stAppDeployButton"] { display: none !important; }
  [data-testid="stMarkdownContainer"] { line-height: 1.65; }

  /* Compact editorial top header bar */
  .top-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.25rem 0 0.85rem 0;
    margin-bottom: 0.6rem;
    border-bottom: 1px solid #E2E8F0;
  }
  .brand-title {
    font-size: 1.65rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.15;
  }
  .brand-sub {
    font-size: 0.88rem;
    color: #475569;
    margin: 0.15rem 0 0 0;
  }
  .header-chips {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
  }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    border-radius: 999px;
    padding: 0.22rem 0.72rem;
    font-size: 0.78rem;
    font-weight: 600;
    background: #FFFFFF;
    color: #334155;
    border: 1px solid #E2E8F0;
  }
  .chip-teal {
    background: #CCFBF1;
    color: #0F766E;
    border-color: #99F6E4;
  }
  .chip-ok {
    background: #ECFDF5;
    color: #047857;
    border-color: #A7F3D0;
  }
  .chip-warn {
    background: #FFFBEB;
    color: #B45309;
    border-color: #FDE68A;
  }
  .chip-err {
    background: #FFF1F2;
    color: #BE123C;
    border-color: #FECDD3;
  }
  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
  }
  .dot-ok { background: #10B981; }
  .dot-warn { background: #F59E0B; }
  .dot-err { background: #F43F5E; }

  /* Search bar surface */
  [data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #CBD5E1 !important;
    border-radius: 14px !important;
    padding: 0.75rem 0.9rem !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
  }

  /* Run context ribbon */
  .run-ribbon {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem 1rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.65rem 1rem;
    margin: 0.65rem 0 0.9rem 0;
  }
  .run-claim {
    font-size: 0.96rem;
    font-weight: 700;
    color: #0F172A;
  }
  .run-meta {
    font-size: 0.78rem;
    color: #64748B;
  }

  /* Answer card & inline citation pills */
  .answer-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #0F766E;
    border-radius: 12px;
    padding: 1.15rem 1.3rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    font-size: 0.97rem;
    line-height: 1.75;
    color: #1E293B;
    margin-bottom: 0.65rem;
  }
  .answer-label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #0F766E;
    margin-bottom: 0.5rem;
  }
  .cite-pill {
    display: inline-block;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.78em;
    font-weight: 600;
    padding: 0.05rem 0.42rem;
    border-radius: 6px;
    margin: 0 0.08rem;
    vertical-align: baseline;
  }
  .cite-pill.valid {
    background: #D1FAE5;
    color: #065F46;
    border: 1px solid #A7F3D0;
  }
  .cite-pill.invalid {
    background: #FFE4E6;
    color: #9F1239;
    border: 1px solid #FECDD3;
  }

  /* Citation & status summary bar */
  .cite-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
    margin: 0.35rem 0 0.4rem 0;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    border-radius: 999px;
    padding: 0.14rem 0.55rem;
    font-size: 0.75rem;
    font-weight: 600;
  }
  .badge.cited { background: #D1FAE5; color: #065F46; }
  .badge.truncated { background: #FEF3C7; color: #92400E; }
  .badge.invalid { background: #FFE4E6; color: #9F1239; }
  .badge.nli { background: #E2E8F0; color: #334155; }
  .badge.rank-chip {
    background: #F1F5F9;
    color: #475569;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-weight: 500;
  }

  /* Evidence source card */
  .src-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.35rem;
  }
  .rank-circle {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 22px;
    height: 22px;
    border-radius: 50%;
    background: #0F766E;
    color: #FFFFFF;
    font-size: 0.75rem;
    font-weight: 700;
    flex-shrink: 0;
  }
  .rank-circle.muted {
    background: #64748B;
  }
  .src-title {
    font-size: 0.94rem;
    font-weight: 700;
    color: #0F172A;
  }
  .src-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.76rem;
    color: #64748B;
    margin-bottom: 0.45rem;
  }
  .src-preview {
    font-size: 0.86rem;
    color: #334155;
    line-height: 1.55;
    margin-bottom: 0.35rem;
  }

  /* Compare method header strip */
  .method-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.55rem 0.85rem;
    border-radius: 10px 10px 0 0;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-bottom: none;
    border-top: 4px solid #64748B;
    font-weight: 700;
    color: #0F172A;
    font-size: 0.92rem;
  }
  .method-tag {
    font-size: 0.74rem;
    font-weight: 500;
    color: #64748B;
  }

  /* Stance column headers */
  .stance-head {
    font-size: 0.86rem;
    font-weight: 700;
    padding: 0.4rem 0.65rem;
    border-radius: 8px;
    margin-bottom: 0.5rem;
  }
  .stance-supports { background: #ECFDF5; color: #065F46; border-left: 3px solid #10B981; }
  .stance-refutes { background: #FFF1F2; color: #9F1239; border-left: 3px solid #F43F5E; }
  .stance-nei { background: #F1F5F9; color: #334155; border-left: 3px solid #64748B; }

  /* KPI metric polish */
  [data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #0F766E;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
  }

  /* Sidebar group header */
  .sb-section {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin: 0.8rem 0 0.35rem 0;
  }
  .sb-status {
    border-radius: 10px;
    padding: 0.65rem 0.8rem;
    font-size: 0.82rem;
    line-height: 1.45;
    border: 1px solid #E2E8F0;
    background: #FFFFFF;
  }

  /* Clean example buttons */
  div.stButton > button {
    border-radius: 10px;
    font-weight: 500;
  }
</style>
"""


@st.cache_resource
def get_service(subset):
    from threading import RLock
    return ClimateRagAppService(subset), RLock()


def weighted_available():
    try:
        from src.retrieval import RrfRetriever
        data = json.loads((ROOT / "experiments" / "rrf_dev_tuning.json").read_text(encoding="utf-8"))
        return bool(data.get("best_weighted", {}).get("weights")) and "weights" in inspect.signature(RrfRetriever).parameters
    except (OSError, ValueError, TypeError):
        return False


def show_status(result):
    if result["status"] == "no_results":
        st.warning("沒有檢索到可用證據，請嘗試其他英文主張或方法。")
    elif result["status"] == "model_error":
        st.error(f"Ollama 生成失敗：{result['error_message']}")
    elif result["status"] == "retrieval_only":
        st.info("僅執行檢索，未呼叫 LLM。" if result["mode"] != "no_rag" else "未呼叫 LLM；no_rag 不執行檢索。")


def show_citations(result, compact=False):
    citation = result.get("citation_check")
    pills = []
    if citation is not None:
        valid = citation.get("valid_cited_ids", [])
        invalid = citation.get("invalid_cited_ids", [])
        pills.append(f'<span class="badge cited">有效引用 {len(valid)}</span>')
        if invalid:
            pills.append(f'<span class="badge invalid">無效引用 {len(invalid)}</span>')
    pills.append(f'<span class="badge rank-chip">檢索 {result["retrieval_latency_ms"]:.0f} ms</span>')
    if result["generation_latency_ms"] > 0:
        pills.append(f'<span class="badge rank-chip">生成 {result["generation_latency_ms"] / 1000:.1f} s</span>')
    st.markdown(f'<div class="cite-bar">{"".join(pills)}</div>', unsafe_allow_html=True)

    if citation is not None:
        valid = citation.get("valid_cited_ids", [])
        invalid = citation.get("invalid_cited_ids", [])
        if valid and not compact:
            valid_html = " ".join(f'<span class="cite-pill valid">[{html.escape(v)}]</span>' for v in valid)
            st.markdown(f'<div style="font-size:0.82rem;color:#475569;margin-bottom:0.25rem;">引用來源：{valid_html}</div>', unsafe_allow_html=True)
        if invalid:
            st.warning("未在上下文之無效 ID 警告：" + ", ".join(invalid))
        if not compact:
            st.caption("自動檢查免責聲明：僅驗證引用 ID 存在於本次上下文，不代表內容必然支持論點。")


def show_evidence_list(result, compare=False):
    cards = result.get("evidence_cards") or []
    if not cards:
        if result["mode"] == "no_rag":
            st.caption("No-RAG 模式不執行文件檢索。")
        return
    st.markdown(f"**📚 排名證據來源（共 {len(cards)} 篇）**")
    st.caption(SCORE_NOTES["comparison"])
    for card in cards:
        cited = bool(card.get("is_cited"))
        title = html.escape(str(card.get("title") or card["doc_id"]))
        doc_id_esc = html.escape(str(card["doc_id"]))
        badges = ""
        if cited:
            badges += '<span class="badge cited">已引用</span>'
        if card.get("was_truncated"):
            badges += f'<span class="badge truncated">已截斷 {card["provided_chars"]}/{card["original_chars"]} 字</span>'
        comp_html = ""
        if card.get("component_ranks"):
            chips = " ".join(
                f'<span class="badge rank-chip">{html.escape(str(k).upper())} #{v}</span>'
                for k, v in card["component_ranks"].items()
            )
            comp_html = f'<div class="cite-bar">{chips}</div>'
        circle_cls = "" if cited else "muted"
        preview = html.escape(make_text_preview(card["provided_text"], max_chars=210))
        with st.container(border=True):
            st.markdown(
                f'<div class="src-header">'
                f'<span class="rank-circle {circle_cls}">{card["rank"]}</span>'
                f'<span class="src-title">{title}</span>{badges}'
                f'</div>'
                f'<div class="src-meta">'
                f'<span class="badge rank-chip">{doc_id_esc}</span>'
                f'<span>{html.escape(card["method"].upper())} 分數 {card["score"]:.4f}</span>'
                f'</div>'
                f'{comp_html}'
                f'<div class="src-preview">{preview}</div>',
                unsafe_allow_html=True,
            )
            with st.expander(f"展開實際送入模型的完整原文（{card['provided_chars']} 字元）", expanded=cited and not compare):
                st.write(card["provided_text"])


def show_stance_panel(result):
    if "stance_groups" not in result:
        return
    groups = result["stance_groups"]
    st.markdown("**🧭 證據立場分組（NLI 模型自動判斷）**")
    st.caption(next(iter(groups.values()))["disclaimer"])
    style_map = {
        "likely_supports": "stance-supports",
        "likely_refutes": "stance-refutes",
        "not_enough_info": "stance-nei",
    }
    for col, (key, group) in zip(st.columns(3), groups.items()):
        with col:
            cls = style_map.get(key, "stance-nei")
            count = len(group["items"])
            st.markdown(f'<div class="stance-head {cls}">{group["label_zh"]}（{count}）</div>', unsafe_allow_html=True)
            if not group["items"]:
                st.caption("目前未找到")
            for item in group["items"]:
                with st.container(border=True):
                    trunc_badge = ' <span class="badge nli">NLI 已截斷</span>' if item.get("was_truncated") else ""
                    st.markdown(
                        f'**#{item["rank"]} · {html.escape(str(item["doc_id"]))}**{trunc_badge}',
                        unsafe_allow_html=True,
                    )
                    st.progress(min(max(float(item["confidence"]), 0.0), 1.0), text=f"信心度 {item['confidence']:.0%}")
                    st.caption(item["reason"])
                    with st.expander("展開原文"):
                        st.write(item["text"])


def show_prompt_expander(result):
    with st.expander("檢視實際送入模型的 Prompt"):
        if result["status"] == "retrieval_only":
            st.caption("預覽模式：此 Prompt 尚未送出至模型。")
        st.code(result.get("prompt") or "（無）", language=None)


def show_single_result(result):
    label, color, desc = METHOD_META.get(result["mode"], (result["mode"].upper(), "#0F766E", ""))
    has_sources = bool(result.get("evidence_cards"))
    if has_sources:
        left, right = st.columns([1.35, 1.0], gap="large")
    else:
        left, right = st.container(), None

    with left:
        show_status(result)
        if result.get("answer"):
            rendered = highlight_inline_citations(result["answer"], result.get("citation_check"))
            st.markdown(
                f'<div class="answer-card" style="border-left-color:{color}">'
                f'<div class="answer-label" style="color:{color}">{html.escape(label)} · {html.escape(desc)} · 生成回答</div>'
                f'<div>{rendered}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        show_citations(result, compact=False)
        show_stance_panel(result)
        show_prompt_expander(result)

    if right is not None:
        with right:
            show_evidence_list(result, compare=False)


def show_comparison(output, run_llm):
    rows, overlap = build_comparison_overview_rows(output)
    with st.expander(f"📊 {len(output)} 方法檢索總覽與重複文件統計", expanded=True):
        st.dataframe(rows, hide_index=True, width="stretch")
        if overlap:
            chips = " ".join(
                f'<span class="badge cited">{html.escape(doc_id)}（{" / ".join(methods)}）</span>'
                for doc_id, methods in overlap.items()
            )
            st.markdown(f'<div class="cite-bar"><span style="font-size:0.8rem;color:#475569;font-weight:600;">跨方法共同命中：</span>{chips}</div>', unsafe_allow_html=True)
        else:
            st.caption("跨方法共同命中：無")

    if run_llm:
        st.markdown("#### 💬 多方法並排回答對照")
        cols = st.columns(len(output), gap="medium")
        for col, (method, result) in zip(cols, output.items()):
            label, color, desc = METHOD_META.get(method, (method.upper(), "#64748B", ""))
            with col:
                st.markdown(
                    f'<div class="method-head" style="border-top-color:{color}">'
                    f'<span>{html.escape(label)}</span>'
                    f'<span class="method-tag">{html.escape(desc)}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                with st.container(height=320, border=True):
                    show_status(result)
                    if result.get("answer"):
                        rendered = highlight_inline_citations(result["answer"], result.get("citation_check"))
                        st.markdown(f'<div style="font-size:0.9rem;line-height:1.68;color:#1E293B;">{rendered}</div>', unsafe_allow_html=True)
                show_citations(result, compact=True)

    st.markdown("#### 🔍 各方法證據來源與詳細資訊")
    tabs = st.tabs([METHOD_META.get(m, (m.upper(), "", ""))[0] for m in output])
    for tab, result in zip(tabs, output.values()):
        with tab:
            if not run_llm:
                show_status(result)
                show_citations(result, compact=False)
            show_evidence_list(result, compare=True)
            show_stance_panel(result)
            show_prompt_expander(result)


def show_benchmark():
    try:
        tables = format_benchmark_display_tables(ROOT / "experiments")
        raw = tables["raw"]
        summary = raw["summary"]
        quality = summary["quality"]
        best = max(quality, key=lambda m: quality[m]["metrics"]["ndcg@10"])
        ndcg = quality[best]["metrics"]["ndcg@10"]
        baseline = quality["tfidf"]["metrics"]["ndcg@10"]
        recall = max(v["metrics"]["recall@10"] for v in quality.values())
        pilot = raw["rag_summary"]["modes"]
        cols = st.columns(4)
        cols[0].metric(f"最佳 nDCG@10（{best}）", f"{ndcg:.4f}", f"{(ndcg / baseline - 1) * 100:+.1f}% vs TF-IDF" if baseline else None)
        cols[1].metric("最佳 Recall@10", f"{recall:.4f}")
        cols[2].metric("保留測試集規模", f"{quality[best]['num_evaluated_queries']:,} 題")
        cols[3].metric("RAG Pilot 有效引用無幻覺", f"{min(v['all_citations_in_context_rate'] for v in pilot.values()):.0%}", f"無效 ID {sum(v['invalid_citation_count'] for v in pilot.values())}")
        st.caption("註：數據來自 50,000 篇 `subset_main` 與 1,075 題保留測試集；高解析 2× PNG 圖檔已同步匯出至 `experiments/charts/`。")

        tabs = st.tabs(["核心檢索與延遲", "Top-K 與 Reranker", "立場分析與粒度對齊", "查詢類型與勝負案例", "RAG 實測試跑"])
        with tabs[0]:
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.altair_chart(build_retrieval_quality_chart(summary), width="stretch")
            with c2:
                st.altair_chart(build_latency_tradeoff_chart(summary), width="stretch")
            with st.expander("檢視格式化數據明細表"):
                st.dataframe(tables["core"], hide_index=True, width="stretch")
        with tabs[1]:
            st.altair_chart(build_topk_tradeoff_chart(raw["topk"]), width="stretch")
            st.caption("K=5 與 K=10 的取捨：隨 K 增加召回率上升，但 K=10 時上下文丟檔率急升（Dense 達 97.5%）。")
            st.altair_chart(build_reranker_comparison_chart(raw["reranker"]), width="stretch")
            with st.expander("檢視格式化數據明細表"):
                st.dataframe(tables["topk_reranker"], hide_index=True, width="stretch")
        with tabs[2]:
            alignment = raw["alignment_report"]
            a, b, c = st.columns(3)
            a.metric("頁面層級對齊率", f"{alignment['page_match_rate']:.0%}", f"{alignment['page_matched_count']:,} / {alignment['total_evidence_items']:,}")
            b.metric("摘要逐字句子對齊率", f"{alignment['sentence_match_rate']:.2%}", f"{alignment['sentence_in_doc_matched_count']} 筆")
            c.metric("原句層級 NLI Macro-F1", f"{raw['stance_metrics']['sentence_level_gold_eval']['macro_f1']:.4f}", "n = 300 句")
            st.altair_chart(build_stance_confusion_heatmap(raw["stance_metrics"]), width="stretch")
            st.caption("原始 Climate-FEVER 證據句取自維基全文，而 MTEB 語料以摘要為主，因此兩者分開呈報。")
            with st.expander("檢視格式化數據明細表"):
                st.dataframe(tables["stance_alignment"], hide_index=True, width="stretch")
        with tabs[3]:
            dimensions = {"長度（短 / 中 / 長）": "length_bucket", "是否複合句": "is_compound", "是否含數值": "has_numeric", "詞彙重疊率": "lexical_overlap_bucket"}
            dimension = st.selectbox("選擇查詢類型維度", list(dimensions))
            st.altair_chart(build_query_type_chart(raw["query_type"], dimensions[dimension]), width="stretch")
            st.caption("表面規則僅供誤差分析；低詞彙重疊組僅 20 題，估計具波動性。")
            st.markdown("##### 代表性勝負案例")
            case_cols = st.columns(2, gap="medium")
            for idx, (category, cases) in enumerate(raw["cases"].items()):
                with case_cols[idx % 2]:
                    with st.expander(f"案例類別：{category}（{len(cases)} 筆）"):
                        for case in cases[:2]:
                            st.markdown(f"**{case.get('text', '')}**")
                            st.caption(" · ".join(f"{m}: nDCG@10 {v['metrics'].get('ndcg@10', 0):.3f}" for m, v in case.get("methods", {}).items()))
            with st.expander("檢視格式化數據明細表"):
                st.dataframe(tables["query_types"], hide_index=True, width="stretch")
        with tabs[4]:
            st.altair_chart(build_rag_pilot_chart(raw["rag_summary"]), width="stretch")
            st.caption("每模式 6 題保留測試集真機實測（24 次 Ollama 呼叫）；四組無效引用 ID 皆為 0。")
            with st.expander("檢視格式化數據明細表"):
                st.dataframe(tables["rag_pilot"], hide_index=True, width="stretch")
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f"無法載入基準實驗結果：{exc}")


def main():
    st.set_page_config(page_title="Climate-RAG · 氣候主張證據檢索與 RAG", page_icon="🌍", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    has_weighted = weighted_available()

    with st.sidebar:
        st.markdown("### ⚙️ 系統控制面板")
        st.markdown('<div class="sb-section">檢索設定</div>', unsafe_allow_html=True)
        subset = st.selectbox("資料子集", ["subset_main", "smoke"])
        view = st.radio("檢視模式", ["單一方法", "三方法比較模式"])
        method_options = (["weighted_rrf"] if has_weighted else []) + ["rrf", "dense", "tfidf", "no_rag"]
        method = st.selectbox("檢索方法", method_options, disabled=view != "單一方法")
        irrelevant = view == "單一方法" and method == "no_rag"
        top_k = st.slider("檢索文件數 Top-K", 1, 10, 5, disabled=irrelevant)

        st.markdown('<div class="sb-section">進階模組</div>', unsafe_allow_html=True)
        enable_reranker = st.checkbox("啟用 CrossEncoder Reranker（前 50 重排）", value=False, disabled=irrelevant)
        enable_stance = st.checkbox("啟用 NLI 證據立場分組", value=False, disabled=irrelevant)
        if irrelevant:
            enable_reranker = False
            enable_stance = False
        run_llm = st.toggle("啟用本機 Ollama 生成回答", value=True)

        st.markdown('<div class="sb-section">本機服務狀態</div>', unsafe_allow_html=True)
        cfg = load_config(ROOT / "config" / f"{subset}.yaml").get("rag", {})
        model_name = cfg.get("model", "llama3.1:8b")
        client = OllamaClient(cfg.get("ollama_url", "http://localhost:11434/api/generate"), model_name)
        health = client.check_health()
        if not health["reachable"]:
            status_chip = '<span class="chip chip-err"><span class="dot dot-err"></span>Ollama 未連線</span>'
            st.markdown(f'<div class="sb-status"><strong style="color:#BE123C;">● Ollama 未連線</strong><br><span style="color:#64748B;">{html.escape(str(health["error"]))}</span></div>', unsafe_allow_html=True)
        elif not health["model_available"]:
            status_chip = '<span class="chip chip-warn"><span class="dot dot-warn"></span>缺少 llama3.1:8b</span>'
            st.markdown(f'<div class="sb-status"><strong style="color:#B45309;">● 缺少模型 {html.escape(model_name)}</strong><br>請執行 <code>ollama pull {html.escape(model_name)}</code></div>', unsafe_allow_html=True)
        else:
            status_chip = f'<span class="chip chip-ok"><span class="dot dot-ok"></span>Ollama · {html.escape(model_name)} 就緒</span>'
            st.markdown(f'<div class="sb-status"><strong style="color:#047857;">● 本機推論就緒</strong><br><span style="color:#64748B;">模型：{html.escape(model_name)}（離線可用）</span></div>', unsafe_allow_html=True)

    # Compact editorial header bar (fits cleanly above the fold)
    corpus_label = "50,000 篇語料" if subset == "subset_main" else "2,000 篇測試語料"
    st.markdown(
        f'<div class="top-header">'
        f'<div><div class="brand-title">Climate-RAG</div>'
        f'<div class="brand-sub">英文氣候主張證據檢索與本機 RAG 驗證平台</div></div>'
        f'<div class="header-chips">'
        f'<span class="chip chip-teal">{corpus_label}</span>'
        f'<span class="chip">僅支援英文主張查詢</span>'
        f'{status_chip}'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    live, benchmark = st.tabs(["🔎 即時檢索與 RAG 展示", "📊 數據視覺化與基準實驗總覽"])
    with live:
        current_settings = build_settings_signature(subset, view, method, top_k, run_llm, enable_reranker, enable_stance)
        if st.session_state.get("last_output") is not None and is_result_stale(
            st.session_state.get("last_settings"), current_settings
        ):
            st.session_state.pop("last_output", None)
            st.session_state.pop("last_settings", None)
            st.info("側邊欄設定已變更，舊結果已清除；請點擊「執行檢索」以套用目前設定。")

        if "_pending_query" in st.session_state:
            st.session_state["query"] = st.session_state.pop("_pending_query")

        # Unified single-row search bar
        with st.form("query_form"):
            c_in, c_go, c_clr = st.columns([7.5, 1.5, 1.0], vertical_alignment="bottom")
            with c_in:
                query = st.text_input(
                    "英文氣候主張",
                    key="query",
                    placeholder="輸入英文氣候主張，例如：Human activity is causing global warming.",
                    label_visibility="collapsed",
                )
            with c_go:
                submitted = st.form_submit_button("🔍 執行檢索", type="primary", width="stretch")
            with c_clr:
                cleared = st.form_submit_button("清除", width="stretch")

        # Compact 1-row quick example chips
        ex_cols = st.columns(len(EXAMPLE_CLAIMS), gap="small")
        for col, (label, example) in zip(ex_cols, EXAMPLE_CLAIMS):
            if col.button(label, help=example, width="stretch"):
                st.session_state["_pending_query"] = example
                st.rerun()

        if cleared:
            st.session_state["_pending_query"] = ""
            st.session_state.pop("last_output", None)
            st.session_state.pop("last_settings", None)
            st.rerun()

        if query and is_likely_non_english(query):
            st.warning("偵測到中文或非 ASCII 字元；Climate-FEVER 資料集為英文，請改用英文主張以獲得可靠檢索結果。")

        if submitted:
            if not query.strip():
                st.warning("請輸入英文氣候主張。")
            else:
                try:
                    with st.spinner("檢索證據與生成回答中…"):
                        service, lock = get_service(subset)
                        modes = (
                            (["tfidf", "dense", "rrf"] + (["weighted_rrf"] if "weighted_rrf" in service.retrievers else []))
                            if view == "三方法比較模式"
                            else [method]
                        )
                        with lock:
                            output = service.run_comparison(query, modes, top_k, run_llm, enable_reranker, enable_stance)
                        st.session_state["last_output"] = output
                        st.session_state["last_settings"] = current_settings
                        st.session_state["last_query"] = query
                except Exception as exc:
                    st.session_state.pop("last_output", None)
                    st.session_state.pop("last_settings", None)
                    st.error(f"無法載入或執行檢索：{exc}")

        output = st.session_state.get("last_output")
        if output is not None:
            saved_query = html.escape(str(st.session_state.get("last_query", "")))
            summary_str = html.escape(format_settings_summary(st.session_state["last_settings"]))
            st.markdown(
                f'<div class="run-ribbon">'
                f'<div class="run-claim">“{saved_query}”</div>'
                f'<div class="run-meta">{summary_str}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if view == "三方法比較模式":
                show_comparison(output, run_llm)
            else:
                show_single_result(next(iter(output.values())))
        else:
            st.markdown(
                '<div style="text-align:center;padding:2.2rem 1rem;color:#64748B;background:#FFFFFF;border:1px dashed #CBD5E1;border-radius:14px;margin-top:0.8rem;">'
                '<div style="font-size:1.05rem;font-weight:700;color:#334155;margin-bottom:0.35rem;">輸入英文氣候主張，或點擊上方範例按鈕開始</div>'
                '<div style="font-size:0.86rem;">左側面板可切換單一方法（預設 <b>Weighted RRF</b>）與多方法比較、調整 Top-K、開啟 Reranker 與 NLI 立場分析</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    with benchmark:
        show_benchmark()


if __name__ == "__main__":
    main()
