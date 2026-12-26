"""Traditional Chinese Streamlit front end; run from the repository root."""
import sys
import json
import inspect
import html
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from src.app import (ClimateRagAppService, SCORE_NOTES, build_settings_signature,
                     is_likely_non_english, is_result_stale, make_text_preview,
                     format_settings_summary, build_comparison_overview_rows, load_all_benchmark_tables)
from src.app import format_benchmark_display_tables
from src.app.charts import (build_retrieval_quality_chart, build_latency_tradeoff_chart,
    build_topk_tradeoff_chart, build_reranker_comparison_chart, build_stance_confusion_heatmap,
    build_query_type_chart, build_rag_pilot_chart)
from src.config import load_config
from src.rag import OllamaClient

EXAMPLES = ["Human activity is causing global warming.",
            "Sea levels are rising as the climate warms.",
            "Solar activity explains recent global warming."]


@st.cache_resource
def get_service(subset):
    # The service captures retrieval state, so serialize access across sessions.
    from threading import RLock
    return ClimateRagAppService(subset), RLock()


def show_status(result):
    if result['status'] == 'no_results':
        st.warning('沒有檢索到可用證據，請嘗試其他英文主張或方法。')
    elif result['status'] == 'model_error':
        st.error(f"Ollama 生成失敗：{result['error_message']}")
    elif result['status'] == 'retrieval_only':
        st.info('僅執行檢索，未呼叫 LLM。' if result['mode'] != 'no_rag' else '未呼叫 LLM；no_rag 不執行檢索。')


def show_citations(result):
    citation = result.get('citation_check')
    if citation is not None:
        valid, invalid = citation.get('valid_cited_ids', []), citation.get('invalid_cited_ids', [])
        st.caption(f"引用：有效 {len(valid)} · 無效 {len(invalid)} | 有效 ID：" + (', '.join(valid) or '無'))
        if invalid:
            st.warning('未在上下文之無效 ID 警告：' + ', '.join(invalid))
        st.caption('自動檢查免責聲明：僅檢查引用 ID 是否存在於上下文，不代表證據支持回答。')
    st.caption(f"檢索 {result['retrieval_latency_ms']:.1f} ms · 生成 {result['generation_latency_ms']:.1f} ms")


def show_details(result, compare=False):
    with st.expander('實際送入模型的 Prompt'):
        if result['status'] == 'retrieval_only':
            st.caption('預覽：未送出至模型。')
        st.code(result.get('prompt') or '（無）', language=None)
    if result.get('evidence_cards'):
        st.markdown('#### 排名證據')
        st.caption(SCORE_NOTES['comparison'])
        for card in result['evidence_cards']:
            badges = (' <span class="badge cited">[已引用]</span>' if card['is_cited'] else '')
            if card['was_truncated']:
                badges += f' <span class="badge truncated">[已截斷]</span> {card["provided_chars"]} / {card["original_chars"]} 字元'
            with st.container(border=True):
                st.markdown(f"**#{card['rank']} · {html.escape(str(card['title'] or card['doc_id']))}**{badges}", unsafe_allow_html=True)
                st.caption(f"ID: {card['doc_id']} · {SCORE_NOTES.get(card['method'], card['method'])} {card['score']:.6f}")
                if card.get('component_ranks'):
                    st.caption('RRF 各方法排名：' + ', '.join(f'{k}: {v}' for k, v in card['component_ranks'].items()))
                st.write(make_text_preview(card['provided_text'], max_chars=220))
                with st.expander(f"展開實際送入模型的完整原文（{card['provided_chars']} 字元）", expanded=card['is_cited'] and not compare):
                    st.write(card['provided_text'])
    if 'stance_groups' in result:
        st.markdown('#### 證據立場（NLI 模型預測）')
        groups = result['stance_groups']
        st.caption(next(iter(groups.values()))['disclaimer'])
        for col, group in zip(st.columns(3), groups.values()):
            with col:
                st.markdown(f"**{group['label_zh']}**")
                if not group['items']:
                    st.write('目前未找到')
                for item in group['items']:
                    with st.container(border=True):
                        st.write(f"#{item['rank']} · {item['doc_id']} · 信心度 {item['confidence']:.2f}")
                        if item.get("was_truncated"):
                            st.caption("[NLI 輸入已截斷]")
                        st.caption(item['reason'])
                        with st.expander('展開完整原文'):
                            st.write(item['text'])


def show_result(result):
    st.subheader(result['mode'].upper())
    show_status(result)
    if result.get('answer'):
        st.markdown('#### 生成回答')
        st.write(result['answer'])
    show_citations(result)
    show_details(result)


def show_comparison(output, run_llm):
    rows, overlap = build_comparison_overview_rows(output)
    st.subheader(f'{len(output)} 方法比較總覽')
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption('重複文件：' + ('；'.join(f"{doc_id}（{' / '.join(methods)}）" for doc_id, methods in overlap.items()) or '無'))
    if run_llm:
        st.markdown('#### 並排回答')
        for col, (method, result) in zip(st.columns(len(output)), output.items()):
            with col:
                st.markdown(f'<div class="method {method}">{method.upper()}</div>', unsafe_allow_html=True)
                with st.container(height=340, border=True):
                    show_status(result)
                    if result.get('answer'):
                        st.write(result['answer'])
                show_citations(result)
    tabs = st.tabs([f'{method.upper()} 證據與細節' for method in output])
    for tab, result in zip(tabs, output.values()):
        with tab:
            if not run_llm:
                show_status(result)
                show_citations(result)
            show_details(result, compare=True)


def show_benchmark():
    try:
        tables = format_benchmark_display_tables(ROOT / 'experiments')
        raw = tables['raw']
        summary = raw['summary']
        quality = summary['quality']
        best = max(quality, key=lambda m: quality[m]['metrics']['ndcg@10'])
        ndcg = quality[best]['metrics']['ndcg@10']
        baseline = quality['tfidf']['metrics']['ndcg@10']
        recall = max(v['metrics']['recall@10'] for v in quality.values())
        pilot = raw['rag_summary']['modes']
        cols = st.columns(4)
        cols[0].metric('最佳 nDCG@10', f'{ndcg:.4f}', f'{(ndcg / baseline - 1) * 100:+.0f}% vs TF-IDF' if baseline else None)
        cols[1].metric('最佳 Recall@10', f'{recall:.4f}')
        cols[2].metric('測試查詢規模', f"{quality[best]['num_evaluated_queries']:,} 題")
        cols[3].metric('RAG Pilot 引用有效性', f"{min(v['all_citations_in_context_rate'] for v in pilot.values()):.0%}", f"無效 ID {sum(v['invalid_citation_count'] for v in pilot.values())}")
        st.caption('引用有效性僅檢查引用 ID 是否存在；沒有引用的回答也可能通過此檢查。')
        tabs = st.tabs(['核心檢索與延遲', 'Top-K 與 Reranker', '立場分析與粒度對齊', '查詢類型與勝負案例', 'RAG 實測試跑'])
        with tabs[0]:
            st.altair_chart(build_retrieval_quality_chart(summary), use_container_width=True)
            st.altair_chart(build_latency_tradeoff_chart(summary), use_container_width=True)
            with st.expander('檢視格式化數據明細表'): st.dataframe(tables['core'], hide_index=True, use_container_width=True)
        with tabs[1]:
            st.altair_chart(build_topk_tradeoff_chart(raw['topk']), use_container_width=True)
            st.caption('K=5 與 K=10 的取捨：留意截斷及丟檔率；K=5 仍可能發生截斷。')
            st.altair_chart(build_reranker_comparison_chart(raw['reranker']), use_container_width=True)
            with st.expander('檢視格式化數據明細表'): st.dataframe(tables['topk_reranker'], hide_index=True, use_container_width=True)
        with tabs[2]:
            alignment = raw['alignment_report']
            a, b = st.columns(2)
            a.metric('頁面對齊率', f"{alignment['page_match_rate']:.0%}")
            b.metric('摘要逐字對齊率', f"{alignment['sentence_match_rate']:.2%}")
            st.altair_chart(build_stance_confusion_heatmap(raw['stance_metrics']), use_container_width=True)
            st.caption('句子與摘要粒度不同；句子評估獨立於摘要逐字對齊。')
            with st.expander('檢視格式化數據明細表'): st.dataframe(tables['stance_alignment'], hide_index=True, use_container_width=True)
        with tabs[3]:
            dimensions = {'長度': 'length_bucket', '複合句': 'is_compound', '數值': 'has_numeric', '詞彙重疊': 'lexical_overlap_bucket'}
            dimension = st.selectbox('查詢類型維度', list(dimensions))
            st.altair_chart(build_query_type_chart(raw['query_type'], dimensions[dimension]), use_container_width=True)
            st.caption('表面規則僅供診斷；詞彙重疊依賴標準文件 ID。')
            for category, cases in raw['cases'].items():
                for case in cases[:2]:
                    with st.container(border=True):
                        st.markdown(f"**{category}**")
                        st.write(case.get('text', ''))
                        st.caption(' · '.join(f"{m}: nDCG@10 {v['metrics'].get('ndcg@10', 0):.3f}" for m, v in case.get('methods', {}).items()))
            with st.expander('檢視格式化數據明細表'): st.dataframe(tables['query_types'], hide_index=True, use_container_width=True)
        with tabs[4]:
            st.altair_chart(build_rag_pilot_chart(raw['rag_summary']), use_container_width=True)
            st.caption('每種模式僅 6 題；引用檢出率與引用 ID 有效性是不同指標。耗時包含檢索與生成。')
            with st.expander('檢視格式化數據明細表'): st.dataframe(tables['rag_pilot'], hide_index=True, use_container_width=True)
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f'無法載入基準實驗結果：{exc}')


def weighted_available():
    try:
        from src.retrieval import RrfRetriever
        data = json.loads((ROOT / 'experiments' / 'rrf_dev_tuning.json').read_text(encoding='utf-8'))
        return bool(data.get('best_weighted', {}).get('weights')) and 'weights' in inspect.signature(RrfRetriever).parameters
    except (OSError, ValueError, TypeError):
        return False


def main():
    st.set_page_config(page_title="Climate-FEVER 檢索與 RAG", layout="wide")
    st.markdown("""<style>
    .hero {padding: 1.4rem 0 1rem; line-height:1.6} .hero h1 {margin:0; color:#0F172A}
    .pill {display:inline-block; border-radius:999px; padding:.2rem .7rem; background:#DDF3EF; color:#0F766E; font-size:.8rem; margin:.2rem}
    [data-testid="stMetric"] {background:white; border:1px solid #E2E8F0; border-left:4px solid #0F766E; border-radius:12px; padding:1rem}
    [data-testid="stMarkdownContainer"] {line-height:1.6}
    .method {padding:.7rem; border-top:4px solid #64748B; border-radius:8px; font-weight:700; background:white}
    .method.dense {border-color:#0284C7} .method.rrf {border-color:#D97706} .method.weighted_rrf {border-color:#0F766E}
    .badge {border-radius:999px; padding:.15rem .5rem; font-size:.8rem} .cited {background:#D1FAE5;color:#065F46} .truncated {background:#FEF3C7;color:#92400E} .invalid {background:#FFE4E6;color:#9F1239} .nli {background:#E2E8F0;color:#334155}
    </style><div class="hero"><h1>Climate-RAG</h1><p>以可檢視的證據探索氣候主張</p><span class="pill">50,000 篇氣候語料</span><span class="pill">本機離線 Ollama</span><span class="pill">三／四方法檢索對照</span></div>""", unsafe_allow_html=True)
    has_weighted = weighted_available()
    st.info("資料集為英文 Climate-FEVER，請輸入 **英文氣候主張**。非英文查詢無法獲得可靠支援。")
    with st.sidebar:
        subset = st.selectbox("資料子集", ["subset_main", "smoke"])
        view = st.radio("檢視模式", ["單一方法", "三方法比較模式"])
        method = st.selectbox("方法", ["rrf", "dense", "tfidf"] + (["weighted_rrf"] if has_weighted else []) + ["no_rag"], disabled=view != "單一方法")
        irrelevant = view == "單一方法" and method == "no_rag"
        top_k = st.slider("檢索文件數 top_k", 1, 10, 5, disabled=irrelevant)
        enable_reranker = st.checkbox("啟用 CrossEncoder Reranker（前 50 重排）", value=False, disabled=irrelevant)
        enable_stance = st.checkbox("啟用證據立場標示（NLI 模型判斷）", value=False, disabled=irrelevant)
        if irrelevant:
            enable_reranker = False
            enable_stance = False
        run_llm = st.toggle("呼叫 Ollama LLM 生成回答", value=True)
        cfg = load_config(ROOT / "config" / f"{subset}.yaml").get("rag", {})
        client = OllamaClient(cfg.get("ollama_url", "http://localhost:11434/api/generate"), cfg.get("model", "llama3.1:8b"))
        health = client.check_health()
        if not health["reachable"]:
            st.error("Ollama 無法連線：" + str(health["error"]))
        elif not health["model_available"]:
            st.warning("Ollama 已連線，但缺少模型。請執行 `ollama pull llama3.1:8b`。")
        else:
            st.success("Ollama 已連線，模型可用")
    live, benchmark = st.tabs(["即時檢索與 RAG 展示", "數據視覺化與基準實驗總覽"])
    with live:
        current_settings = build_settings_signature(subset, view, method, top_k, run_llm, enable_reranker, enable_stance)
        if st.session_state.get("last_output") is not None and is_result_stale(
                st.session_state.get("last_settings"), current_settings):
            st.session_state.pop("last_output", None)
            st.session_state.pop("last_settings", None)
            st.info("設定已變更，舊結果已清除；請重新點擊「執行檢索」以套用目前設定。")
        st.caption('選擇範例或輸入英文主張。')
        cols = st.columns(3)
        labels = ['🌍 人類活動與暖化', '🌊 暖化與海平面上升', '☀️ 太陽活動與暖化']
        for col, label, example in zip(cols, labels, EXAMPLES):
            if col.button(label, help=example):
                st.session_state['query'] = example
        if st.button('清除'):
            st.session_state['query'] = ''
            st.session_state.pop('last_output', None)
            st.session_state.pop('last_settings', None)
        with st.form('query_form'):
            query = st.text_input('英文氣候主張', key='query')
            submitted = st.form_submit_button('執行檢索', type='primary')
        if query and is_likely_non_english(query):
            st.warning('偵測到中文或非 ASCII 字元；資料集為英文，非英文查詢不受可靠支援，請使用英文。')
        if submitted:
            if not query.strip():
                st.warning('請輸入英文氣候主張。')
            else:
                try:
                    with st.spinner('載入索引並執行檢索／生成中…'):
                        service, lock = get_service(subset)
                        modes = (['tfidf', 'dense', 'rrf'] + (['weighted_rrf'] if 'weighted_rrf' in service.retrievers else [])) if view == '三方法比較模式' else [method]
                        with lock:
                            output = service.run_comparison(query, modes, top_k, run_llm, enable_reranker, enable_stance)
                        st.session_state['last_output'] = output
                        st.session_state['last_settings'] = current_settings
                        st.session_state['last_query'] = query
                except Exception as exc:
                    st.session_state.pop('last_output', None)
                    st.session_state.pop('last_settings', None)
                    st.error(f'無法載入或執行檢索：{exc}')
        output = st.session_state.get("last_output")
        if output is not None:
            saved_query = st.session_state['last_query']
            st.caption(f"查詢主張：{saved_query}")
            st.caption(format_settings_summary(st.session_state['last_settings']))
            if view == '三方法比較模式':
                show_comparison(output, run_llm)
            else:
                show_result(next(iter(output.values())))
    with benchmark:
        show_benchmark()


if __name__ == "__main__":
    main()
