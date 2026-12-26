"""Traditional Chinese Streamlit front end; run from the repository root."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from src.app import (ClimateRagAppService, SCORE_NOTES, build_settings_signature,
                     is_likely_non_english, is_result_stale, make_text_preview,
                     format_settings_summary, build_comparison_overview_rows, load_all_benchmark_tables)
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
            badges = (' · **[已引用]**' if card['is_cited'] else '')
            if card['was_truncated']:
                badges += f" · [已截斷] {card['provided_chars']} / {card['original_chars']} 字元"
            with st.container(border=True):
                st.markdown(f"**#{card['rank']} · {card['title'] or card['doc_id']}**{badges}")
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
    st.subheader('三方法比較總覽')
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption('重複文件：' + ('；'.join(f"{doc_id}（{' / '.join(methods)}）" for doc_id, methods in overlap.items()) or '無'))
    if run_llm:
        st.markdown('#### 並排回答')
        for col, (method, result) in zip(st.columns(3), output.items()):
            with col:
                st.markdown(f'**{method.upper()}**')
                with st.container(height=340, border=True):
                    show_status(result)
                    if result.get('answer'):
                        st.write(result['answer'])
                show_citations(result)
    tabs = st.tabs(['TF-IDF 證據與細節', 'Dense 證據與細節', 'RRF 證據與細節'])
    for tab, result in zip(tabs, output.values()):
        with tab:
            if not run_llm:
                show_status(result)
                show_citations(result)
            show_details(result, compare=True)


def show_benchmark():
    try:
        tables = load_all_benchmark_tables(ROOT / 'experiments')
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f'無法載入基準實驗結果：{exc}')
        return
    tabs = st.tabs(['核心檢索與延遲', 'Top-K 與 Reranker', '立場與粒度對齊', '查詢類型與勝負案例', 'RAG 試跑摘要'])
    with tabs[0]:
        core = tables['core']
        best_ndcg = max(core, key=lambda row: row['ndcg@10'])
        best_recall = max(core, key=lambda row: row['recall@10'])
        dense = next(row for row in core if row['method'] == 'dense')
        tfidf = next(row for row in core if row['method'] == 'tfidf')
        cols = st.columns(3)
        cols[0].metric('最佳 nDCG@10', f"{best_ndcg['ndcg@10']:.4f}", best_ndcg['method'].upper())
        cols[1].metric('最佳 Recall@10', f"{best_recall['recall@10']:.4f}", best_recall['method'].upper())
        cols[2].metric('語意 vs TF-IDF 提升', f"{dense['ndcg@10'] - tfidf['ndcg@10']:+.4f}", 'nDCG@10 差值')
        st.caption('subset_main 保留測試集；冷／熱查詢耗時不含索引載入。索引大小以 MiB 表示。')
        st.dataframe(core, hide_index=True, use_container_width=True)
    for tab, key in zip(tabs[1:], ['topk_reranker', 'stance_alignment', 'query_types', 'rag_pilot']):
        with tab:
            st.dataframe(tables[key], hide_index=True, use_container_width=True)
            if key == 'stance_alignment':
                st.caption('句子與摘要的粒度不同；立場評估的樣本及對齊率請一併參考。')
            elif key == 'query_types':
                st.caption('查詢類型為表面規則診斷；詞彙重疊需要標準文件 ID，無法在即時查詢使用。')
            elif key == 'rag_pilot':
                st.caption('試跑樣本數有限；引用存在率僅檢查 ID，不代表證據支持回答。')


def main():
    st.set_page_config(page_title="Climate-FEVER 檢索與 RAG", layout="wide")
    st.title("氣候主張檢索與 RAG")
    st.info("資料集為英文 Climate-FEVER，請輸入 **英文氣候主張**。非英文查詢無法獲得可靠支援。")
    with st.sidebar:
        subset = st.selectbox("資料子集", ["subset_main", "smoke"])
        view = st.radio("檢視模式", ["單一方法", "三方法比較模式"])
        method = st.selectbox("方法", ["rrf", "dense", "tfidf", "no_rag"], disabled=view != "單一方法")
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
    live, benchmark = st.tabs(["即時檢索與 RAG 展示", "基準實驗結果總覽"])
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
                        modes = ['tfidf', 'dense', 'rrf'] if view == '三方法比較模式' else [method]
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
