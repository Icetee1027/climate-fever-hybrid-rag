"""Traditional Chinese Streamlit front end; run from the repository root."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from src.app import (ClimateRagAppService, SCORE_NOTES, build_settings_signature,
                     is_likely_non_english, is_result_stale)
from src.config import load_config
from src.rag import OllamaClient

EXAMPLES = ["Human activity is causing global warming.",
            "Sea levels are rising as the climate warms.",
            "Solar activity explains recent global warming."]


def show_result(result):
    st.subheader(result["mode"].upper())
    if result["status"] == "no_results":
        st.warning("沒有檢索到可用證據，請嘗試其他英文主張或方法。")
    elif result["status"] == "model_error":
        st.error(f"Ollama 生成失敗：{result['error_message']}")
    elif result["status"] == "retrieval_only":
        st.info("僅執行檢索，未呼叫 LLM。" if result['mode'] != 'no_rag' else "未呼叫 LLM；no_rag 不執行檢索。")
    if result.get("answer"):
        st.markdown("#### 生成回答")
        st.write(result["answer"])
    citation = result.get("citation_check")
    if citation is not None:
        valid, invalid = citation.get("valid_cited_ids", []), citation.get("invalid_cited_ids", [])
        st.caption("已引用有效 ID：" + (", ".join(valid) if valid else "無"))
        if invalid:
            st.warning("未在上下文之無效 ID 警告：" + ", ".join(invalid))
        st.caption("自動檢查免責聲明：僅檢查引用 ID 是否存在於上下文，不代表證據支持回答。")
    st.caption(f"檢索 {result['retrieval_latency_ms']:.1f} ms · 生成 {result['generation_latency_ms']:.1f} ms")
    with st.expander("實際送入模型的 Prompt"):
        if result["status"] == "retrieval_only":
            st.caption("預覽：未送出至模型。")
        st.code(result.get("prompt") or "（無）", language=None)
    if result.get("evidence_cards"):
        st.markdown("#### 排名證據")
        st.caption(SCORE_NOTES["comparison"])
        for card in result["evidence_cards"]:
            badges = (" · **[已引用]**" if card["is_cited"] else "")
            if card["was_truncated"]:
                badges += f" · [已截斷] {card['provided_chars']} / {card['original_chars']} 字元"
            with st.container(border=True):
                st.markdown(f"**#{card['rank']} · {card['title'] or card['doc_id']}**{badges}")
                st.caption(f"ID: {card['doc_id']} · {SCORE_NOTES.get(card['method'], card['method'])} {card['score']:.6f}")
                if card.get("component_ranks"):
                    st.caption("RRF 各方法排名：" + ", ".join(f"{k}: {v}" for k, v in card["component_ranks"].items()))
                st.text(card["provided_text"])

    if "stance_groups" in result:
        st.markdown("#### 證據立場（NLI 模型預測）")
        for group in result["stance_groups"].values():
            st.markdown(f"**{group['label_zh']}**")
            if not group["items"]:
                st.write(group["empty_message"])
            for item in group["items"]:
                st.write(f"#{item['rank']} · {item['doc_id']} · {item['confidence']:.2f}")
                st.text(item["text"])
        st.caption(next(iter(result["stance_groups"].values()))["disclaimer"])


def show_benchmark():
    summary = ClimateRagAppService.load_benchmark_summary(ROOT / "experiments")
    for filename, title in (("topk_summary.json", "Top-K 評估"), ("reranker_summary.json", "Reranker 評估"),
                            ("stance_metrics.json", "證據立場評估"), ("query_type_summary.json", "查詢類型分析")):
        for path in sorted((ROOT / "experiments").rglob(filename)):
            import json
            data = json.loads(path.read_text(encoding="utf-8"))
            st.subheader(title)
            st.caption(str(path.relative_to(ROOT)))
            if filename == "stance_metrics.json":
                rows = [{"evaluation": name, "label": label, **values} for name, evaluation in data.items()
                        if isinstance(evaluation, dict) for label, values in evaluation.get("per_class", {}).items()]
                if not rows and "per_class" in data:
                    rows = [{"label": label, **values} for label, values in data["per_class"].items()]
            elif filename == "query_type_summary.json":
                rows = data.get("groups", [])
            else:
                rows = data if isinstance(data, list) else [data]
            st.dataframe(rows, hide_index=True)
    if summary is None:
        st.warning("找不到 subset_main 基準實驗結果。")
        return
    st.subheader("subset_main 保留測試集：1,075 筆主張")
    st.dataframe([{"方法": method, "Recall@5": values["metrics"]["recall@5"],
                   "Recall@10": values["metrics"]["recall@10"], "nDCG@10": values["metrics"]["ndcg@10"]}
                  for method, values in summary["quality"].items()], hide_index=True)
    st.subheader("索引成本與檢索延遲")
    costs, latency = summary["index_cost"], summary["latency"]
    st.dataframe([{"方法": method, "建立時間（秒）": costs.get(method, {}).get("build_time_sec"),
                   "索引大小（bytes）": costs.get(method, {}).get("index_size_bytes"),
                   "冷查詢平均（ms）": values["cold"]["mean_ms"], "熱查詢平均（ms）": values["warm"]["mean_ms"]}
                  for method, values in latency["methods"].items()], hide_index=True)
    st.caption(latency.get("methodology", ""))
    st.subheader("代表性勝負案例")
    cases = summary.get("case_analysis") or {}
    if not cases:
        st.info("沒有案例分析資料。")
    for category, entries in cases.items():
        with st.expander(category):
            for case in entries[:3]:
                st.write(case["text"])
                st.dataframe([{"方法": method, "Recall@5": v["metrics"]["recall@5"],
                               "Recall@10": v["metrics"]["recall@10"], "nDCG@10": v["metrics"]["ndcg@10"]}
                              for method, v in case["methods"].items()], hide_index=True)


def main():
    st.set_page_config(page_title="Climate-FEVER 檢索與 RAG", layout="wide")
    st.title("氣候主張檢索與 RAG")
    st.info("資料集為英文 Climate-FEVER，請輸入 **英文氣候主張**。非英文查詢無法獲得可靠支援。")
    with st.sidebar:
        subset = st.selectbox("資料子集", ["subset_main", "smoke"])
        view = st.radio("檢視模式", ["單一方法", "三方法比較模式"])
        method = st.selectbox("方法", ["rrf", "dense", "tfidf", "no_rag"], disabled=view != "單一方法")
        top_k = st.slider("檢索文件數 top_k", 1, 10, 5)
        enable_reranker = st.checkbox("啟用 CrossEncoder Reranker（前 50 重排）", value=False)
        enable_stance = st.checkbox("啟用證據立場標示（NLI 模型判斷）", value=False)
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
        st.caption("選擇範例或輸入英文主張。")
        cols = st.columns(3)
        for i, example in enumerate(EXAMPLES):
            if cols[i].button(f"範例 {i + 1}", help=example):
                st.session_state["query"] = example
        query = st.text_input("英文氣候主張", key="query")
        if query and is_likely_non_english(query):
            st.warning("偵測到中文或非 ASCII 字元；資料集為英文，非英文查詢不受可靠支援，請使用英文。")
        if st.button("執行檢索", type="primary"):
            if not query.strip():
                st.warning("請輸入英文氣候主張。")
            else:
                try:
                    with st.spinner("載入索引並執行檢索／生成中…"):
                        service = ClimateRagAppService(subset)
                        try:
                            modes = ["tfidf", "dense", "rrf"] if view == "三方法比較模式" else [method]
                            output = service.run_comparison(query, modes, top_k, run_llm, enable_reranker, enable_stance)
                            st.session_state["last_output"] = output
                            st.session_state["last_settings"] = current_settings
                        finally:
                            service.close()
                except Exception as exc:
                    st.session_state.pop("last_output", None)
                    st.session_state.pop("last_settings", None)
                    st.error(f"無法載入或執行檢索：{exc}")
        output = st.session_state.get("last_output")
        if output is not None:
            saved_subset, saved_view, saved_method, saved_top_k, saved_run_llm, _, _ = st.session_state["last_settings"]
            st.caption(f"子集：{saved_subset} / 檢視模式：{saved_view} / 方法：{saved_method} / "
                       f"Top-K：{saved_top_k} / LLM 開關：{'開啟' if saved_run_llm else '關閉'}")
            for result in output.values():
                show_result(result)
    with benchmark:
        show_benchmark()


if __name__ == "__main__":
    main()
