# 步驟 8 紀錄：UI 整合、Phase B 正式實測、README 與閘門 5 總檢

- **對應分支與合併**：`feat/final-experiments-readme`（`3e2f305`）→ 通過閘門 5 後 `--no-ff` 併入 `main`（`584a0a7`）
- **負責代理**：
  - 實作：`Step 8 Final Integration Driver`（`codex-driver`｜`Gemini Hydrogen 低` 驅動 `Codex 低` 兩輪，共耗 `96,632` tokens）
  - 驗收：`Gate 5 Final QA Auditor`（`qa-tester`｜`Gemini Helium 低`，142 個數值自動化追溯稽核）

---

## 一、實作子代理做了什麼

1. **將 Phase B 進階功能整合進 Streamlit 與套件介面**
   - 在 `service.py` 與 `streamlit_app.py` 補上 Reranker 與 NLI 立場標示開關，採用**懶載入（Lazy Load）**確保預設啟動輕量快速，並將兩個旗標納入設定簽章以維持狀態一致性；基準總覽頁擴充顯示所有進階實驗表格；`.agents/` 加入 `.gitignore`。
2. **獨佔 MPS 清場完成全部 Phase B 實測**
   - **Top-K 切片優化＋Reranker 實測**（`num_queries=200`, `seed=42`, M4 MPS）：一次取 Top-10 切片算 K=1/3/5/10 提速 4 倍；實測 `ms-marco-MiniLM-L-6-v2` zero-shot 重排對 Dense（`0.4722 → 0.4516`, +350.8 ms）與 RRF（`0.4530 → 0.4482`, +356.9 ms）反而略降，成為極具價值的權衡實證。
   - **NLI 立場雙層評測**：除原有 `verbatim_in_abstract_eval`（n=13）外，補跑 `sentence_level_gold_eval`（n=300 頁面配對之原句，Macro-F1 `0.4727`、`not_enough_info` F1 `0.7441`），明確區分摘要粒度落差與模型本身分類能力。
   - **雙人人工評估表與真機 RAG 試跑**：產出 `pilot`（12 題 × 4 模式 = 48 列）與 `expanded`（50 題 × 4 模式 = 200 列）雙人評分表，並完成 6 題 × 4 模式 = 24 次本機 `llama3.1:8b` 實跑。
3. **撰寫完整可追溯之 `README.md`**
   - 彙整全部重現指令、六大實驗結果表與完整限制說明。

---

## 二、閘門 5 獨立測試子代理驗證了什麼（Verdict: `PASS`）

1. **142 個實驗數值自動化追溯比對**：逐一比對 `README.md` 與 `experiments/` 內所有 JSON 輸出（Dev 調參、1,075 題檢索、Top-K、Reranker、立場對齊與指標、查詢類型、RAG Pilot），結果 **`checked=142, mismatches=0`**。
2. **誠實度與交付條件稽核**：確認未隱藏 `unaligned_count=7654` 與 `DISPUTED=154`、確認 `human_eval` 與 `rag_eval_pilot` 檔案完整、確認 UI 設定簽章與懶載入正確。
3. **全套回歸測試**：合併回 `main` 後 `pytest` **68/68 通過（0.94s）**。

---

## 三、檔案佐證

- Top-K 與 Reranker 數據：[topk_summary.json](../../experiments/topk_reranker_subset_main/topk_summary.json)、[reranker_summary.json](../../experiments/topk_reranker_subset_main/reranker_summary.json)
- 立場雙層評測數據：[stance_metrics.json](../../experiments/stance_eval/stance_metrics.json)、[stance_metrics.csv](../../experiments/stance_eval/stance_metrics.csv)
- 雙人人工評估模板：[experiments/human_eval/](../../experiments/human_eval/)
- 真機 4 模式 RAG Pilot：[experiments/rag_eval_pilot/](../../experiments/rag_eval_pilot/)
- 專案主文件：[README.md](../../README.md)
