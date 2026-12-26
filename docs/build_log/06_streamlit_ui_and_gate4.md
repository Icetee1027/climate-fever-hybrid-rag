# 步驟 6 紀錄：Streamlit 展示介面與閘門 4 真機 MVP 驗收

- **對應分支與合併**：`feat/streamlit-ui`（`cda3a1b`）→ 通過閘門 4 後 `--no-ff` 併入 `main`（`2240c48`）
- **負責代理**：
  - 實作：`Step 6 Streamlit UI Driver`（`codex-driver`｜`Gemini Hydrogen 低` 驅動 `Codex 中`，消耗 `37,219` tokens）
  - 驗收：`Gate 4 MVP QA Auditor`（`qa-tester`｜`Gemini Hydrogen 低`，含本機 Ollama `llama3.1:8b` 真機測試）

---

## 一、實作子代理做了什麼

1. **介面與邏輯分層（`src/app/service.py`）**
   - 將所有查詢、三方法比較、Ollama 健康檢查、分數尺度免責聲明（`SCORE_NOTES`）、中文查詢啟發式警告（`is_likely_non_english`）、證據卡片格式化與實驗報表讀取全數抽離至無 Streamlit 相依的 `ClimateRagAppService`，方便完整離線單元測試與未來延伸前後端分離。
   - 確保 `format_evidence_cards` 輸出之 `provided_text` 與實際送進 LLM 的文字完全一致，並標記 `[已引用]`、`[已截斷]` 與 RRF 各原始排名。
2. **繁體中文展示介面（`src/app/streamlit_app.py`）**
   - 實作「即時檢索與 RAG 展示」與「基準實驗結果總覽」雙分頁，提供子集切換（`subset_main` / `smoke`）、單一方法與三方法比較模式、`top_k` 滑桿、LLM 開關、範例主張按鈕與本機 Ollama 連線狀態顯示。

---

## 二、閘門 4 真機端到端驗收發現了什麼（Verdict: `PASS`）

在此步驟啟動前，使用者已完成本機 `ollama pull llama3.1:8b`（4.9 GB），因此閘門 4 直接執行真機全鏈路測試：
1. **本機連線與生成驗證**：`check_ollama_health()` 確認 `llama3.1:8b` 可用；對 `"Global warming is caused by human greenhouse gas emissions."` 實跑 RRF RAG（檢索 `600.9 ms`、生成 `36.7 s`）與 `no_rag` 對照組（`17.8 s`）皆成功回傳 `status="ok"`。
2. **上下文逐字一致性**：確認介面收到的 5 張證據卡片 `provided_text` 與實際送入 Ollama 的 `prompt` 內容 **100% 逐字相符**。
3. **真機抓出的重要觀察**：`llama3.1:8b` 仿照 prompt 的 XML 屬性寫成 `(doc_id="Greenhouse_gas")` 而非 `[Greenhouse_gas]`，導致當次 `valid_cited_ids` 為空；此發現後續由使用者互動測試再次確認，並於修正分支 `fix/citation-and-ui-state` 徹底改善（詳見 [09_live_ux_and_prompt_fixes.md](09_live_ux_and_prompt_fixes.md)）。
4. **整合測試**：合併回 `main` 後 `pytest` **54/54 通過（0.52s）**，達成 Phase A 完整可展示 MVP 里程碑。

---

## 三、檔案佐證

- 服務層與 UI 呈現層：[src/app/service.py](../../src/app/service.py)、[src/app/streamlit_app.py](../../src/app/streamlit_app.py)、[src/app/__init__.py](../../src/app/__init__.py)
- 介面與服務單元測試：[tests/test_app.py](../../tests/test_app.py)
