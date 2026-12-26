# 步驟 9 紀錄：真機互動回饋驅動之三輪 UX 與 Prompt 精準修正

本階段由使用者實際操作網頁介面並回報真實痛點所觸發，共執行 3 條獨立修正分支，皆由 `codex-driver` 驅動 Codex 修復並驗證後 `--no-ff` 併入 `main`：

---

## 一、修正 1：`fix/citation-and-ui-state`（`7330624` → 合併 `7529ec1`｜Codex 低 `15,931` tokens）

- **使用者實測發現**：
  1. 範例 1 下模型輸出原始 `<evidence doc_id="...">` 標籤，導致頁面顯示「已引用有效 ID：無」。
  2. 側邊欄切換成三方法比較或關閉 LLM 後，畫面仍殘留先前單一方法的舊回答。
- **實作修正內容**：
  - 在 `prompt.py` 禁止輸出原始 XML 標籤並明確要求方括號引用；在 `citation.py` 兼容 `[ID]`、`[ID1, ID2]` 與 `doc_id="ID"` 備援解析。
  - 在 `service.py` 新增 `build_settings_signature` 與 `is_result_stale`，於 `streamlit_app.py` 偵測任何設定變更即清除舊結果並提示重新執行，同時印出設定快照。
- **真機驗證**：重跑範例 1 驗證 `valid_cited_ids=['Greenhouse_gas', 'Attribution_of_recent_climate_change']`、`has_<evidence_in_answer=False`、高亮 2 張卡片，`pytest` **55/55 通過**。

---

## 二、修正 2：`fix/ui-ux-overhaul`（`db423bb` → 合併 `df4d3ad`｜Codex 中 `35,697` tokens）

- **使用者實測發現**：三方法比較模式將所有回答與證據全文垂直堆疊導致頁面極長不好看，且希望一併改善其他不人性化之處。
- **主控診斷並一次修完的 7 項 UX 改善**：
  1. **三方法並排＋子分頁**：頂部先給三方法比較總覽表與重複文件統計，接著三欄固定高度（`340px`）捲動回答區並排對照，詳細證據／Prompt／立場收進三個子分頁。
  2. **精簡預覽＋折疊展開**：移除會爆版的原始等寬 `st.text()` 全文直印，改以 220 字元自動換行預覽搭配可折疊的實際送入模型完整原文。
  3. **索引與模型常駐快取**：`ClimateRagAppService` 套用 `@st.cache_resource` 並同步在 `docstore.py` 補上 `check_same_thread=False`，解決跨執行緒操作 SQLite 風險，重複查詢免重載 76 MB FAISS 與 BGE 模型。
  4. **有意義的範例按鈕**：以主題文字（🌍 / 🌊 / ☀️）取代「範例 1/2/3」，補上清除按鈕與對齊輸入列。
  5. **完整設定快照與側邊欄防呆**：補回 Reranker／立場狀態顯示、比較模式不再誤印單一方法名、選 `no_rag` 時自動停用無效控制項。
  6. **三欄並排立場檢視**：可能支持／可能反駁／不足以判斷改三欄對照。
  7. **基準實驗 5 子分頁**：透過 `load_all_benchmark_tables` 完整攤平巢狀 JSON、補 KPI 指標卡並轉 `MiB`。
- **驗證**：`pytest` **71/71 通過**、Streamlit 無頭渲染 `AppTest` **0 例外**。

---

## 三、修正 3：`fix/prompt-citation-leak`（`fd5b82c` → 合併 `89df0b2`｜Codex 低 `10,535` tokens）

- **使用者貼出實測輸出揪出的隱蔽 Bug**：在測試否定主張 `"Humans are not the primary cause of global warming."` 時，TF-IDF 與 Dense 的 Top-5 並不含 `Greenhouse_gas`，卻雙雙冒出「無效 ID 警告：`Greenhouse_gas`」——根因是修正 1 在 `prompt.py` 寫死了氣候範例句與 `[Greenhouse_gas]`，被 8B 模型逐字照抄！
- **順帶驗證 NLI 沒反掉**：主控現場以 MPS 與 CPU 對比測試 `DeBERTa-v3`，確認正面主張 `entailment 0.96`、否定主張 `contradiction 0.99`（完全一致），證實對否定主張判為「可能反駁」是正確行為；同時在結果頂部補印 `查詢主張` 讓截圖一目了然。
- **實作修正與驗證**：移除所有寫死範例 ID，改為動態列出本次 **`Allowed doc_ids: ...`** 白名單；實機三方法重跑同一否定主張，三組皆達 **`invalid_cited_ids=[]`**、`greenhouse_gas_hallucinated=False`，`pytest` **71/71 通過**。

---

## 四、檔案佐證

- Prompt 與引用解析：[src/rag/prompt.py](../../src/rag/prompt.py)、[src/rag/citation.py](../../src/rag/citation.py)
- 重構後介面與服務層：[src/app/streamlit_app.py](../../src/app/streamlit_app.py)、[src/app/service.py](../../src/app/service.py)
- SQLite 跨執行緒快取修正：[src/data/docstore.py](../../src/data/docstore.py)
- 對應測試：[tests/test_rag.py](../../tests/test_rag.py)、[tests/test_app.py](../../tests/test_app.py)
