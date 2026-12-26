# 步驟 4 紀錄：RRF 混合檢索、Dev 調參與閘門 2（HW2 零誤差對拍）

- **對應分支與合併**：`feat/rrf-fusion`（`f36f086`）→ 通過閘門 2 後 `--no-ff` 併入 `main`（`1409ce5`）
- **負責代理**：
  - 實作：`Step 4 RRF Driver`（`codex-driver`｜`Gemini Hydrogen 低` 驅動 `Codex 中`，消耗 `20,874` tokens）
  - 驗收：`Gate 2 QA Auditor`（`qa-tester`｜`Gemini Helium 低`，含原 HW2 數值對拍）

---

## 一、實作子代理做了什麼

1. **實作 RRF 融合演算法與 `RrfRetriever`**
   - 依規格實作 `score(d) = Σ 1 / (c + rank_i(d))`（某方法未召回則貢獻 `0`），去重後保留各組件的原始排名（`component_ranks`）與原始分數（`component_scores`），絕不直接混加不同尺度的原始分數。
   - 透過 `sort_and_rank_results` 統一套用 `(-score, doc_id)` 排序，並於 `src/retrieval/__init__.py` 統一匯出三種檢索器。
2. **嚴格僅於 `dev` 集（460 題）進行網格調參**
   - 評估 `candidate_n ∈ {50, 100, 200}` × `rrf_c ∈ {20, 60, 100}`，完全不觸碰 `queries_test.jsonl`。
   - **Dev 集實測發現**：TF-IDF nDCG@10 = `0.2462`、Dense = `0.4314`、最佳 RRF（`candidate_n=200, rrf_c=20`）= `0.4146`（Recall@10 = `0.4910`）。因 Dense 大幅領先 TF-IDF，等權 RRF 略低於純 Dense 但遠勝 TF-IDF，為真實誠實的實驗觀察。

---

## 二、閘門 2 獨立測試子代理驗證了什麼（Verdict: `PASS`）

1. **與原作業 `HW2/hw2.py` 真實數值對拍（核心驗收）**：
   - 在隔離暫存目錄建立相同 5 篇合成語料（含重複詞、大小寫、標點、同分組、`and`/`or`/`not` 句子），同時以原 `HW2/hw2.py` `SearchEngine` 與新 `TfidfRetriever` 跑 4 組查詢。
   - 結果：排序 **100% 一致**，4 組查詢最大絕對誤差皆為 **`MAX_ABS_DIFF = 0.000e+00`**（零浮點誤差！）。
   - 額外測試 `warming and not cooling (or "ice*")`（`top_k=2`），確認不拋布林語法錯且正確截斷 2 筆。
2. **Dense 與 RRF 數學稽核**：
   - 核對 `dense/build_stats.json` 完整記錄 `query_prefix`、`max_length=512`、`IndexFlatIP` 與截斷數 `1,042 / 50,000`。
   - 確認 `rrf.py` 寫死只讀 `queries_dev.jsonl`，未洩漏測試集；手算驗證 RRF 重疊、缺失歸零與對稱同分排序完全正確。
3. **整合測試**：合併回 `main` 後 `pytest` **36/36 通過（0.44s）**。

---

## 三、檔案佐證

- RRF 實作與模組匯出：[src/retrieval/rrf.py](../../src/retrieval/rrf.py)、[src/retrieval/__init__.py](../../src/retrieval/__init__.py)
- RRF 單元測試：[tests/test_rrf.py](../../tests/test_rrf.py)
- Dev 集調參完整數據：[experiments/rrf_dev_tuning.json](../../experiments/rrf_dev_tuning.json)
