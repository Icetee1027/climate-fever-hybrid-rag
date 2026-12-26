# 步驟 7 紀錄（Wave 3 三路並行）：Top-K/Reranker、NLI 立場對齊、查詢類型與人工評估工具

- **並行分支與合併**：
  - Wave 3A：`feat/topk-reranker`（`88c626f`）→ `--no-ff` 併入 `main`（`1ebf09b`）
  - Wave 3B：`feat/stance-analysis`（`0e186b7`）→ `--no-ff` 併入 `main`（`ffc4d37`）
  - Wave 3C：`feat/query-human-eval`（`7592ec9`）→ `--no-ff` 併入 `main`（`b4c45e9`）
- **負責代理**：3 隻 `codex-driver`（`Gemini Hydrogen 低`）於 3 座獨立 worktree 同步驅動 3 支 Codex（中／中／低，合計 `71,559` tokens）
- **檔案邊界隔離**：三路各自擁有完全獨立的模組與實驗輸出路徑，合併時零衝突，合併後 `pytest` **67/67 通過（1.00s）**

---

## 一、Wave 3A 子代理做了什麼（Top-K 實驗 ＋ CrossEncoder Reranker）

- 實作 `CrossEncoderReranker`（預設輕量快速的 `cross-encoder/ms-marco-MiniLM-L-6-v2`、支援 M4 MPS）與 `RerankRetriever`（從第一階段取 Top-50 候選重排取 Top-K，保留原排名於 `component_ranks`）。
- 實作 `topk_reranker_eval.py` 評估 `K ∈ {1, 3, 5, 10}` 之 Recall、nDCG、實際上下文 token、截斷率與丟棄率，以及有／無 Reranker 對比。
- **本步誠實紀錄的限制**：三路並行時因 MPS 資源爭搶且 Top-K 重覆跑了 4 輪檢索導致實跑超時，程式與單元測試（59/59）先行合併，實跑與切片優化排入步驟 8 獨佔 MPS 清場執行。

---

## 二、Wave 3B 子代理做了什麼（NLI 立場展示 ＋ 原始 Climate-FEVER 粒度對齊）

- 實作 `StanceClassifier` 與 `TransformersNliBackend`（使用 `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`，動態讀取 `id2label` 不硬寫索引），將證據分為「可能支持／可能反駁／相關但不足以判斷」三類，空類別固定標示「目前未找到」並附模型預測免責聲明。
- 實查原始 `tdiggelm/climate_fever` 資料集並建置可追溯對齊評測（`stance_eval.py`），**誠實揭露了規格書所預警的真實粒度差異**：
  - 總計 `1,535` 筆主張（`SUPPORTS: 654`, `REFUTES: 253`, `NOT_ENOUGH_INFO: 474`, `DISPUTED: 154`，不強塞 `DISPUTED` 進三類）與 `7,675` 筆證據句。
  - **頁面層級對齊率 100%（7,675 / 7,675）**，但因 `mteb/climate-fever` 語料以 Wikipedia 摘要為主而原資料集取自全文句子，**逐字句子對齊率僅 0.27%（21 筆；test 集 13 筆）**，絕不默默排除未對齊筆數。

---

## 三、Wave 3C 子代理做了什麼（1,075 題查詢類型分析 ＋ 擴大人工評估工具）

- 以可重現的規則維度（長度分桶、是否含數值、是否複合句、離線診斷詞彙重疊率）對全部 **1,075 題保留測試集**完成分組統計，發現短主張 Dense 表現最佳（nDCG@10 `0.5148`）、複合多子句使 Dense 下降至 `0.4226`、低詞彙重疊組（n=20，附小樣本警語）三方法皆低迷（約 `0.10–0.12`）。
- 實作雙評分者擴大人工評估工具（`human_eval.py`）：支援分層抽樣產生 `pilot`（n=12）與 `expanded`（n=50）雙人 CSV 表格、計算排除 `N/A` 的 Cohen's kappa、匯出分歧清單與最終仲裁彙整，並撰寫 [docs/human_eval_guidelines.md](../human_eval_guidelines.md)。

---

## 四、檔案佐證

- Top-K 與 Reranker：[src/retrieval/reranker.py](../../src/retrieval/reranker.py)、[src/evaluation/topk_reranker_eval.py](../../src/evaluation/topk_reranker_eval.py)、[tests/test_topk_reranker.py](../../tests/test_topk_reranker.py)
- NLI 立場與粒度對齊：[src/rag/stance.py](../../src/rag/stance.py)、[src/evaluation/stance_eval.py](../../src/evaluation/stance_eval.py)、[tests/test_stance.py](../../tests/test_stance.py)、[alignment_report.json](../../experiments/stance_eval/alignment_report.json)
- 查詢分析與人工評估：[src/evaluation/query_analysis.py](../../src/evaluation/query_analysis.py)、[src/evaluation/human_eval.py](../../src/evaluation/human_eval.py)、[docs/human_eval_guidelines.md](../human_eval_guidelines.md)、[query_type_summary.json](../../experiments/query_type_analysis/query_type_summary.json)、[tests/test_query_human_eval.py](../../tests/test_query_human_eval.py)
