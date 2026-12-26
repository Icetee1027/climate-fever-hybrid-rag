# 步驟 5 紀錄（Wave 2 雙路並行）：RAG 安全管線、1,075 題檢索評測與閘門 3

- **並行分支與合併**：
  - Wave 2A：`feat/rag-pipeline`（`7263c3e`）→ 通過閘門 3 後 `--no-ff` 併入 `main`（`9290ad0`）
  - Wave 2B：`feat/retrieval-eval`（`2179130`）→ 通過閘門 3 後 `--no-ff` 併入 `main`（`b7b4db7`）
- **負責代理**：
  - 實作：2 隻 `codex-driver`（`Gemini Hydrogen 低`）於獨立 worktree 同步驅動 2 支 `Codex 中`（合計 `47,256` tokens）
  - 驗收：`Gate 3 QA Auditor`（`qa-tester`｜`Gemini Hydrogen 中`）

---

## 一、Wave 2A 子代理做了什麼（`src/rag/`）

1. **上下文預算與防 Prompt Injection（`prompt.py`）**
   - 實作 `prepare_context_docs`，嚴格控管單篇上限（1,500 字元）與總上限（8,000 字元），記錄每篇實際送出文字 `provided_text`、`was_truncated` 與 `dropped_doc_ids`。
   - 以 XML `<evidence>` 邊界包裝文件，先跳脫內容中的 `</evidence>`（含大小寫變體），明確指示模型將文件視為不可信資料，絕非系統指令；另提供 `build_no_rag_prompt` 對照。
2. **本機 Ollama 客戶端、引用檢查與斷點續跑（`ollama_client.py`, `citation.py`, `pipeline.py`）**
   - 串接 `http://localhost:11434/api/generate`（`llama3.1:8b`、`temperature=0.1`），實作 `/api/tags` 健康檢查與完整錯誤轉型（`OllamaError` → `status="model_error"` 不崩潰）。
   - 實作自動引用檢查（分離 `valid_cited_ids` / `invalid_cited_ids` 並強制附免責聲明：ID 存在不等於內容支持）。
   - 實作 `run_rag_batch_eval` 支援 JSONL 逐筆追加與斷點續跑（跳過已完成 `(query_id, mode)`）並匯出人工評分表 CSV。

---

## 二、Wave 2B 子代理做了什麼（`src/evaluation/`）

1. **標準 IR 指標模組（`metrics.py`）**：實作 `recall_at_k`、`ndcg_at_k`（分級 DCG）與 `evaluate_rankings`，明確處理無正例查詢（回傳 `None` 並排除於宏平均分母外，不默默計為 0）。
2. **跑完 1,075 題保留 `test` 集正式基準（`retrieval_eval.py`）**：
   - 使用 dev 鎖定參數（RRF `N=200, c=20`）在同一 50,000 篇語料比較三方法，同時量測 50 題 × 3 次重複的冷／熱查詢延遲與自動抽取四類代表性勝負案例：
     - **TF-IDF**：Recall@5 `0.2247`、Recall@10 `0.3001`、nDCG@10 `0.2416`、熱查詢 `28.0 ms`
     - **Dense**：Recall@5 **`0.4157`**、Recall@10 **`0.5155`**、nDCG@10 **`0.4478`**、熱查詢 `238.0 ms`
     - **RRF**：Recall@5 `0.3842`、Recall@10 `0.4997`、nDCG@10 `0.4142`、熱查詢 `278.1 ms`

---

## 三、閘門 3 獨立測試子代理驗證了什麼（Verdict: `PASS`）

1. **檔案完全不重疊**：確認 `wave2-rag` 與 `wave2-eval` 修改路徑交集為 `0`。
2. **RAG 對抗測試**：驗證截斷與 `dropped_doc_ids` 精確一致、`</evidence>` 與 `</EVIDENCE >` 雙變體皆被逃逸、假造 ID 正確標為無效、`no_rag` 0 次檢索、空結果 0 次呼叫 LLM、`OllamaError` 不崩潰、JSONL 續跑 0 次重複呼叫。
3. **1,075 題報表獨立重算**：直接從 `per_query_metrics.jsonl` 全部 1,075 列重算宏平均，與 `summary.json` 誤差 `< 1e-12`；合併回 `main` 後 `pytest` **45/45 通過（0.49s）**。

---

## 四、檔案佐證

- RAG 模組與測試：[src/rag/prompt.py](../../src/rag/prompt.py)、[src/rag/ollama_client.py](../../src/rag/ollama_client.py)、[src/rag/citation.py](../../src/rag/citation.py)、[src/rag/pipeline.py](../../src/rag/pipeline.py)、[tests/test_rag.py](../../tests/test_rag.py)
- 評估模組與測試：[src/evaluation/metrics.py](../../src/evaluation/metrics.py)、[src/evaluation/retrieval_eval.py](../../src/evaluation/retrieval_eval.py)、[tests/test_evaluation.py](../../tests/test_evaluation.py)
- 1,075 題正式評測輸出：[summary.json](../../experiments/retrieval_eval_subset_main/summary.json)、[summary.csv](../../experiments/retrieval_eval_subset_main/summary.csv)、[case_analysis.json](../../experiments/retrieval_eval_subset_main/case_analysis.json)
