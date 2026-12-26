# 步驟 1 紀錄：HW3 逆向盤點、環境建置與共用契約

- **對應分支與合併**：`feat/bootstrap`（`0be761b`）→ `--no-ff` 併入 `main`（`6ecf2ba`）
- **負責代理**：`Step 1 Bootstrap Driver`（`codex-driver`｜`Gemini Hydrogen 低` 驅動 `Codex gpt-6.1-terra 低`，消耗 `12,519` tokens）
- **驗證方式**：Codex 本地 `pytest` 自檢與核心套件匯入驗證（非閘門步驟）

---

## 一、主控事前盤點結論（輸入條件）

開工前由主控直接唯讀檢查本機環境與原作業 `115598053_HW3/`，確立了 4 項關鍵設計前提：
1. **HW2 精確數學規格**：斷詞為 `[A-Za-z0-9]+` 轉小寫（預設不去停用詞、不做 stemming/lemmatization），文件與查詢權重皆為 `(1 + ln(tf)) × ln(N / df)`，採 cosine similarity 與 `(-score, doc_id)` 同分排序。
2. **發現原作業 2 個隱藏 Bug**：
   - `hw2.py` 的 `search()` 使用不分大小寫 `re.I` 偵測 `AND/OR/NOT/()/"/*`，導致氣候主張出現普通英文 `and`/`or`/`not` 就會誤切布林檢索並漏截斷 `[:top_k]`。
   - `hw1.py` 循序掃描 `02.warc` 並依掃描順序回傳文件，破壞原本的檢索分數排名。
3. **Python 3.14 相容性避雷**：本機預設 `python3` 為 `3.14.3`，改選已安裝的 `python3.13` 建立專案 `.venv`，避免 `faiss-cpu`、`torch` 缺預編譯 wheel。
4. **原作業保護**：原作業目錄不含大檔 `postings.txt` 與 `02.warc`，新專案獨立建於新目錄，對原作業全程零修改。

---

## 二、子代理實際完成了什麼

1. **初始化 Git 倉庫與隔離環境**
   - 建立 `main` 初始提交（`460fd62`）後開立 `feat/bootstrap` 分支。
   - 以 `python3.13` 建立 `.venv` 並安裝完整相依套件（`numpy`, `scipy`, `datasets`, `huggingface_hub`, `pyyaml`, `requests`, `pytest`, `streamlit`, `faiss-cpu`, `torch`, `sentence-transformers`, `scikit-learn`），驗證 `torch 2.16.0` 且 **Apple Silicon `mps: True`**。
   - 提前檢測本機 Ollama 服務：確認 daemon 可連線但尚未拉取 `llama3.1:8b`，提前向使用者預警以免步驟 5 卡住。
2. **建立專案骨架、分層設定與差異文件**
   - 建立設定繼承載入器與三層 YAML 設定：`default.yaml`、`smoke.yaml`（2,000 篇／30 題）與 `subset_main.yaml`（50,000 篇／全部 1,535 題，30/70 切分，`seed=42`）。
   - 撰寫 HW3 差異文件，清楚記錄保留項目與必須修正的 2 個 Bug。
3. **鎖定下游並行波次的唯讀契約**
   - 定義不可變資料類別 `Document`、`SearchResult`（含 `component_ranks`、`component_scores` 與序列化方法）、抽象基類 `Retriever`，以及統一執行 `(-score, doc_id)` 排序的 `sort_and_rank_results`。

---

## 三、驗證結果與檔案佐證

- **測試結果**：`pytest` **5/5 通過（0.02s）**，涵蓋設定合併、`SearchResult` 往返序列化、同分 tie-break 與空輸入處理。
- **主要產出佐證**：
  - 共用檢索契約：[src/retrieval/base.py](../../src/retrieval/base.py)
  - 設定載入器與 YAML：[src/config.py](../../src/config.py)、[config/default.yaml](../../config/default.yaml)、[config/smoke.yaml](../../config/smoke.yaml)、[config/subset_main.yaml](../../config/subset_main.yaml)
  - HW3 技術差異紀錄：[docs/hw3_diff.md](../hw3_diff.md)
  - 專案與測試設定：[pyproject.toml](../../pyproject.toml)、[tests/test_base.py](../../tests/test_base.py)
