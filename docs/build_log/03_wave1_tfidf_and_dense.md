# 步驟 3 紀錄（Wave 1 雙路並行）：HW2 對齊 TF-IDF 與 BGE+FAISS 語意檢索

- **並行分支與合併**：
  - Wave 1A：`feat/tfidf-baseline`（`6b4556a`）→ `--no-ff` 併入 `main`（`91ed8bf`）
  - Wave 1B：`feat/dense-retrieval`（`a46527b`）→ `--no-ff` 併入 `main`（`98e72b1`）
- **負責代理**：2 隻 `codex-driver`（`Gemini Hydrogen 低`）於兩座獨立 Git worktree 同步驅動 2 支 `Codex 中`（合計 `33,512` tokens）
- **檔案邊界隔離**：Wave 1A 僅觸碰 `tfidf.py` + `test_tfidf.py`；Wave 1B 僅觸碰 `dense.py` + `test_dense.py`，零檔案重疊、零合併衝突

---

## 一、Wave 1A 子代理做了什麼（TF-IDF 基準）

- 以 `scipy.sparse` `float64` 稀疏矩陣實作可擴展的 `TfidfRetriever`，數學公式 100% 對齊原 `HW2/hw2.py`：
  - `[A-Za-z0-9]+` 轉小寫斷詞（不去停用詞、不做詞幹還原）。
  - `(1 + ln(tf)) × ln(N / df)` 文件與查詢權重 + L2 正規化 cosine similarity + `(-score, doc_id)` 同分排序。
  - 明確關閉 `re.I` 自動布林語法偵測，避免英文氣候主張含 `and`/`or`/`not` 誤觸發。
- 透過 `DocStore.get_ordered` 依分數排名取文，並將建索引統計（耗時、詞彙量、磁碟體積）持久化至 `build_stats.json`。
- **實測建置成本（`subset_main` 50,000 篇）**：建索引僅 **`1.90 秒`**、詞彙數 `174,297`、非零項 `2,850,830`、索引大小 **`18.2 MiB`**。

---

## 二、Wave 1B 子代理做了什麼（語意檢索）

- 以 `BAAI/bge-small-en-v1.5`（384 維、`max_length=512`）搭配 `faiss.IndexFlatIP`（L2 正規化即精確 cosine similarity）實作 `DenseRetriever`。
- 嚴格遵守模型前綴規範：查詢套用 `"Represent this sentence for searching relevant passages: "`、文件不加前綴，並支援注入 FakeEncoder 供離線單元測試秒跑。
- 明確統計超過 512 tokens 的截斷文件數並寫入 `build_stats.json`，避免靜默丟失內容。
- **實測建置成本（`subset_main` 50,000 篇，Apple M4 MPS）**：建索引 **`209.11 秒（約 3.5 分鐘）`**、索引大小 **`73.2 MiB`**、超長截斷 **`1,042 篇（2.084%）`**。

---

## 三、初步互補性觀察與合併驗證

- 合併回 `main` 後完整 `pytest`：**31/31 通過（0.51s）**。
- 同一查詢 `"Global warming is caused by human greenhouse gas emissions."` 的前 3 名呈現明顯互補：
  - TF-IDF：`Effects_of_global_warming`、`Greenhouse_gas`、`Low-carbon_economy`
  - Dense：`Greenhouse_gas`、`Global_warming`、`Greenhouse_effect`

---

## 四、檔案佐證

- TF-IDF 實作與測試：[src/retrieval/tfidf.py](../../src/retrieval/tfidf.py)、[tests/test_tfidf.py](../../tests/test_tfidf.py)
- Dense 實作與測試：[src/retrieval/dense.py](../../src/retrieval/dense.py)、[tests/test_dense.py](../../tests/test_dense.py)
