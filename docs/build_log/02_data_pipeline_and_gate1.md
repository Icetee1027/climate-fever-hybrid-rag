# 步驟 2 紀錄：Climate-FEVER 資料管線、SQLite 與閘門 1 稽核

- **對應分支與合併**：`feat/data-pipeline`（`545b566`）→ 通過閘門 1 後 `--no-ff` 併入 `main`（`acb5dbb`）
- **負責代理**：
  - 實作：`Step 2 Data Pipeline Driver`（`codex-driver`｜`Gemini Hydrogen 低` 驅動 `Codex 中`，共耗 `24,592` tokens）
  - 驗收：`Gate 1 QA Auditor`（`qa-tester`｜`Gemini Hydrogen 低`，唯讀獨立稽核）

---

## 一、實作子代理做了什麼

1. **先實查 HuggingFace 真實 Schema（絕不硬猜欄位）**
   - 實查 `mteb/climate-fever` 三組設定之實際欄位：`default/test`（`query-id`, `corpus-id`, `score`）、`corpus/corpus`（`_id`, `title`, `text`）、`queries/queries`（`_id`, `text`）。
2. **建立 SQLite 文件庫與統一文本規則**
   - 實作 `DocStore`，以原始 `doc_id` 為主鍵存入 `title`、`text` 與固定拼接規則產生的 `full_text`（`join_title_text(title, text, "\n\n")`）。
   - 提供 `get_ordered(doc_ids)` 嚴格依輸入清單順序回傳文件，從根源解決 HW3 WARC 順序錯亂問題。
3. **資料驗證器與固定 Seed 抽樣切分**
   - 實作 `validate.py` 檢查 ID 唯一性、空文本、qrels 覆蓋率與 dev/test 零重疊。
   - 實作 `prepare.py` 單趟掃描 541.7 萬筆原始語料，100% 保留所有 qrels 相關文件並以固定 `seed=42` 蓄水池抽樣補齊負例，同時產出兩套持久化資料集（存於共享 `/data/`，不隨 worktree 刪除）：
     - `smoke`：2,000 筆文件（SQLite 2.8 MB）、30 題（dev 9 / test 21）、85 筆 qrels。
     - `subset_main`：50,000 筆文件（SQLite 70 MB）、1,535 題（dev 460 / test 1,075）、4,681 筆 qrels。
4. **開發中抓出的兩個實務細節**
   - 發現真實語料存在僅有標題、正文為空的條目（`subset_main` 共 189 筆），將驗證器調整為「允許 `text` 為空但要求 `full_text` 非空，並以 warning 誠實記錄」。
   - 發現原 `.gitignore` 寫 `data/` 會誤忽略 `src/data/`，及時改為 `/data/`。

---

## 二、閘門 1 獨立測試子代理驗證了什麼（Verdict: `PASS`）

1. **資料與覆蓋率稽核**：確認 `smoke`（2,000 筆）與 `subset_main`（50,000 筆）之 `docstore.sqlite`、`doc_ids.txt`、`metadata.json` 筆數完全一致；qrels `query_id` 與 `doc_id` 皆為 **100% 覆蓋**；`dev` 與 `test` 重疊數為 **`0`**。
2. **排序與拼接驗證**：隨機打亂 10 筆 `doc_id` 測試 `DocStore.get_ordered`，確認嚴格維持任意輸入順序；抽驗正常文件與純標題文件確認 `full_text` 符合拼接規則。
3. **對抗測試**：主動餵入重複 `doc_id`、懸空 qrel `doc_id` 與 dev/test 重疊查詢，確認 `validate_data` 全數正確攔截回傳 `passed == False`。
4. **Git 衛生與單元測試**：確認大檔 `data/` 未被追蹤，`pytest` **14/14 通過（0.04s）**。

---

## 三、檔案佐證

- SQLite 文件庫：[src/data/docstore.py](../../src/data/docstore.py)
- 資料驗證模組：[src/data/validate.py](../../src/data/validate.py)
- 資料載入、抽樣與切分 CLI：[src/data/prepare.py](../../src/data/prepare.py)
- 資料層單元測試：[tests/test_data.py](../../tests/test_data.py)
- 忽略規則修正：[.gitignore](../../.gitignore)
