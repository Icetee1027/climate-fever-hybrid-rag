# 步驟 10 紀錄：5 套細部壓測、P0/P1/P2 全面加固與 GitHub v1.0.0 發佈

本階段源自使用者提出「回答與引用是否真有實質檢驗」的追問，主控先實讀原 24 筆試跑回答，再設計並派發 **5 隻唯讀 `qa-tester` 子代理並行深測**，最終完成 P0/P1/P2 全面加固與 GitHub 正式發佈。

---

## 一、5 套並行細部壓測做了什麼、抓出什麼

| 測試子代理 | 測試範疇 | 關鍵結果與抓出問題 |
| --- | --- | --- |
| **QA-1（Hydrogen 低）** | 24 組邊界／對抗查詢、15 組前綴單調性、`top_k<=0` | 邊界與單調性全過；抓出 **P2**：`SearchResult.text` 回傳 `doc.text` 而非索引所用的 `doc.full_text`（189 筆純標題文件會變空字串）。 |
| **QA-2（Hydrogen 低）** | 全語料 50,000 筆真實 `doc_id` 特殊字元壓測 ＋ Prompt 注入攻擊 | 防注入與截斷 100% PASS；抓出 **P0**：`citation.py` 遇逗號盲切，導致語料中 **3,310 筆含逗號 ID（6.62%）100% 誤判**，另 24 筆含雙引號 `"` 解析失敗。 |
| **QA-3（Helium 低）** | 4 類主張 × 4 模式 = **16 次最新實機 `llama3.1:8b` 回答與引用實質忠實度審查** | 新 `Allowed doc_ids` 達成 **0/12 假引用（0%）**、語料外主張 **RAG 3/3 誠實拒答** vs `no_rag` 0/1 照單全收；抓出 **P1**：TF-IDF 組偶爾只寫雙引號標題沒加 `[...]` 漏抓引用。 |
| **QA-4（Hydrogen 低）** | 5 組正面／否定 NLI 極性反轉 ＋ Reranker Top-10 ⊆ Top-50 不變量 | 極性反轉 **5/5（100%）**、Reranker 不變量 **10/10 PASS**；記錄 2 項 **P2**：無關文本下 NLI 有 2/5 先驗偏誤、超過 512 tokens 靜默截斷未標記。 |
| **QA-5（Hydrogen 低）** | `AppTest` UI 狀態機、模擬 Ollama 斷線、報表一致性 | UI 狀態機、斷線回 `model_error`、無 `dev` 洩漏皆過；主控覆核並確認 **P1**：舊 `rag_eval_summary.json` 誤讀頂層鍵名，把實際 66.7% 引用率誤印為 `0.0`。 |

---

## 二、全面加固與 QA 退修閉環：`fix/qa-p0-p1-p2-hardening`（`6cce7d2` ＋ 退修 `70b23b7` → 合併 `b65c3ae`）

- **負責代理**：`P0/P1/P2 Hardening Driver`（Codex 中 `35,058` + 低 `13,487` + 退修低 `9,873` tokens）＋ `P0/P1/P2 Regression QA Auditor`（`Gemini Hydrogen 低`）。
- **修復成果**：
  1. **[P0] 重寫 `citation.py`**：優先對 `provided_doc_ids` 做完整與由長至短匹配，再拆逗號多引用，並支援含 `"` 的 `doc_id="..."` 比對；復測 **50,000 筆真實 ID（含 3,310 逗號與 24 雙引號）`0 / 50,000` 失敗**，且混合假造 ID 仍精準攔截。
  2. **[P1] 強化 `prompt.py` ＋ 修正 `summarize_rag_eval_jsonl` 並重跑 24 次真機試跑**：新實測 `tfidf` 有效引用率升至 **66.7%**、`dense` 與 `rrf` 皆達 **100%**、四組 **無效引用為 `0`**，且報表重算與 `README.md` 誤差 `< 1e-12`。
  3. **[P2] 統一 `full_text` ＋ NLI `was_truncated` 退修閉環**：確認純標題文件（`doc_id=1622`）正確回傳 `full_text`；回歸 QA 首次驗證抓出 `TransformersNliBackend` 在 1,500 token 下仍誤回 `was_truncated=False`，隨即退修（`70b23b7`）改以 `truncation=False` 預量原始長度，真機複測 `short=False / long=True` 通過才合併，最終 `pytest` **77/77 通過（0.96s）**。

---

## 三、GitHub v1.0.0 發佈與文件改版（`e74925b`、`f3dd356`、`e4c3ebe`）

1. **`chore/github-release-prep`（`d9b8db4` → `e74925b`）**：清除所有本機絕對家目錄路徑（全倉庫搜尋歸零）、補齊 6 個 HuggingFace / Ollama 官方外部連結表、打包 99 MB 預建資產包 `climate-rag-subset_main-assets.tar.gz`（置於 `.gitignore` 排除之 `release_assets/`），`.git` 僅 **2.0 MB**。
2. **`README.md` 改版與連結推送（`f3dd356` → `e4c3ebe`）**：經使用者指示由主控直接重排為「精簡介紹 → 可複製給 AI 一鍵安裝 ＋ 人類 3 步安裝（內嵌 GitHub Release v1.0.0 `curl -L` 直接下載指令）→ 全部 6 組驗證數據集中置底」，並推上 `origin/main` 完成發佈。

---

## 四、檔案佐證

- 加固後核心模組：[src/rag/citation.py](../../src/rag/citation.py)、[src/rag/prompt.py](../../src/rag/prompt.py)、[src/rag/pipeline.py](../../src/rag/pipeline.py)、[src/rag/stance.py](../../src/rag/stance.py)
- 刷新後 24 次真機 RAG 試跑：[rag_eval_summary.json](../../experiments/rag_eval_pilot/rag_eval_summary.json)、[rag_eval_results.jsonl](../../experiments/rag_eval_pilot/rag_eval_results.jsonl)、[rag_eval_human_sheet.csv](../../experiments/rag_eval_pilot/rag_eval_human_sheet.csv)
- 最終版專案說明與發佈設定：[README.md](../../README.md)、[.gitignore](../../.gitignore)
