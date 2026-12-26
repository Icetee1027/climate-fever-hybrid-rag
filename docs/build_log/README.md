# Climate-RAG 完整製作與協作紀錄（主控總表）

本目錄保存 Climate-RAG 從環境盤點、架構規劃、多代理 Git 並行開發、里程碑閘門稽核、真機互動修正、5 套細部壓測加固到 GitHub v1.0.0 發佈的完整製作歷程。

> **紀錄原則**：本紀錄聚焦於各階段**做了什麼決策、產出什麼功能、發現並修掉什麼問題、以及實際驗證數據與檔案佐證**，而非雜亂的終端機日誌。

---

## 一、專案起點與核心協作設計

1. **硬體與環境盤點（事前實測）**
   - 裝置：Apple M4（`arm64`）、32 GB RAM、macOS，磁碟可用約 458 GiB。
   - Python 地雷提前避開：本機預設 `python3` 為 `3.14.3`（常缺 `faiss-cpu` / `torch` wheel），改鎖定 `/opt/homebrew/bin/python3.13` 建立 `.venv`，一次啟用 PyTorch Apple Silicon `mps: True`。
   - 原作業 `115598053_HW3` 實讀結論（見 [HW3 差異文件](../hw3_diff.md)）：
     - 保留 HW2 精確公式：`[A-Za-z0-9]+` 小寫斷詞（不去停用詞／不做詞幹還原）、`(1 + ln(tf)) × ln(N / df)`、cosine similarity、`(-score, doc_id)` 同分排序。
     - 發現並鎖定必修正的 2 個原作業 Bug：① `hw2.py` 以 `re.I` 偵測 `AND/OR/NOT` 導致普通英文氣候主張誤觸布林查詢並漏截斷 `[:top_k]`；② `hw1.py` 依 WARC 掃描順序回傳文件，破壞檢索分數排名。
2. **多代理與 Git 並行協作模式**
   - **Codex 多併發事前實測**：同步執行兩支 `codex exec --ephemeral --effort low -s read-only`，確認無狀態檔鎖定衝突（各回傳 `CONCURRENT_OK_1` / `CONCURRENT_OK_2`），因此定出 **2–3 支並行 + 獨立 Git worktree** 的協作規範。
   - **三類角色分工（主控不寫業務碼）**：
     - **主控監控者（Antigravity 主對話）**：負責架構決策、派發子代理、不輪詢等待通知、核對結果、控制 `--no-ff` 合併順序與輸出每步評價（僅最後 `README.md` 改版與連結更新經使用者明確指示由主控直接收尾）。
     - **實作驅動子代理（`codex-driver`｜`Gemini Hydrogen 低`）**：負責管理獨立 Git worktree，呼叫 `codex exec --ephemeral --model gpt-6.1-terra --effort <low|medium>` 實際撰寫程式與單元測試、跑本地 `pytest` 並提交分支。
     - **獨立測試子代理（`qa-tester`｜`Gemini Hydrogen 低／中` 或 `Gemini Helium 低`）**：全程唯讀不改碼，於 **5 道里程碑閘門**與 **5 套細部壓測**進行對拍、防注入、邊界與報表追溯稽核；抓出問題即退回 `codex-driver` 修復閉環。
   - **省 Token 策略**：全專案 **16 條分支**全程僅用 Codex `low`／`medium` 檔位（零 `high`），測試子代理集中在高價值里程碑節點，而非每步重複啟動。

---

## 二、全流程步驟總覽與主控評價

| 階段／步驟 | 分支與合併 Commit | 協作模式與角色 | 主控評分 | 核心成果與關鍵紀錄 | 詳細子檔 |
| --- | --- | --- | :---: | --- | --- |
| **步驟 1** | `feat/bootstrap` → `6ecf2ba` | 單線｜`codex-driver`（Codex 低） | 9.5 / 10 | 建立 Git `main`、`python3.13` `.venv`（`mps: True`）、設定檔、`hw3_diff.md` 與 `SearchResult` 契約；提前曝光 Ollama 尚未下載 `llama3.1:8b`。 | [01_bootstrap_and_hw3_audit.md](01_bootstrap_and_hw3_audit.md) |
| **步驟 2 ＋ 閘門 1** | `feat/data-pipeline` → `acb5dbb` | 單線｜`codex-driver`（中）＋ 閘門 1 `qa-tester`（低） | 9.5 / 10 | 實查 HF schema、建 SQLite `docstore`、抽樣 `smoke`（2,000）與 `subset_main`（50,000；dev 460 / test 1,075 零重疊、qrels 100% 覆蓋）；揭露 189 筆純標題文件。 | [02_data_pipeline_and_gate1.md](02_data_pipeline_and_gate1.md) |
| **步驟 3（Wave 1）** | `feat/tfidf-baseline` → `91ed8bf`<br>`feat/dense-retrieval` → `98e72b1` | **2 路並行 worktree**｜2 隻 `codex-driver`（中） | 9.5 / 10 | 同步零衝突完成稀疏 TF-IDF（5 萬篇建索引 1.90s / 18.2 MiB）與 `bge-small-en-v1.5` + FAISS（M4 MPS 209.1s / 73.2 MiB，截斷率 2.08% 誠實記錄）。 | [03_wave1_tfidf_and_dense.md](03_wave1_tfidf_and_dense.md) |
| **步驟 4 ＋ 閘門 2** | `feat/rrf-fusion` → `1409ce5` | 單線｜`codex-driver`（中）＋ 閘門 2 `qa-tester`（Helium 低） | 10 / 10 | 實作 RRF 並**僅在 dev 460 題調參**（鎖定 `N=200, c=20`）；閘門 2 直接對拍原 `HW2/hw2.py` 達成 **`MAX_ABS_DIFF = 0.000e+00`** 零誤差。 | [04_rrf_fusion_and_gate2.md](04_rrf_fusion_and_gate2.md) |
| **步驟 5（Wave 2）＋ 閘門 3** | `feat/rag-pipeline` → `9290ad0`<br>`feat/retrieval-eval` → `b7b4db7` | **2 路並行 worktree**｜2 隻 `codex-driver`（中）＋ 閘門 3 `qa-tester`（Hydrogen 中） | 9.8 / 10 | 同步完成 RAG 防注入／引用檢查／斷點續跑，與 1,075 題保留 test 正式評測（Dense nDCG@10 `0.4478` > RRF `0.4142` > TF-IDF `0.2416`）；閘門 3 重算誤差 `< 1e-12`。 | [05_wave2_rag_eval_and_gate3.md](05_wave2_rag_eval_and_gate3.md) |
| **步驟 6 ＋ 閘門 4** | `feat/streamlit-ui` → `2240c48` | 單線｜`codex-driver`（中）＋ 閘門 4 `qa-tester`（低） | 9.0 / 10 | 完成解耦 `service.py` + `streamlit_app.py` 並連上本機 `llama3.1:8b` 通過 Phase A MVP 真機驗收；真機測試抓出模型寫 `doc_id="..."` 未對齊方括號的細節。 | [06_streamlit_ui_and_gate4.md](06_streamlit_ui_and_gate4.md) |
| **互動修正 1** | `fix/citation-and-ui-state` → `7529ec1` | 單線｜`codex-driver`（低） | 9.8 / 10 | 回應使用者實測回饋：對齊引用提示與解析器、設定變更即清除舊結果並顯示設定快照；真機驗證有效引用成功亮起、0 原始 XML 外洩。 | [09_live_ux_and_prompt_fixes.md](09_live_ux_and_prompt_fixes.md) |
| **步驟 7（Wave 3）** | `feat/topk-reranker` → `1ebf09b`<br>`feat/stance-analysis` → `ffc4d37`<br>`feat/query-human-eval` → `b4c45e9` | **3 路並行 worktree**｜3 隻 `codex-driver`（中／中／低） | 9.0 / 10 | 同步零衝突交付 CrossEncoder Reranker、DeBERTa-v3 NLI 立場與原始 Climate-FEVER 對齊（揭露頁面 100% vs 摘要逐字 0.27% 粒度落差）、1,075 題查詢類型與雙人評估工具。 | [07_wave3_advanced_features.md](07_wave3_advanced_features.md) |
| **步驟 8 ＋ 閘門 5** | `feat/final-experiments-readme` → `584a0a7` | 單線｜`codex-driver`（低）＋ 閘門 5 `qa-tester`（Helium 低） | 9.8 / 10 | 整合 Reranker／立場進 UI、清場補完 Top-K（切片優化）、200 題 Reranker、300 筆原句 NLI、24 次真機 RAG 試跑與 README；閘門 5 核對 **142 個數值 0 誤差**。 | [08_final_experiments_readme_and_gate5.md](08_final_experiments_readme_and_gate5.md) |
| **互動修正 2–3** | `fix/ui-ux-overhaul` → `df4d3ad`<br>`fix/prompt-citation-leak` → `89df0b2` | 單線｜`codex-driver`（中 → 低） | 9.5 / 10<br>10 / 10 | 7 項 UI/UX 大改（三方法並排＋折疊＋`@st.cache_resource`＋SQLite 跨執行緒安全＋5 分頁基準表）；根除寫死 `[Greenhouse_gas]` 範例汙染，改動態 `Allowed doc_ids` 白名單。 | [09_live_ux_and_prompt_fixes.md](09_live_ux_and_prompt_fixes.md) |
| **5 套壓測 ＋ 全面加固 ＋ 發佈** | `fix/qa-p0-p1-p2-hardening` → `b65c3ae`<br>`chore/github-release-prep` → `e74925b`<br>`f3dd356`、`e4c3ebe` | **5 路並行 `qa-tester`** → `codex-driver`（中＋退修低）→ 復測 QA → 發佈收尾 | 10 / 10 | 5 套細部壓測揪出 P0（3,310 筆含逗號 ID 誤切）、P1（試跑報表鍵名）與 P2（`full_text` 與 NLI 截斷）；全數修完並復測 **50,000 ID 0 失敗**、77/77 pytest 過關，打包 99 MB Release 並推上 GitHub。 | [10_five_suite_qa_hardening_and_release.md](10_five_suite_qa_hardening_and_release.md) |

| **v1.1** | `feat/weighted-rrf` + `feat/ui-design-and-charts` | 功能整合與圖表視覺修整 | — | 加入 weighted RRF、介面設計、圖表與視覺細節修整。 | [實驗結果](../../README.md) |

---

## 三、關鍵量化成果與工程總結

- **Git 協作紀錄**：全程 **3 波並行開發（Wave 1 雙路、Wave 2 雙路、Wave 3 三路）** 皆以獨立 worktree 實作並 `--no-ff` 併入 `main`，**零合併衝突**，最終倉庫 `.git` 僅約 **2.0 MB**。
- **品質與測試防線**：最終累積 **77 項單元與整合測試（0.96s 全過）**、5 道里程碑 QA 閘門、5 套獨立細部壓測，且確實發揮「測試攔截 → 退修閉環」價值（包含合併前攔截 NLI `was_truncated` 漏網 Bug、以及真機實測抓出 Prompt 範例汙染與逗號 ID 誤切）。
- **核心實驗與文件佐證**：
  - 專案主說明與完整數據總表：[README.md](../../README.md)
  - HW3 技術差異對照：[docs/hw3_diff.md](../hw3_diff.md)
  - 雙人人工評估指南：[docs/human_eval_guidelines.md](../human_eval_guidelines.md)
  - 實驗原始輸出目錄：[experiments/](../../experiments/)
