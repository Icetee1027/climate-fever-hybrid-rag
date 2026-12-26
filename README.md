# Climate-RAG：氣候主張證據檢索與本機 RAG 系統

本專案延伸自資訊檢索課程 HW3，以英文氣候資料集 [mteb/climate-fever](https://huggingface.co/datasets/mteb/climate-fever) 建立可重現的 **TF-IDF、Dense（語意向量）、RRF（混合融合）** 三種檢索方法，並結合本機 Ollama `llama3.1:8b` 進行有引用來源的 RAG 生成（另提供無 RAG 對照、CrossEncoder Reranker 與 NLI 證據立場標示）。

> 本系統為資訊檢索研究與展示原型，**查詢語料為英文**（介面為繁體中文）；系統提供的引用檢查與立場標示為輔助工具，並非自動事實查核保證。與原作業 HW3 的公式對齊與修正細節見 [docs/hw3_diff.md](docs/hw3_diff.md)。

### 核心功能一覽
- **三方法檢索與並排比較**：對齊 HW2 的 TF-IDF 基準、`BAAI/bge-small-en-v1.5` + FAISS 語意檢索、以及 RRF 融合排序。
- **本機離線 RAG 與引用核對**：使用本機 Ollama `llama3.1:8b` 依證據回答並標註 `[doc_id]`，內建防 Prompt Injection、上下文預算截斷提示與引用 ID 自動核對（安裝完成後可完全離線使用）。
- **選配進階模組**：CrossEncoder Reranker 重排、DeBERTa-v3 NLI 三類立場展示（可能支持／可能反駁／相關但不足以判斷），以及完整評估腳本與雙人人工評分表（見 [docs/human_eval_guidelines.md](docs/human_eval_guidelines.md)）。

---

## 安裝教學（AI 一鍵代裝 ＆ 人工 3 步驟）

### 方式一：直接複製給 AI 助手幫你裝完

把下面整段文字複製貼給你的 AI 助手（Antigravity / Codex / Claude Code / Cursor），它就能照步驟自動幫你裝好並啟動網頁：

```text
請幫我在目前這個 Climate-RAG 專案根目錄完成環境安裝、資料準備與啟動驗證，請依序執行：

1. 環境檢查：
   - 確認本機有 Python 3.11–3.13（優先使用 python3.13，避開 Python 3.14 缺預編譯 wheel 問題）與 ollama 指令。
   - 確認磁碟可用空間至少 10 GB。

2. 建立虛擬環境並安裝套件與本機 LLM：
   - python3.13 -m venv .venv
   - .venv/bin/python -m pip install --upgrade pip
   - .venv/bin/python -m pip install -e .
   - 確認 Ollama 服務已啟動（必要時執行 ollama serve），並確認 llama3.1:8b 已下載（若無則執行 ollama pull llama3.1:8b）。

3. 準備資料與索引（優先用方案 A，沒有壓縮包再走方案 B）：
   - 方案 A（快，約 1 分鐘）：若根目錄尚未有 climate-rag-subset_main-assets.tar.gz，直接從 GitHub Release v1.0.0 下載並解壓：
     curl -L -o climate-rag-subset_main-assets.tar.gz https://github.com/Icetee1027/climate-fever-hybrid-rag/releases/download/v1.0.0/climate-rag-subset_main-assets.tar.gz
     tar -xzf climate-rag-subset_main-assets.tar.gz
     確認 data/subset_main/docstore.sqlite、indexes/subset_main/tfidf/、indexes/subset_main/dense/ 都存在。
   - 方案 B（從頭重建，約 20–30 分鐘）：若沒有壓縮包，依序執行：
     .venv/bin/python -m src.data.prepare --config config/subset_main.yaml
     .venv/bin/python -m src.retrieval.tfidf --config config/subset_main.yaml
     .venv/bin/python -m src.retrieval.dense --config config/subset_main.yaml
     （若我只想先做小規模快速測試，改用 config/smoke.yaml。）

4. 驗收並啟動介面：
   - 執行 .venv/bin/pytest -q，確認全部測試通過。
   - 執行 .venv/bin/streamlit run src/app/streamlit_app.py，並回報本地網頁網址 http://localhost:8501。
```

---

### 方式二：人工逐步安裝（3 步驟）

#### 事前環境需求
- **Python 3.13**（建議 3.11–3.13；避免 Python 3.14 缺 `faiss-cpu` / `torch` wheel）
- **Ollama**（[ollama.com](https://ollama.com/)）且服務正在運作（若未啟動可開另一個終端執行 `ollama serve`）
- **建議記憶體 ≥ 16 GB**、**可用磁碟 ≥ 10 GB**（僅首次安裝下載需要網路；建完後查詢與生成全程本機離線運行）

#### 步驟 1：安裝 Python 環境與本機 LLM
```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
ollama pull llama3.1:8b
```

#### 步驟 2：取得資料與索引（二選一）

- **方案 A（推薦，1 分鐘啟動）— 直接下載預建好的 `subset_main` 壓縮包（約 99 MB）**
  - Release 頁面：[GitHub Release v1.0.0](https://github.com/Icetee1027/climate-fever-hybrid-rag/releases/tag/v1.0.0)（附件 `climate-rag-subset_main-assets.tar.gz`）
  - 在專案根目錄下載並解壓即可直接使用，免等 30 分鐘下載與建索引：
    ```bash
    curl -L -o climate-rag-subset_main-assets.tar.gz https://github.com/Icetee1027/climate-fever-hybrid-rag/releases/download/v1.0.0/climate-rag-subset_main-assets.tar.gz
    tar -xzf climate-rag-subset_main-assets.tar.gz
    ```
- **方案 B（從頭完整重建，約 20–30 分鐘）**
  ```bash
  python -m src.data.prepare --config config/subset_main.yaml
  python -m src.retrieval.tfidf --config config/subset_main.yaml
  python -m src.retrieval.dense --config config/subset_main.yaml
  ```
  > 若只想先快速試跑 2,000 筆迷你語料，把上面三行的 `config/subset_main.yaml` 換成 `config/smoke.yaml`。

#### 步驟 3：驗證測試並啟動網頁介面
```bash
pytest -q
streamlit run src/app/streamlit_app.py
```
啟動後開啟瀏覽器進入 `http://localhost:8501` 即可輸入英文氣候主張測試。若要用指令列單題查詢：
```bash
python -m src.rag.pipeline --config config/subset_main.yaml --mode rrf --query "How does climate change affect sea levels?"
```

---

### 資料集與模型外部連結（不納入 Git）

大檔均已由 `.gitignore` 排除，會在首次執行對應功能時自動下載至本機快取：

| 類型 | 名稱與官方連結 | 大小 | 取得方式 |
| --- | --- | --- | --- |
| 資料集 | [mteb/climate-fever](https://huggingface.co/datasets/mteb/climate-fever) | 原始約 3.26 GB | `python -m src.data.prepare` 自動下載並抽樣 |
| 資料集 | [tdiggelm/climate_fever](https://huggingface.co/datasets/tdiggelm/climate_fever) | 數 MB | `python -m src.evaluation.stance_eval` 自動下載 |
| Embedding | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | 約 130 MB | Dense 檢索首次執行自動下載 |
| Reranker（選配） | [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | 約 90 MB | 啟用 Reranker 時自動下載 |
| NLI 立場（選配） | [MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) | 約 370 MB | 啟用立場標示時自動下載 |
| 本機 LLM | [llama3.1:8b (Ollama)](https://ollama.com/library/llama3.1:8b) | 約 4.9 GB | 手動執行 `ollama pull llama3.1:8b` |

---

<details>
<summary><strong>進階：展開完整實驗重跑指令（檢索評測 / Top-K / Reranker / Stance / 查詢分析 / 人工評分表 / RAG Pilot）</strong></summary>

設定會自動合併 [config/default.yaml](config/default.yaml) 與 [config/subset_main.yaml](config/subset_main.yaml)；以下指令會寫入或覆寫指定輸出目錄：

```bash
# 1. Dev 集 RRF 調參與 Test 集三方法檢索評測
python -m src.retrieval.rrf --config config/subset_main.yaml --tune-dev --output experiments/rrf_dev_tuning.json
python -m src.evaluation.retrieval_eval --config config/subset_main.yaml --split test --rrf-tuning-file experiments/rrf_dev_tuning.json --output-dir experiments/retrieval_eval_subset_main

# 2. Top-K 與 CrossEncoder Reranker 評測
python -m src.evaluation.topk_reranker_eval --config config/subset_main.yaml --output-dir experiments/topk_reranker_subset_main

# 3. 原始 Climate-FEVER 粒度對齊與 NLI 立場評測
python -m src.evaluation.stance_eval --config config/subset_main.yaml --output-dir experiments/stance_eval --max-samples 300 --seed 42

# 4. 查詢類型分組分析
python -m src.evaluation.query_analysis --data-dir data/subset_main --per-query-metrics experiments/retrieval_eval_subset_main/per_query_metrics.jsonl --output-dir experiments/query_type_analysis
```

產生雙評分者人工評估空白表（評分規則見 [docs/human_eval_guidelines.md](docs/human_eval_guidelines.md)）：

```bash
python - <<'PY'
from src.evaluation.human_eval import generate_dual_rater_sheets
generate_dual_rater_sheets('data/subset_main/queries_test.jsonl', 'experiments/query_type_analysis/query_groups.jsonl', 'experiments/human_eval_new')
PY
```

重跑 4 模式 RAG Pilot 並產生摘要（支援斷點續跑；重跑請換新路徑避免跳過已存項目）：

```bash
python - <<'PY'
import json
from pathlib import Path
from src.config import load_config
from src.data.docstore import DocStore
from src.data.prepare import load_queries
from src.retrieval.tfidf import TfidfRetriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.rrf import RrfRetriever
from src.rag.ollama_client import OllamaClient
from src.rag.pipeline import RagPipeline, run_rag_batch_eval, summarize_rag_eval_jsonl

cfg = load_config('config/subset_main.yaml')
ids = list(dict.fromkeys(str(json.loads(line)['query_id']) for line in Path('experiments/rag_eval_pilot/rag_eval_results.jsonl').read_text().splitlines() if line.strip()))
queries = {str(q['query_id']): q for q in load_queries('data/subset_main/queries_test.jsonl')}
best = json.loads(Path('experiments/rrf_dev_tuning.json').read_text())['best']

with DocStore('data/subset_main/docstore.sqlite') as store:
    tfidf = TfidfRetriever.load('indexes/subset_main/tfidf', store)
    dense = DenseRetriever.load('indexes/subset_main/dense', store)
    rrf = RrfRetriever(tfidf, dense, candidate_n=best['candidate_n'], rrf_c=best['rrf_c'])
    rag = cfg['rag']
    client = OllamaClient(rag['ollama_url'], rag['model'], rag['temperature'], rag['timeout_sec'], rag.get('seed'))
    pipeline = RagPipeline({'tfidf': tfidf, 'dense': dense, 'rrf': rrf}, client, cfg)
    run_rag_batch_eval([queries[qid] for qid in ids], ['no_rag', 'tfidf', 'dense', 'rrf'], pipeline, 'experiments/rag_eval_new/results.jsonl', 'experiments/rag_eval_new/human_sheet.csv')
    summarize_rag_eval_jsonl('experiments/rag_eval_new/results.jsonl', 'experiments/rag_eval_new/summary.json', seed=42)
PY
```

</details>

---

[完整多代理製作與驗證紀錄](docs/build_log/README.md)；7 張高 DPI 簡報圖已預先匯出至 [experiments/charts/](experiments/charts/)。

## 實驗結果總覽（已保存數據，集中置底）

以下所有數值皆**逐字取自 `experiments/` 對應 JSON 檔案**，保留原始精度以便查核追溯；時間與生成結果會依硬體與執行條件而異。

### 1. 測試集檢索品質（`subset_main`，1,075 題保留測試集）

來源：[summary.json](experiments/retrieval_eval_subset_main/summary.json)。RRF 採用 Dev 集最佳參數（`candidate_n=200, rrf_c=20`）；本次實測 Dense 的 nDCG@10 高於 RRF。

| method | num_evaluated_queries | recall@5 | ndcg@5 | recall@10 | ndcg@10 |
| --- | --- | --- | --- | --- | --- |
| tfidf | 1075 | 0.22466666666666665 | 0.20812098973711463 | 0.30010852713178293 | 0.24162691496564934 |
| dense | 1075 | 0.41568992248062014 | 0.4017243157537343 | 0.5154728682170543 | 0.44783037117404295 |
| rrf | 1075 | 0.3841705426356589 | 0.36173195653243007 | 0.4997209302325582 | 0.414239291056963 |
| weighted_rrf | 1075 | 0.4173953488372093 | 0.4011085058081976 | 0.5216124031007752 | 0.4493705245925575 |

### 2. Dev 集 RRF 調參（460 題）

來源：[rrf_dev_tuning.json](experiments/rrf_dev_tuning.json)。以 `relevance > 0` 視為二元相關，依 nDCG@10 選取最佳參數（不代表必定高於單一方法）。

| method | candidate_n | rrf_c | recall@5 | recall@10 | ndcg@10 |
| --- | --- | --- | --- | --- | --- |
| tfidf | — | — | 0.2246739130434782 | 0.3079710144927537 | 0.24616461266746462 |
| dense | — | — | 0.4017028985507247 | 0.5032246376811595 | 0.43143217093189595 |
| rrf | 50 | 20 | 0.3824637681159419 | 0.47891304347826097 | 0.4085381702553057 |
| rrf | 50 | 60 | 0.36623188405797097 | 0.46648550724637694 | 0.399356741886956 |
| rrf | 50 | 100 | 0.3640579710144927 | 0.466485507246377 | 0.39775470897403414 |
| rrf | 100 | 20 | 0.3857246376811594 | 0.48768115942028994 | 0.4133770260968715 |
| rrf | 100 | 60 | 0.36804347826086947 | 0.47855072463768134 | 0.40499537284990683 |
| rrf | 100 | 100 | 0.3667028985507245 | 0.47565217391304354 | 0.4019671254800516 |
| rrf | 200 | 20 | 0.38195652173913036 | 0.4910144927536232 | 0.4145823145384035 |
| rrf | 200 | 60 | 0.3670652173913042 | 0.4817028985507248 | 0.40607160866975195 |
| rrf | 200 | 100 | 0.3661594202898549 | 0.47771739130434804 | 0.4026748228892927 |
| weighted_rrf（tfidf=0.1, dense=0.9） | 200 | 60 | 0.4095652173913045 | 0.5120289855072464 | 0.44257415380363985 |

### 3. Top-K 與 CrossEncoder Reranker

來源：[topk_summary.json](experiments/topk_reranker_subset_main/topk_summary.json)（列出 test 之 K=5 與 K=10；完整 K=1/3/5/10 與 dev 見原檔）。

| method | k | recall@k | ndcg@k | avg_approx_context_tokens | any_truncated_rate | dropped_doc_query_rate |
| --- | --- | --- | --- | --- | --- | --- |
| tfidf | 5 | 0.22466666666666665 | 0.20812098973711463 | 865.3702325581395 | 0.5441860465116279 | 0 |
| tfidf | 10 | 0.30010852713178293 | 0.24162691496564934 | 1618.834418604651 | 0.7823255813953488 | 0.28837209302325584 |
| dense | 5 | 0.41568992248062014 | 0.4017243157537343 | 1554.5804651162791 | 0.9572093023255814 | 0 |
| dense | 10 | 0.5154728682170543 | 0.44783037117404295 | 1996.4567441860465 | 0.9972093023255814 | 0.9748837209302326 |
| rrf | 5 | 0.3841705426356589 | 0.36173195653243007 | 1401.7311627906977 | 0.893953488372093 | 0 |
| rrf | 10 | 0.4997209302325582 | 0.414239291056963 | 1978.9348837209302 | 0.9925581395348837 | 0.8604651162790697 |

來源：[reranker_summary.json](experiments/topk_reranker_subset_main/reranker_summary.json)（test 固定抽樣 200 題；rerank 延遲不含第一階段檢索，且無法找回候選集外文件；本次 MS-MARCO zero-shot reranker 略低於原基線）。

| method | num_queries | candidate_n | recall@5 | recall@10 | ndcg@10 | mean_rerank_latency_ms |
| --- | --- | --- | --- | --- | --- | --- |
| dense | 200 | 50 | 0.44049999999999995 | 0.55375 | 0.4722039979945895 | 0.0 |
| dense+rerank | 200 | 50 | 0.3928333333333333 | 0.54225 | 0.45162950802094615 | 350.7866085576825 |
| rrf | 200 | 50 | 0.4096666666666667 | 0.53625 | 0.45301970036644656 | 0.0 |
| rrf+rerank | 200 | 50 | 0.3925 | 0.532 | 0.4482434325426602 | 356.8643652019091 |

### 4. 證據立場與原始 Climate-FEVER 粒度對齊

來源：[alignment_report.json](experiments/stance_eval/alignment_report.json) 與 [stance_metrics.json](experiments/stance_eval/stance_metrics.json)。

| 欄位 | 值 |
| --- | --- |
| total_claims | 1535 |
| test_split_matched_claims | 1074 |
| total_evidence_items | 7675 |
| page_matched_count | 7675 |
| sentence_in_doc_matched_count | 21 |
| unaligned_count | 7654 |
| test_split_evidence_items | 5370 |
| test_split_sentence_matched_count | 13 |
| page_match_rate | 1.0 |
| sentence_match_rate | 0.002736156351791531 |

| evaluation | sample_count | macro_f1 | weighted_f1 |
| --- | --- | --- | --- |
| verbatim_in_abstract_eval | 13 | 0.43333333333333335 | 0.6538461538461539 |
| sentence_level_gold_eval | 300 | 0.47274437758489096 | 0.5717723698457498 |

| evaluation | label | precision | recall | f1 | support |
| --- | --- | --- | --- | --- | --- |
| verbatim_in_abstract_eval | likely_supports | 0.0 | 0.0 | 0.0 | 2 |
| verbatim_in_abstract_eval | likely_refutes | 0.3333333333333333 | 1.0 | 0.5 | 1 |
| verbatim_in_abstract_eval | not_enough_info | 0.8 | 0.8 | 0.8 | 10 |
| sentence_level_gold_eval | likely_supports | 0.6666666666666666 | 0.1038961038961039 | 0.1797752808988764 | 77 |
| sentence_level_gold_eval | likely_refutes | 0.39285714285714285 | 0.6666666666666666 | 0.4943820224719101 | 33 |
| sentence_level_gold_eval | not_enough_info | 0.6767241379310345 | 0.8263157894736842 | 0.7440758293838863 | 190 |

### 5. 查詢類型分組分析（1,075 題）

來源：[query_type_summary.json](experiments/query_type_analysis/query_type_summary.json)。各維度彼此重疊；低詞彙重疊組樣本數僅 20，估計不穩定。

| dimension | bucket | count | tfidf ndcg@10 | dense ndcg@10 | rrf ndcg@10 |
| --- | --- | --- | --- | --- | --- |
| has_numeric | false | 636 | 0.23579221598036926 | 0.4384081389948021 | 0.407218378860967 |
| has_numeric | true | 439 | 0.2500799185069663 | 0.4614808032150388 | 0.4244108176097043 |
| is_compound | false | 609 | 0.23674066408401462 | 0.4671419910962705 | 0.4214600848262714 |
| is_compound | true | 466 | 0.24801259476589732 | 0.42259265329284845 | 0.4048026743069441 |
| length_bucket | long | 502 | 0.2615363560669881 | 0.4335369942694145 | 0.41836243457639594 |
| length_bucket | medium | 383 | 0.20885812935746026 | 0.433343205433642 | 0.38849825213995803 |
| length_bucket | short | 190 | 0.25507904893967226 | 0.51479805372508 | 0.45523402715410793 |
| lexical_overlap_bucket | high | 532 | 0.2778578907842958 | 0.48928176334549306 | 0.4572245392726899 |
| lexical_overlap_bucket | low | 20 | 0.11989044006028785 | 0.09765233999147711 | 0.11804043197980359 |
| lexical_overlap_bucket | medium | 523 | 0.20942777607958304 | 0.41905679562612685 | 0.38184125115404993 |

### 6. 本機 Ollama 4 模式 RAG Pilot（`n=6`，24 次推論）

來源：[rag_eval_summary.json](experiments/rag_eval_pilot/rag_eval_summary.json)。`no_rag` 無檢索上下文，其引用欄位不可與 RAG 模式混比。

| mode | n | status_counts | auto_citation_existence_rate | all_citations_in_context_rate | invalid_citation_count | truncation_rate | mean_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no_rag | 6 | {"ok": 6} | 0.0 | 1.0 | 0 | 0.0 | 16539.29 |
| tfidf | 6 | {"ok": 6} | 0.6666666666666666 | 1.0 | 0 | 0.3333333333333333 | 10679.19 |
| dense | 6 | {"ok": 6} | 1.0 | 1.0 | 0 | 1.0 | 20852.96 |
| rrf | 6 | {"ok": 6} | 1.0 | 1.0 | 0 | 0.8333333333333334 | 20689.46 |

---

## 限制與解讀

- **子集與全語料**：結果來自 `subset_main` 的 50,000 篇文件，而非約 540 萬篇完整語料；保留已知 qrels 文件並抽樣其餘文件會改變候選集合，不能外推為全語料表現。
- **自行切分**：dev/test 是從官方 Climate-FEVER test split 自行切分的查詢，不是官方獨立 dev/test；dev 用於選參，test 用於評估。
- **qrels 不完整**：未標註不代表不相關，基於現有 qrels 的 recall、nDCG 可能低估有用文件，也不能衡量所有有效證據。
- **摘要與全文的粒度落差**：檢索語料是文章摘要，原始 stance gold 是全文中的證據句。`verbatim_in_abstract_eval` 僅對摘要中逐字找到的 gold 句評分（樣本少且有選擇偏差）；`sentence_level_gold_eval` 直接對頁面配對的原始 gold 句做 NLI，兩者不可互換；`DISPUTED` 為 claim 層標籤，未強行映射成三類 evidence 標籤。
- **NLI 限制**：模型可能受僅依假設（hypothesis-only）的先驗偏差影響（QA-4 中 5 份無關文件有 2 份觀察到此現象）；超過 512 tokens 的 NLI 輸入會被截斷，並以 `was_truncated` 及 `[NLI 輸入已截斷]` 標示。
- **引用檢查**：程式只檢查答案引用的 ID 是否存在於提供的上下文，並不證明該段內容支持主張；實質支持度與事實正確性須依人工評估指引查核。
- **語言與重現性**：檢索與資料皆為英文（中文介面不代表支援中文檢索）；資料集 revision、模型與套件未完全鎖版，生成結果與延遲會隨硬體與環境變動。
