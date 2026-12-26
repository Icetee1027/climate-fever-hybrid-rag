# Climate-RAG：氣候主張的證據檢索與回答

本專案使用 Climate-FEVER 英文氣候主張與文件，建立 TF-IDF、dense、RRF 融合檢索及 Ollama RAG 原型，並提供 reranker 和 stance 分類。研究問題是：不同檢索方法、top-K 和重新排序如何影響證據檢索，以及提供檢索上下文與不提供上下文的回答有何差異？這是研究原型，並非自動事實查核的保證。

## 與 HW3 的關係

依 [HW3 差異文件](docs/hw3_diff.md)，系統保留小寫 `[A-Za-z0-9]+` 斷詞、不移除停用詞、不做 stemming 或 lemmatization、`(1 + ln(tf)) * ln(N / df)` 權重、cosine 相似度和 `(-score, doc_id)` 平手排序；RAG 保留 `llama3.1:8b`、temperature 0.1 及 no-RAG 對照。變更包括停用將一般英文 `and`、`or`、`not` 誤判為布林查詢的機制，以 SQLite 文件 ID 查詢保留排名，使用稀疏索引，加入上下文預算、截斷提示、證據分隔和引用 ID 驗證，並移除 HW3 學號規則。目前程式已包含相關元件。

## 資料集與模型外部連結（不納入 Git）

| 資源 | 大小與取得方式 |
| --- | --- |
| [mteb/climate-fever](https://huggingface.co/datasets/mteb/climate-fever) | 原始資料約 3.26 GB；由 `python -m src.data.prepare` 自動下載 |
| [tdiggelm/climate_fever](https://huggingface.co/datasets/tdiggelm/climate_fever) | 由 `python -m src.evaluation.stance_eval` 自動下載 |
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | 約 130 MB；由 Dense retriever 自動下載 |
| [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | 約 90 MB；選配 Reranker，按需自動下載 |
| [MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) | 約 370 MB；選配 NLI stance classifier，按需自動下載 |
| [llama3.1:8b](https://ollama.com/library/llama3.1:8b) | 約 4.9 GB；透過 `ollama pull llama3.1:8b` 安裝 |

### （選配）預建子集與索引快速下載

`data/`（約 74 MB）與 `indexes/`（約 97 MB）不納入 Git。維護者可將 `climate-rag-subset_main-assets.tar.gz` 上傳至 **GitHub Releases** 或 **Google Drive**，並在此貼上連結：&lt;在此填入 GitHub Release 或 Google Drive 連結&gt;。

下載後在專案根目錄解壓，即可啟動 Streamlit，無須重新下載資料或建立索引（仍需安裝相依套件及所需模型）：

```bash
tar -xzf climate-rag-subset_main-assets.tar.gz
streamlit run src/app/streamlit_app.py
```

## 安裝與重現

以下在專案根目錄執行。需要 Python 3.13、Ollama、下載 Hugging Face 資料與模型的網路連線，以及足夠磁碟與記憶體。Ollama 服務須運作；若尚未啟動，可在另一個終端執行 `ollama serve`。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
ollama pull llama3.1:8b
```

設定合併 [default.yaml](config/default.yaml) 與 [subset_main.yaml](config/subset_main.yaml)。以下步驟會建立或覆寫資料、索引及指定結果，請先備份要保留的檔案。資料準備保留語料中存在的 qrels 文件，對其餘文件做固定 seed 的 reservoir sampling，並從官方 test qrels 自行切分 dev/test。

```bash
python -m src.data.prepare --config config/subset_main.yaml
python -m src.retrieval.tfidf --config config/subset_main.yaml
python -m src.retrieval.dense --config config/subset_main.yaml
python -m src.retrieval.rrf --config config/subset_main.yaml --tune-dev --output experiments/rrf_dev_tuning.json
python -m src.evaluation.retrieval_eval --config config/subset_main.yaml --split test --rrf-tuning-file experiments/rrf_dev_tuning.json --output-dir experiments/retrieval_eval_subset_main
python -m src.evaluation.topk_reranker_eval --config config/subset_main.yaml --output-dir experiments/topk_reranker_subset_main
python -m src.evaluation.stance_eval --config config/subset_main.yaml --output-dir experiments/stance_eval --max-samples 300 --seed 42
python -m src.evaluation.query_analysis --data-dir data/subset_main --per-query-metrics experiments/retrieval_eval_subset_main/per_query_metrics.jsonl --output-dir experiments/query_type_analysis
```

top-K/reranker 程式讀取 dev tuning 檔；stance 評估另下載 `tdiggelm/climate_fever` 與 NLI 模型。下列命令在新目錄產生雙評分者空白表，同名表格會被覆寫。依 [人工評估指引](docs/human_eval_guidelines.md) 填入答案與證據、獨立評分、處理分歧並報告有效分母；空白表不代表已完成人工評估。

```bash
python - <<'PY'
from src.evaluation.human_eval import generate_dual_rater_sheets
generate_dual_rater_sheets('data/subset_main/queries_test.jsonl', 'experiments/query_type_analysis/query_groups.jsonl', 'experiments/human_eval_new')
PY
```

RAG 單題與介面：

```bash
python -m src.rag.pipeline --config config/subset_main.yaml --mode rrf --query "How does climate change affect sea levels?"
streamlit run src/app/streamlit_app.py
```

單題 CLI 的 RRF 使用設定檔參數；介面若找到 tuning 檔會載入其最佳參數。`src.rag.pipeline.summarize_rag_eval_jsonl` 可直接從 JSONL 輸出產生 `rag_eval_summary.json`；現有 [RAG pilot 紀錄](experiments/rag_eval_pilot/rag_eval_results.jsonl) 與 [摘要](experiments/rag_eval_pilot/rag_eval_summary.json) 可供參考。下列命令以原紀錄中的題目重跑四個模式，使用 dev tuning 的 RRF 參數，輸出到新目錄；生成結果與原摘要不保證相同。批次程式會跳過已存在的題目／模式，需重新生成時請使用新的輸出路徑。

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
from src.rag.pipeline import RagPipeline, run_rag_batch_eval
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
PY
```

## 已保存結果

以下表格的數字逐字取自連結的 JSON，保留原始精度；並非保證重跑完全相同。時間取決於執行硬體與條件。

### Dev RRF 調參

來源：[rrf_dev_tuning.json](experiments/rrf_dev_tuning.json)。Dev macro average 以 relevance > 0 視為二元相關；無相關文件的查詢計 0。最佳 RRF 依 nDCG@10 選取，不代表優於單一方法。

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

### 測試集檢索品質

來源：[summary.json](experiments/retrieval_eval_subset_main/summary.json) 的 `quality`。RRF 使用 dev 選出的參數；本次 dense 的 nDCG@10 高於 RRF。Recall 以正相關 qrels 計算，nDCG 使用分級相關度。

| method | num_evaluated_queries | recall@5 | ndcg@5 | recall@10 | ndcg@10 |
| --- | --- | --- | --- | --- | --- |
| tfidf | 1075 | 0.22466666666666665 | 0.20812098973711463 | 0.30010852713178293 | 0.24162691496564934 |
| dense | 1075 | 0.41568992248062014 | 0.4017243157537343 | 0.5154728682170543 | 0.44783037117404295 |
| rrf | 1075 | 0.3841705426356589 | 0.36173195653243007 | 0.4997209302325582 | 0.414239291056963 |

### Top-K 與重新排序

來源：[topk_summary.json](experiments/topk_reranker_subset_main/topk_summary.json)。列出 test 的 K=5 與 K=10；token 數為近似值，截斷及丟棄率按查詢計算。各 K 的延遲是共用最大 K 搜尋的時間，並非獨立的 K 延遲。完整 dev/test 與其他 K 見原檔。

| method | k | recall@k | ndcg@k | avg_approx_context_tokens | any_truncated_rate | dropped_doc_query_rate |
| --- | --- | --- | --- | --- | --- | --- |
| tfidf | 5 | 0.22466666666666665 | 0.20812098973711463 | 865.3702325581395 | 0.5441860465116279 | 0 |
| tfidf | 10 | 0.30010852713178293 | 0.24162691496564934 | 1618.834418604651 | 0.7823255813953488 | 0.28837209302325584 |
| dense | 5 | 0.41568992248062014 | 0.4017243157537343 | 1554.5804651162791 | 0.9572093023255814 | 0 |
| dense | 10 | 0.5154728682170543 | 0.44783037117404295 | 1996.4567441860465 | 0.9972093023255814 | 0.9748837209302326 |
| rrf | 5 | 0.3841705426356589 | 0.36173195653243007 | 1401.7311627906977 | 0.893953488372093 | 0 |
| rrf | 10 | 0.4997209302325582 | 0.414239291056963 | 1978.9348837209302 | 0.9925581395348837 | 0.8604651162790697 |

來源：[reranker_summary.json](experiments/topk_reranker_subset_main/reranker_summary.json)。同一 test 抽樣比較；rerank 時間只計重新排序，不含基礎檢索，且無法找回候選集以外的文件。本次 rerank 的 nDCG@10 低於各自基線。

| method | num_queries | candidate_n | recall@5 | recall@10 | ndcg@10 | mean_rerank_latency_ms |
| --- | --- | --- | --- | --- | --- | --- |
| dense | 200 | 50 | 0.44049999999999995 | 0.55375 | 0.4722039979945895 | 0.0 |
| dense+rerank | 200 | 50 | 0.3928333333333333 | 0.54225 | 0.45162950802094615 | 350.7866085576825 |
| rrf | 200 | 50 | 0.4096666666666667 | 0.53625 | 0.45301970036644656 | 0.0 |
| rrf+rerank | 200 | 50 | 0.3925 | 0.532 | 0.4482434325426602 | 356.8643652019091 |

### Stance 與對齊

來源：[alignment_report.json](experiments/stance_eval/alignment_report.json) 與 [stance_metrics.json](experiments/stance_eval/stance_metrics.json)。頁面配對不等於證據句出現在摘要；整體對齊計數涵蓋所有來源 evidence，評分只使用符合 held-out claim ID 和文字的項目。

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

### 查詢類型

來源：[query_type_summary.json](experiments/query_type_analysis/query_type_summary.json)。下表為各組 nDCG@10；分組是表面規則，不等於語意分類。詞彙重疊需要 gold doc ID，只能離線診斷；低重疊組樣本少，估計不穩定。各維度彼此重疊。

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

### RAG pilot

來源：[rag_eval_summary.json](experiments/rag_eval_pilot/rag_eval_summary.json)。這是小樣本 pilot；`no_rag` 沒有檢索上下文，不能把其引用欄位解讀為與 RAG 模式相同的證據品質指標。

| mode | n | status_counts | auto_citation_existence_rate | all_citations_in_context_rate | invalid_citation_count | truncation_rate | mean_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no_rag | 6 | {"ok": 6} | 0.0 | 1.0 | 0 | 0.0 | 16539.29 |
| tfidf | 6 | {"ok": 6} | 0.6666666666666666 | 1.0 | 0 | 0.3333333333333333 | 10679.19 |
| dense | 6 | {"ok": 6} | 1.0 | 1.0 | 0 | 1.0 | 20852.96 |
| rrf | 6 | {"ok": 6} | 1.0 | 1.0 | 0 | 0.8333333333333334 | 20689.46 |

## 限制與解讀

- **子集與全語料**：結果來自 `subset_main` 的 50,000 篇文件，而非約 540 萬篇完整語料；保留已知 qrels 文件並抽樣其餘文件會改變候選集合，不能外推為全語料表現。
- **自行切分**：dev/test 是從官方 Climate-FEVER test split 自行切分的查詢，不是官方獨立 dev/test；dev 用於選參，test 用於評估。
- **qrels 不完整**：未標註不代表不相關，基於現有 qrels 的 recall、nDCG 可能低估有用文件，也不能衡量所有有效證據。
- **摘要與全文的粒度落差**：檢索語料是文章摘要，原始 stance gold 是全文中的證據句。`verbatim_in_abstract_eval` 只對 held-out 且經正規化比對後在對應摘要中找到的 gold 句評分；樣本很少且有選擇偏差。`sentence_level_gold_eval` 從頁面配對的 held-out 原始 gold 證據句抽樣，直接對句子做 NLI，句子不必出現在摘要；這衡量句子層級分類，不代表檢索摘要或端到端 stance 的表現。兩者不可互換；`DISPUTED` 是 claim 層標籤，沒有映射成三類 evidence 標籤。
- **NLI 限制**：模型可能受僅依假設（hypothesis-only）的先驗偏差影響；QA-4 中 5 份無關文件有 2 份觀察到此現象。超過 512 tokens 的 NLI 輸入會被截斷，並以 `was_truncated` 及 `[NLI 輸入已截斷]` 標示。
- **引用檢查**：程式只檢查答案所引用的 ID 是否存在於提供的上下文，並不判斷該段內容是否支持主張，也不能證明答案正確；沒有引用時不能把「無無效 ID」當作有證據。支持性和事實正確性須依人工評估指引查核。
- **語言**：檢索模型與資料均以英文為主，僅支援英文檢索評估；繁體中文介面不代表已驗證中文或跨語言檢索。
- **重現性**：資料集 revision、模型與 Python 套件未完整鎖版；生成結果、硬體時間及模型後端可能變動。pilot 結果不是人工事實正確率或引用支持率。
