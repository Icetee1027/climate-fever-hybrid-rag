import copy
import json
from pathlib import Path

import pytest
from src.app.charts import (build_retrieval_quality_chart, build_latency_tradeoff_chart,
    build_topk_tradeoff_chart, build_reranker_comparison_chart, build_stance_confusion_heatmap,
    build_query_type_chart, build_rag_pilot_chart, export_all_charts)

BASE = Path(__file__).resolve().parents[1] / 'experiments'

def read(path):
    return json.loads((BASE / path).read_text(encoding='utf-8'))

@pytest.fixture
def inputs():
    return [read('retrieval_eval_subset_main/summary.json'), read('topk_reranker_subset_main/topk_summary.json'),
            read('topk_reranker_subset_main/reranker_summary.json'), read('stance_eval/stance_metrics.json'),
            read('query_type_analysis/query_type_summary.json'), read('rag_eval_pilot/rag_eval_summary.json')]

@pytest.mark.parametrize('weighted', [False, True])
def test_chart_specs(inputs, weighted):
    summary, topk, reranker, stance, query, rag = copy.deepcopy(inputs)
    if weighted:
        summary['quality']['weighted_rrf'] = copy.deepcopy(summary['quality']['rrf'])
        summary['latency']['methods']['weighted_rrf'] = copy.deepcopy(summary['latency']['methods']['rrf'])
        topk += [dict(row, method='weighted_rrf') for row in topk if row['method'] == 'rrf']
        for group in query['groups']:
            group['methods']['weighted_rrf'] = copy.deepcopy(group['methods']['rrf'])
    charts = [build_retrieval_quality_chart(summary), build_latency_tradeoff_chart(summary),
              build_topk_tradeoff_chart(topk), build_reranker_comparison_chart(reranker),
              build_stance_confusion_heatmap(stance), build_query_type_chart(query), build_rag_pilot_chart(rag)]
    assert all(chart.to_dict() for chart in charts)


def test_png_export(tmp_path):
    paths = export_all_charts(BASE, tmp_path)
    assert len(paths) == 7
    assert all(path.read_bytes().startswith(b'\x89PNG\r\n\x1a\n') for path in paths)


@pytest.mark.parametrize('weighted', [False, True])
def test_synthetic_chart_specs(weighted):
    methods = ['tfidf', 'dense', 'rrf'] + (['weighted_rrf'] if weighted else [])
    metrics = {'recall@5': .3, 'recall@10': .5, 'ndcg@10': .4}
    summary = {'quality': {m: {'metrics': metrics} for m in methods},
               'latency': {'methods': {m: {'warm': {'mean_ms': 12}} for m in methods}}}
    topk = [{'split': 'test', 'method': m, 'k': k, f'recall@{k}': .4, f'ndcg@{k}': .3,
             'avg_approx_context_tokens': 100*k, 'any_truncated_rate': .2, 'dropped_doc_query_rate': .1}
            for m in methods for k in (1, 3, 5, 10)]
    rerank = [dict(method=m, mean_rerank_latency_ms=5, **metrics) for m in ('dense', 'dense+rerank', 'rrf', 'rrf+rerank')]
    labels = ['supports', 'refutes', 'unknown']
    stance = {'sentence_level_gold_eval': {'labels': labels, 'sample_count': 300,
              'confusion_matrix': [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
              'per_class': {label: {'f1': .4} for label in labels}}}
    query = {'groups': [{'dimension': 'length_bucket', 'bucket': 'short', 'count': 10,
                         'methods': {m: {'ndcg@10': .4} for m in methods}}]}
    rag = {'modes': {m: {'auto_citation_existence_rate': .5, 'mean_latency_ms': 1000} for m in methods}}
    for chart in (build_retrieval_quality_chart(summary), build_latency_tradeoff_chart(summary),
                  build_topk_tradeoff_chart(topk), build_reranker_comparison_chart(rerank),
                  build_stance_confusion_heatmap(stance), build_query_type_chart(query), build_rag_pilot_chart(rag)):
        assert chart.to_dict()
