"""Interactive benchmark charts and standalone PNG export."""
import argparse
import json
from pathlib import Path

import altair as alt

PALETTE = {'tfidf': '#64748B', 'dense': '#0284C7', 'rrf': '#D97706',
           'weighted_rrf': '#0F766E', 'no_rag': '#94A3B8',
           'dense+rerank': '#0369A1', 'rrf+rerank': '#B45309'}
COLOR = alt.Color('method:N', title='方法', scale=alt.Scale(domain=list(PALETTE), range=list(PALETTE.values())))


def _data(rows):
    return alt.Data(values=rows)


def _style(chart):
    return (chart.configure_view(stroke=None).configure(background='transparent')
            .configure_axis(labelFontSize=12, titleFontSize=13, gridColor='#E2E8F0', domainColor='#CBD5E1')
            .configure_legend(labelFontSize=12, titleFontSize=12)
            .configure_title(fontSize=16, subtitleFontSize=12, anchor='start', color='#0F172A'))


def _bars(rows, title, subtitle=None):
    base = alt.Chart(_data(rows)).encode(
        x=alt.X('metric:N', title='評估指標', sort=None), xOffset=alt.XOffset('method:N', sort=list(PALETTE)),
        y=alt.Y('value:Q', title='分數', scale=alt.Scale(domainMin=0)), color=COLOR,
        tooltip=[alt.Tooltip('method:N', title='方法'), alt.Tooltip('metric:N', title='指標'), alt.Tooltip('value:Q', title='分數', format='.3f')])
    return (base.mark_bar() + base.mark_text(dy=-7, color='#0F172A', fontSize=12).encode(text=alt.Text('value:Q', format='.3f'))).properties(title=alt.Title(title, subtitle=subtitle or []), height=300)


def build_retrieval_quality_chart(summary):
    rows = [{'method': m, 'metric': label, 'value': v['metrics'][key]} for m, v in summary['quality'].items()
            for key, label in [('recall@5', 'Recall@5'), ('recall@10', 'Recall@10'), ('ndcg@10', 'nDCG@10')]]
    return _style(_bars(rows, '核心檢索品質'))


def build_latency_tradeoff_chart(summary):
    rows = [{'method': m, 'latency': summary['latency']['methods'][m]['warm']['mean_ms'],
             'ndcg': v['metrics']['ndcg@10'], 'recall': v['metrics']['recall@10']}
            for m, v in summary['quality'].items() if m in summary['latency']['methods']]
    base = alt.Chart(_data(rows)).encode(x=alt.X('latency:Q', title='熱查詢平均延遲 (ms)'),
        y=alt.Y('ndcg:Q', title='nDCG@10'), color=COLOR,
        tooltip=[alt.Tooltip('method:N', title='方法'), alt.Tooltip('latency:Q', title='延遲 (ms)', format='.1f'), alt.Tooltip('ndcg:Q', format='.3f'), alt.Tooltip('recall:Q', format='.3f')])
    return _style((base.mark_circle(opacity=.85).encode(size=alt.Size('recall:Q', title='Recall@10', scale=alt.Scale(range=[100, 800]))) +
                   base.mark_text(dx=12, dy=-10, align='left', fontSize=12).encode(text='method:N')).properties(title='速度與品質', height=300))


def _topk_rows(data):
    if isinstance(data, list): return data
    return [{'split': split, 'method': method, 'k': int(k), **values}
            for split, methods in data.items() for method, ks in methods.items() for k, values in ks.items()]


def build_topk_tradeoff_chart(topk_data):
    rows = [r for r in _topk_rows(topk_data) if r.get('split') == 'test']
    quality, tokens, rates = [], [], []
    for r in rows:
        k = int(r['k'])
        for metric in ('recall', 'ndcg'):
            quality.append({'method': r['method'], 'k': k, 'metric': metric.upper()+'@K', 'value': r[f'{metric}@{k}']})
        tokens.append({'method': r['method'], 'k': k, 'value': r['avg_approx_context_tokens']})
        for key, label in [('any_truncated_rate', '截斷率'), ('dropped_doc_query_rate', '丟檔率')]:
            rates.append({'method': r['method'], 'k': k, 'metric': label, 'value': r[key]})
    x = alt.X('k:Q', title='K', axis=alt.Axis(values=[1,3,5,10]))
    left = alt.Chart(_data(quality)).mark_line(point=True).encode(x=x, y=alt.Y('value:Q', title='檢索品質'), color=COLOR, strokeDash=alt.StrokeDash('metric:N', title='指標'), tooltip=['method:N', 'k:Q', 'metric:N', alt.Tooltip('value:Q', format='.3f')]).properties(title='Recall@K 與 nDCG@K', width=300, height=280)
    token = alt.Chart(_data(tokens)).mark_line(point=True).encode(x=x, y=alt.Y('value:Q', title='平均上下文 Token'), color=COLOR, tooltip=['method:N', 'k:Q', alt.Tooltip('value:Q', format='.1f')])
    rate = alt.Chart(_data(rates)).mark_line(point=True).encode(x=x, y=alt.Y('value:Q', title='截斷率 / 丟檔率', axis=alt.Axis(format='%'), scale=alt.Scale(domain=[0,1])), color=COLOR, strokeDash=alt.StrokeDash('metric:N', title='比率'), tooltip=['method:N', 'k:Q', 'metric:N', alt.Tooltip('value:Q', format='.1%')])
    right = (token + rate).resolve_scale(y='independent').properties(title='上下文負擔', width=300, height=280)
    return _style(alt.hconcat(left, right))


def build_reranker_comparison_chart(rerank_data):
    data = rerank_data if isinstance(rerank_data, list) else rerank_data.get('results', rerank_data.get('rows', []))
    rows = [{'method': r['method'], 'metric': label, 'value': r[key]} for r in data for key,label in [('recall@5','Recall@5'),('recall@10','Recall@10'),('ndcg@10','nDCG@10')]]
    lat = '；'.join(f"{r['method']}: {r.get('mean_rerank_latency_ms', 0):.1f} ms" for r in data if '+rerank' in r['method'])
    return _style(_bars(rows, 'Reranker 前後比較', ['平均額外重排延遲：'+lat]))


def build_stance_confusion_heatmap(stance_metrics):
    e = stance_metrics['sentence_level_gold_eval']; labels=e['labels']; matrix=e['confusion_matrix']
    rows=[{'gold': g, 'predicted': p, 'count': matrix[i][j]} for i,g in enumerate(labels) for j,p in enumerate(labels)]
    base=alt.Chart(_data(rows)).encode(x=alt.X('predicted:N', title='預測立場', sort=labels), y=alt.Y('gold:N', title='標準立場', sort=labels), tooltip=['gold:N','predicted:N','count:Q'])
    heat=(base.mark_rect().encode(color=alt.Color('count:Q', title='數量', scale=alt.Scale(scheme='tealblues'))) + base.mark_text(fontSize=14, fontWeight='bold').encode(text='count:Q', color=alt.condition(alt.datum.count > max(max(r) for r in matrix)/2, alt.value('white'), alt.value('#0F172A')))).properties(title=f"句子立場混淆矩陣 (n={e['sample_count']})", width=300, height=260)
    f1=[{'label': k, 'f1': v['f1']} for k,v in e['per_class'].items()]
    bars=alt.Chart(_data(f1)).mark_bar(color='#0F766E').encode(y=alt.Y('label:N', title='類別', sort=labels), x=alt.X('f1:Q', title='F1', scale=alt.Scale(domain=[0,1])), tooltip=['label:N',alt.Tooltip('f1:Q',format='.3f')]).properties(title='各類別 F1', width=250, height=260)
    return _style(alt.hconcat(heat,bars))


def build_query_type_chart(query_type_data, dimension='length_bucket'):
    rows=[{'method': m, 'metric': f"{g['bucket']} (n={g['count']})", 'value': v['ndcg@10']} for g in query_type_data['groups'] if g['dimension']==dimension for m,v in g['methods'].items()]
    return _style(_bars(rows, '查詢類型 · nDCG@10'))


def build_rag_pilot_chart(rag_summary):
    rows=[{'method': m, 'citation': v['auto_citation_existence_rate']*100, 'seconds': v['mean_latency_ms']/1000} for m,v in rag_summary['modes'].items()]
    def panel(field, title, unit):
        base=alt.Chart(_data(rows)).encode(x=alt.X('method:N',title='模式',sort=list(PALETTE)), y=alt.Y(field+':Q',title=title), color=COLOR, tooltip=['method:N', alt.Tooltip(field+':Q', format='.1f', title=title)])
        return (base.mark_bar() + base.mark_text(dy=-7,color='#0F172A',fontSize=12).encode(text=alt.Text(field+':Q',format='.1f'))).properties(title=title, width=300,height=280)
    return _style(alt.hconcat(panel('citation','有效引用檢出率 (%)','%'),panel('seconds','平均總耗時 (秒)','秒')))


def export_all_charts(experiments_dir: Path, output_dir: Path) -> list[Path]:
    import vl_convert as vlc
    base=Path(experiments_dir); output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    def read(path): return json.loads((base/path).read_text(encoding='utf-8'))
    summary=read('retrieval_eval_subset_main/summary.json')
    charts=[('retrieval_quality',build_retrieval_quality_chart(summary)),('latency_tradeoff',build_latency_tradeoff_chart(summary)),('topk_tradeoff',build_topk_tradeoff_chart(read('topk_reranker_subset_main/topk_summary.json'))),('reranker_comparison',build_reranker_comparison_chart(read('topk_reranker_subset_main/reranker_summary.json'))),('stance_confusion',build_stance_confusion_heatmap(read('stance_eval/stance_metrics.json'))),('query_type',build_query_type_chart(read('query_type_analysis/query_type_summary.json'))),('rag_pilot',build_rag_pilot_chart(read('rag_eval_pilot/rag_eval_summary.json')))]
    paths=[]
    for name,chart in charts:
        path=output_dir/(name+'.png'); path.write_bytes(vlc.vegalite_to_png(chart.to_dict(), scale=2.0)); paths.append(path)
    return paths


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments-dir',type=Path,default=Path('experiments'))
    parser.add_argument('--output-dir',type=Path,default=Path('experiments/charts'))
    args=parser.parse_args()
    for path in export_all_charts(args.experiments_dir,args.output_dir): print(path)
