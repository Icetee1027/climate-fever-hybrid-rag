"""Interactive benchmark charts and standalone PNG export."""
import argparse
import json
from pathlib import Path

import altair as alt

PALETTE = {'tfidf': '#64748B', 'dense': '#0284C7', 'rrf': '#D97706',
           'weighted_rrf': '#0F766E', 'dense+rerank': '#0369A1',
           'rrf+rerank': '#B45309', 'no_rag': '#94A3B8'}
DARK_PALETTE = {'tfidf': '#94A3B8', 'dense': '#38BDF8', 'rrf': '#FBBF24',
                'weighted_rrf': '#2DD4BF', 'dense+rerank': '#0EA5E9',
                'rrf+rerank': '#F59E0B', 'no_rag': '#CBD5E1'}
METHOD_COLORS = PALETTE


def _method_color_scale(methods_present, dark: bool = False):
    pal = DARK_PALETTE if dark else METHOD_COLORS
    present = set(methods_present)
    domain = [method for method in pal if method in present]
    return alt.Scale(domain=domain, range=[pal[method] for method in domain])


def _color(rows, dark: bool = False, orient: str = 'right'):
    return alt.Color('method:N', title='方法', scale=_method_color_scale((r['method'] for r in rows), dark=dark), legend=alt.Legend(orient=orient))


def _data(rows):
    return alt.Data(values=rows)


def _style(chart, dark: bool = False):
    grid = '#263244' if dark else '#E2E8F0'
    domain = '#475569' if dark else '#CBD5E1'
    fg = '#F8FAFC' if dark else '#0F172A'
    muted = '#CBD5E1' if dark else '#475569'
    return (chart.configure_view(stroke=None).configure(background='transparent')
            .configure_axis(labelFontSize=12, titleFontSize=13, labelColor=muted, titleColor=fg, gridColor=grid, domainColor=domain)
            .configure_legend(labelFontSize=12, titleFontSize=12, labelColor=muted, titleColor=fg)
            .configure_title(fontSize=15, subtitleFontSize=12, anchor='start', color=fg, subtitleColor=muted))


def _bars(rows, title, subtitle=None, x_title='評估指標', sort=None, dark: bool = False):
    text_color = '#F8FAFC' if dark else '#1E293B'
    base = alt.Chart(_data(rows)).encode(
        x=alt.X('metric:N', title=x_title, sort=sort, axis=alt.Axis(labelAngle=0), scale=alt.Scale(paddingInner=0.18)),
        xOffset=alt.XOffset('method:N', sort=list(PALETTE), scale=alt.Scale(paddingInner=0.14)),
        y=alt.Y('value:Q', title='分數', scale=alt.Scale(domain=[0, 0.62])),
        color=_color(rows, dark=dark, orient='bottom'),
        tooltip=[alt.Tooltip('method:N', title='方法'), alt.Tooltip('metric:N', title='指標'), alt.Tooltip('value:Q', title='分數', format='.3f')])
    return (base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3) + base.mark_text(dy=-6, color=text_color, fontSize=10.5).encode(text=alt.Text('value:Q', format='.3f'))).properties(title=alt.Title(title, subtitle=subtitle or []), width=480, height=340)


def build_retrieval_quality_chart(summary, dark: bool = False):
    rows = [{'method': m, 'metric': label, 'value': v['metrics'][key]} for m, v in summary['quality'].items()
            for key, label in [('recall@5', 'Recall@5'), ('recall@10', 'Recall@10'), ('ndcg@10', 'nDCG@10')]]
    return _style(_bars(rows, '核心檢索品質', dark=dark), dark=dark)


def build_latency_tradeoff_chart(summary, dark: bool = False):
    rows = [{'method': m, 'latency': summary['latency']['methods'][m]['warm']['mean_ms'],
             'ndcg': v['metrics']['ndcg@10'], 'recall': v['metrics']['recall@10']}
            for m, v in summary['quality'].items() if m in summary['latency']['methods']]
    for row in rows:
        row['label'] = f"{row['method']} ({row['ndcg']:.3f})"
    base = alt.Chart(_data(rows)).encode(
        x=alt.X('latency:Q', title='熱查詢平均延遲 (ms)', scale=alt.Scale(domain=[0, 325])),
        y=alt.Y('ndcg:Q', title='nDCG@10', scale=alt.Scale(domain=[0.18, 0.50])), color=_color(rows, dark=dark, orient='bottom'),
        tooltip=[alt.Tooltip('method:N', title='方法'), alt.Tooltip('latency:Q', title='延遲 (ms)', format='.1f'), alt.Tooltip('ndcg:Q', format='.3f'), alt.Tooltip('recall:Q', title='Recall@10', format='.3f')])
    chart = base.mark_circle(opacity=.9).encode(size=alt.Size('recall:Q', scale=alt.Scale(range=[120, 720]), legend=None))
    offsets = {'tfidf': (16, 4, 'left'), 'dense': (-16, -12, 'right'),
               'weighted_rrf': (0, -24, 'center'), 'rrf': (0, 26, 'center')}
    for method, (dx, dy, align) in offsets.items():
        chart += base.transform_filter(alt.datum.method == method).mark_text(dx=dx, dy=dy, align=align, fontSize=11.5, fontWeight='bold').encode(text='label:N')
    return _style(chart.properties(title=alt.Title('速度與品質', subtitle='泡泡大小表示 Recall@10'), width=460, height=340), dark=dark)


def _topk_rows(data):
    if isinstance(data, list): return data
    return [{'split': split, 'method': method, 'k': int(k), **values}
            for split, methods in data.items() for method, ks in methods.items() for k, values in ks.items()]


def build_topk_tradeoff_chart(topk_data, dark: bool = False):
    rows = [r for r in _topk_rows(topk_data) if r.get('split') == 'test']
    quality, tokens, rates = [], [], []
    for r in rows:
        k = int(r['k'])
        for metric in ('recall', 'ndcg'):
            quality.append({'method': r['method'], 'k': k, 'metric': metric.upper()+'@K', 'value': r[f'{metric}@{k}']})
        tokens.append({'method': r['method'], 'k': k, 'value': r['avg_approx_context_tokens']})
        for key, label in [('any_truncated_rate', '截斷率'), ('dropped_doc_query_rate', '丟檔率')]:
            rates.append({'method': r['method'], 'k': k, 'metric': label, 'value': r[key]})
    dash_col = '#E2E8F0' if dark else '#334155'
    dash_legend = alt.Legend(orient='bottom', symbolType='stroke', symbolStrokeWidth=2.5, symbolStrokeColor=dash_col, symbolSize=220)
    x = alt.X('k:Q', title='K', axis=alt.Axis(values=[1, 3, 5, 10], labelAngle=0))
    left_base = alt.Chart(_data(quality)).encode(x=x, y=alt.Y('value:Q', title='檢索品質'), color=_color(rows, dark=dark, orient='bottom'), tooltip=['method:N', 'k:Q', 'metric:N', alt.Tooltip('value:Q', format='.3f')])
    left = (left_base.mark_line(strokeWidth=2).encode(strokeDash=alt.StrokeDash('metric:N', title='線型', scale=alt.Scale(domain=['NDCG@K', 'RECALL@K'], range=[[1, 0], [6, 4]]), legend=dash_legend)) + left_base.mark_point(filled=True, size=36)).properties(title=alt.Title('Recall@K 與 nDCG@K', subtitle='實線 = nDCG@K｜虛線 = Recall@K'), width=310, height=270)
    token = alt.Chart(_data(tokens)).mark_line(point=True, strokeWidth=2).encode(x=x, y=alt.Y('value:Q', title='平均上下文 Token', scale=alt.Scale(domain=[0, 2200])), color=_color(rows, dark=dark, orient='bottom'), tooltip=['method:N', 'k:Q', alt.Tooltip('value:Q', format='.1f')])
    rate_base = alt.Chart(_data(rates)).encode(x=x, y=alt.Y('value:Q', title='截斷率 / 丟檔率', axis=alt.Axis(format='%'), scale=alt.Scale(domain=[0, 1.05])), color=_color(rows, dark=dark, orient='bottom'), tooltip=['method:N', 'k:Q', 'metric:N', alt.Tooltip('value:Q', format='.1%')])
    rate = rate_base.mark_line(strokeWidth=2).encode(strokeDash=alt.StrokeDash('metric:N', title='線型', scale=alt.Scale(domain=['截斷率', '丟檔率'], range=[[4, 3], [1, 3]]), legend=dash_legend)) + rate_base.mark_point(filled=True, size=32)
    right = (token + rate).resolve_scale(y='independent').properties(title=alt.Title('上下文負擔', subtitle='實線 = 平均 Token｜虛線 = 截斷率｜點線 = 丟檔率'), width=310, height=270)
    return _style(alt.hconcat(left, right), dark=dark)


def build_reranker_comparison_chart(rerank_data, dark: bool = False):
    data = rerank_data if isinstance(rerank_data, list) else rerank_data.get('results', rerank_data.get('rows', []))
    rows = [{'method': r['method'], 'metric': label, 'value': r[key]} for r in data for key,label in [('recall@5','Recall@5'),('recall@10','Recall@10'),('ndcg@10','nDCG@10')]]
    lat = '；'.join(f"{r['method']}: {r.get('mean_rerank_latency_ms', 0):.1f} ms" for r in data if '+rerank' in r['method'])
    return _style(_bars(rows, 'Reranker 前後比較', ['平均額外重排延遲：'+lat], dark=dark), dark=dark)


def build_stance_confusion_heatmap(stance_metrics, dark: bool = False):
    text_fg = '#F8FAFC' if dark else '#0F172A'
    e = stance_metrics['sentence_level_gold_eval']; labels=e['labels']; matrix=e['confusion_matrix']
    short_labels = {'likely_supports': '支持 (supports)', 'likely_refutes': '反駁 (refutes)', 'not_enough_info': '不足 (NEI)'}
    disp = [short_labels.get(l, l) for l in labels]
    rows=[{'gold': short_labels.get(g, g), 'predicted': short_labels.get(p, p), 'count': matrix[i][j]} for i,g in enumerate(labels) for j,p in enumerate(labels)]
    max_val = max(max(r) for r in matrix)
    base=alt.Chart(_data(rows)).encode(x=alt.X('predicted:N', title='預測立場', sort=disp, axis=alt.Axis(labelAngle=0, labelOverlap=False)), y=alt.Y('gold:N', title='標準立場', sort=disp), tooltip=['gold:N','predicted:N','count:Q'])
    heat=(base.mark_rect().encode(color=alt.Color('count:Q', title='數量', scale=alt.Scale(scheme='tealblues'))) + base.mark_text(fontSize=14, fontWeight='bold').encode(text='count:Q', color=alt.condition(alt.datum.count > max_val * 0.45, alt.value('#FFFFFF'), alt.value('#0F172A')))).properties(title=f"句子立場混淆矩陣 (n={e['sample_count']})", width=320, height=260)
    f1=[{'label': short_labels.get(k, k), 'f1': v['f1']} for k,v in e['per_class'].items()]
    f1_base=alt.Chart(_data(f1)).encode(y=alt.Y('label:N', title='類別', sort=disp), x=alt.X('f1:Q', title='F1', scale=alt.Scale(domain=[0,1.08])), tooltip=['label:N',alt.Tooltip('f1:Q',format='.3f')])
    bars=(f1_base.mark_bar(color='#2DD4BF' if dark else '#0F766E', cornerRadiusTopRight=4, cornerRadiusBottomRight=4) + f1_base.mark_text(dx=6, align='left', color=text_fg, fontSize=12).encode(text=alt.Text('f1:Q', format='.3f'))).properties(title='各類別 F1', width=260, height=260)
    return _style(alt.hconcat(heat,bars), dark=dark)


def build_query_type_chart(query_type_data, dimension='length_bucket', dark: bool = False):
    rows=[{'method': m, 'metric': f"{g['bucket']} (n={g['count']})", 'value': v['ndcg@10']} for g in query_type_data['groups'] if g['dimension']==dimension for m,v in g['methods'].items()]
    order = ['short', 'low', 'false', 'medium', 'long', 'high', 'true']
    groups = [g for g in query_type_data['groups'] if g['dimension'] == dimension]
    groups.sort(key=lambda g: order.index(str(g['bucket']).lower()) if str(g['bucket']).lower() in order else len(order))
    labels = [f"{g['bucket']} (n={g['count']})" for g in groups]
    return _style(_bars(rows, '查詢類型 · nDCG@10', x_title='分組類別', sort=labels, dark=dark).properties(width=520, height=340), dark=dark)


def build_rag_pilot_chart(rag_summary, dark: bool = False):
    text_fg = '#F8FAFC' if dark else '#0F172A'
    rows=[{'method': m, 'citation': v['auto_citation_existence_rate']*100, 'seconds': v['mean_latency_ms']/1000} for m,v in rag_summary['modes'].items()]
    def panel(field, title, unit):
        base=alt.Chart(_data(rows)).encode(x=alt.X('method:N',title='模式',sort=list(PALETTE), axis=alt.Axis(labelAngle=0)), y=alt.Y(field+':Q',title=title, scale=alt.Scale(domain=[0, 112 if field == 'citation' else 25])), color=_color(rows, dark=dark, orient='bottom'), tooltip=['method:N', alt.Tooltip(field+':Q', format='.1f', title=title)])
        return (base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3) + base.mark_text(dy=-7,color=text_fg,fontSize=12).encode(text=alt.Text(field+':Q',format='.1f'))).properties(title=title, width=300,height=280)
    return _style(alt.hconcat(panel('citation','有效引用檢出率 (%)','%'),panel('seconds','平均總耗時 (秒)','秒')), dark=dark)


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
