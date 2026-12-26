import csv
import json
import sqlite3

import pytest

from src.evaluation.query_analysis import categorize_query, aggregate_groups, analyze
from src.evaluation.human_eval import (DIMENSION_FIELDS, FIELDS, generate_dual_rater_sheets,
                                       evaluate_inter_rater_agreement, summarize_adjudicated)


def test_categories():
    assert categorize_query('word ' * 11)['length_bucket'] == 'short'
    assert categorize_query('word ' * 12)['length_bucket'] == 'medium'
    assert categorize_query('word ' * 20)['length_bucket'] == 'medium'
    assert categorize_query('word ' * 21)['length_bucket'] == 'long'
    assert categorize_query('A million and °C')['has_numeric']
    assert categorize_query('A million and °C')['is_compound']
    assert categorize_query('why; now')['is_compound']
    assert not categorize_query('candy anderson')['is_compound']
    assert categorize_query('', ['text'])['lexical_overlap_bucket'] == 'low'
    assert categorize_query('a b c d e f g h i j', ['a b c'])['lexical_overlap_bucket'] == 'medium'
    assert categorize_query('a b c d e', ['a b c'])['lexical_overlap_bucket'] == 'high'


def test_aggregation_and_join(tmp_path):
    data, out = tmp_path / 'data', tmp_path / 'out'
    data.mkdir()
    (data / 'queries_test.jsonl').write_text(json.dumps({'query_id': '1', 'text': 'a b'}) + '\n')
    (data / 'qrels.jsonl').write_text(json.dumps({'query_id': '1', 'doc_id': 'd', 'relevance': 1}) + '\n')
    with sqlite3.connect(data / 'docstore.sqlite') as db:
        db.execute('create table docs (doc_id text, full_text text)')
        db.execute('insert into docs values (?, ?)', ('d', 'a'))
    methods = {m: {'metrics': {'recall@5': .5, 'recall@10': 1, 'ndcg@10': .25}} for m in ('tfidf', 'dense', 'rrf')}
    metrics = tmp_path / 'metrics.jsonl'
    metrics.write_text(json.dumps({'query_id': '1', 'text': 'a b', 'methods': methods}) + '\n')
    summary = analyze(data, metrics, out)
    assert len(summary) == 4
    assert summary[0]['methods']['tfidf']['recall@5'] == .5
    assert summary[0]['warning']
    assert json.loads((out / 'query_groups.jsonl').read_text())['lexical_overlap_bucket'] == 'medium'
    assert 'runtime' in (out / 'query_type_summary.json').read_text()
    rows = [{'query_id': str(i), 'text': 'x', **categorize_query('x'), 'methods': methods} for i in range(2)]
    assert aggregate_groups(rows)[0]['count'] == 2


def test_sampling(tmp_path):
    queries = [{'query_id': str(i), 'text': f'query {i}'} for i in range(20)]
    groups = [{'query_id': q['query_id'], **categorize_query(q['text'])} for q in queries]
    result = generate_dual_rater_sheets(queries, groups, tmp_path, pilot_n=4, full_n=10)
    assert set(result['pilot_query_ids']) <= set(result['expanded_query_ids'])
    assert result == generate_dual_rater_sheets(queries, groups, tmp_path, pilot_n=4, full_n=10)
    for sample, n in [('pilot', 4), ('expanded', 10)]:
        a = (tmp_path / f'{sample}_rater_a.csv').read_text()
        assert a == (tmp_path / f'{sample}_rater_b.csv').read_text()
        rows = list(csv.DictReader(a.splitlines()))
        assert len(rows) == n * 4
        assert {r['mode'] for r in rows} == {'no_rag', 'tfidf', 'dense', 'rrf'}
    with pytest.raises(ValueError):
        generate_dual_rater_sheets(queries, groups[:-1], tmp_path)


def test_agreement_and_summary(tmp_path):
    def write(path, values):
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for i, value in enumerate(values):
                writer.writerow({'query_id': str(i), 'mode': 'tfidf', 'citation_exists': value})
    a, b = tmp_path / 'a.csv', tmp_path / 'b.csv'
    write(a, ['yes', 'no', 'yes', 'N/A', ''])
    write(b, ['yes', 'yes', 'no', 'no', ''])
    result = evaluate_inter_rater_agreement(a, b, tmp_path)
    assert result['citation_exists']['n'] == 3
    assert result['citation_exists']['exact_agreement'] == pytest.approx(1/3)
    assert result['citation_exists']['cohen_kappa'] == pytest.approx(-.5)
    disagreements = list(csv.DictReader((tmp_path / 'disagreements.csv').open()))
    assert len(disagreements) == 3
    assert {r['query_id'] for r in disagreements} == {'1', '2', '3'}
    summary = summarize_adjudicated(a)
    assert next(r for r in summary if r['rating'] == 'yes')['proportion'] == pytest.approx(2/3)
