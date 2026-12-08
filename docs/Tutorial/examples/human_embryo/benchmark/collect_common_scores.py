"""Match saved benchmark scores to the current original-scratch Field test predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

METRICS = ['DES', 'DCS', 'MMDS', 'CSS', 'SDDS', 'ODS', 'TSRS', 'NFS', 'CNS', 'Overall']
METHODS = ['stvcr', 'stode', 'moscot', 'spateo', 'field']
ALIASES = {'MMDS': 'MMD', 'SDDS': 'SDD', 'TSRS': 'TSR'}


def archived_prediction(value):
    """Keep the full historical identity without exposing a machine-specific prefix."""
    _, marker, relative = str(value).partition('/SpatialT/')
    if not marker:
        raise ValueError('Unexpected benchmark prediction provenance')
    return 'archived-input://legacy/' + relative


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric_values(record):
    result = {}
    for name in METRICS[:-2]:
        scores = record['scores']
        result[name] = float(scores[name] if name in scores else scores[ALIASES[name]])
    result['CNS'] = float(record['cell_number_skill'])
    result['Overall'] = float(record['group442_total_score'])
    assert all(0 <= result[name] <= 1 for name in METRICS[:-1])
    assert 0 <= result['Overall'] <= 100
    recomputed = .4 * statistics.mean(result[k] for k in ['DES', 'DCS', 'MMDS', 'CSS'])
    recomputed += .4 * statistics.mean(result[k] for k in ['SDDS', 'ODS', 'TSRS', 'NFS'])
    recomputed += .2 * result['CNS']
    assert abs(100 * recomputed - result['Overall']) < 1e-8
    return result


def collect(field_root, benchmark_root, destination):
    field_root, benchmark_root, destination = map(Path, [field_root, benchmark_root, destination])
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from examples.human_embryo import workflow
    destination.mkdir(parents=True, exist_ok=True)
    arm = 'original_scratch_inner42'
    config = workflow.load_run(field_root.parent)
    assert config['arm'] == arm and len(config['pairs']) == 12
    field = {}
    for pair in config['pairs']:
        path = field_root / 'groups' / arm / 'evaluation' / pair['pair_id'] / 'metrics.json'
        record = json.loads(path.read_text())
        assert record['pair_key'] == pair['pair_id']
        assert record['model'] == 'Field_' + arm
        field[pair['pair_id']] = (record, path, pair)
    matched, mappings, audit, provenance = [], [], [], []
    for first_path in sorted((benchmark_root / 'evaluation/stvcr').glob('mapping_*/nine_metrics.json')):
        first = json.loads(first_path.read_text())
        key = first['pair_key']
        if key not in field:
            continue
        frec, fpath, pair = field[key]
        source, target = key.split('__')
        assert source in first['input_sections'] and first['target'] == target
        assert first['spatialt_pair_index'] == pair['pair_index']
        mapping_index, task = first['mapping_index'], first['task']
        common = dict(task=task, mapping_index=mapping_index, pair_index=pair['pair_index'],
                      pair_key=key, field_T1=source, target=target,
                      benchmark_input_1=first['input_sections'][0],
                      benchmark_input_2=first['input_sections'][1],
                      benchmark_target_fraction=first['target_fraction'])
        mappings.append(common)
        for method in METHODS[:-1]:
            path = benchmark_root / 'evaluation' / method / first_path.parent.name / 'nine_metrics.json'
            record = json.loads(path.read_text())
            assert record['method'] == method and record['pair_key'] == key
            assert record['input_sections'] == first['input_sections']
            assert record['task'] == task and record['target'] == target
            assert record['target_fraction'] == first['target_fraction']
            refs = frec['reference_provenance']
            checks = {
                'same_protocol': record['protocol_version'] == frec['protocol_version'],
                'same_truth_reference': record['truth_reference_sha256'] == refs['truth_reference_sha256'],
                'same_nfs_reference': record['nfs_reference_sha256'] == refs['nfs_reference_sha256'],
                'same_sampling_seed': record['prediction_sampling_seed'] == frec['prediction_sampling_seed'],
                'same_CNS_target_count': record['n_target_total'] == frec['n_target_total'],
                'same_evaluation_gene_count': record['n_evaluation_genes'] == frec['n_genes'],
                'benchmark_contains_Field_T1': source in record['input_sections'],
                'target_not_fitted': not record['target_used_for_fitting'] and not record['posthoc_target_shape_fitting'],
            }
            assert all(checks.values()), (mapping_index, method, checks)
            audit.append(dict(method=method, mapping_index=mapping_index, pair_key=key, **checks))
            matched.append(dict(method=method, **common, **metric_values(record),
                                n_prediction=record['n_prediction_total'], n_target_CNS=record['n_target_total']))
            provenance.append(dict(method=method, mapping_index=mapping_index, pair_key=key,
                                   metrics_path=str(path), metrics_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   prediction_path=archived_prediction(record['native_prediction'])))
        matched.append(dict(method='field', **common, **metric_values(frec),
                            n_prediction=frec['n_prediction_total'], n_target_CNS=frec['n_target_total']))
        provenance.append(dict(method='field', mapping_index=mapping_index, pair_key=key,
                               metrics_path=str(fpath), metrics_sha256=hashlib.sha256(fpath.read_bytes()).hexdigest(),
                               prediction_path=pair['prediction_config']['output_path']))
    assert len(mappings) == 17 and len(matched) == 85 and len(audit) == 68
    assert {m['pair_key'] for m in mappings} == set(field)
    task_summary = []
    for task, expected in [('extrapolation', 9), ('interpolation', 8)]:
        subset = [m for m in mappings if m['task'] == task]
        assert len(subset) == expected
        assert len({m['pair_key'] for m in subset}) == expected
        task_summary.append(dict(task=task, matched_mappings=len(subset), unique_Field_pairs=expected,
            unique_targets=len({m['target'] for m in subset}),
            unique_benchmark_input_target_combinations=len({(m['benchmark_input_1'],m['benchmark_input_2'],m['target']) for m in subset})))
    pair_summary = []
    for key, (_, _, pair) in sorted(field.items(), key=lambda item: item[1][2]['pair_index']):
        ms = [m for m in mappings if m['pair_key'] == key]
        pair_summary.append(dict(pair_index=pair['pair_index'], pair_key=key,
            source=key.split('__')[0], target=key.split('__')[1],
            interpolation=any(m['task'] == 'interpolation' for m in ms),
            extrapolation=any(m['task'] == 'extrapolation' for m in ms),
            mapping_indices=';'.join(str(m['mapping_index']) for m in ms)))
    summaries = []
    for task in ['extrapolation', 'interpolation']:
        for method in METHODS:
            subset = [row for row in matched if row['task'] == task and row['method'] == method]
            for metric in METRICS:
                values = [row[metric] for row in subset]
                summaries.append(dict(task=task, method=method, metric=metric, n=len(values),
                    mean=statistics.mean(values), sd=statistics.stdev(values), median=statistics.median(values)))
    for name, rows in [('matched_per_mapping_scores',matched),('common_mappings',mappings),
                       ('common_test_pairs',pair_summary),('task_coverage',task_summary),
                       ('protocol_audit',audit),('task_mean_sd',summaries),('score_provenance',provenance)]:
        write_csv(destination / f'{name}.csv', rows)
    all12 = [dict(pair_key=key, **metric_values(record)) for key,(record,_,_) in field.items()]
    write_csv(destination / 'Field_original_scratch_unique_test12.csv', all12)
    report = dict(status='PASS', field_arm=arm, common_test_pairs=len(pair_summary),
        mappings=17, benchmark_metric_files_verified=68, compared_rows=85,
        tasks=task_summary, all_12_original_scratch_mean=statistics.mean(r['Overall'] for r in all12),
        score_policy='Reuse validated native metric JSON; Overall kept on 0-100 scale in tables.',
        display_policy='Plot Overall / 100 only for shared 0-1 axis; rename MMD/SDD/TSR to MMDS/SDDS/TSRS.',
        conditions='Field uses one T1; each two-input benchmark includes that exact T1 and predicts identical T2.',
        dependency_notes=['5 Field pairs occur once in each task panel.',
            'Extrapolation mappings 3 and 4 share a benchmark prediction but use different Field T1 and frozen evaluation references.',
            'Some slices are reused; no independent-replicate significance tests.'])
    (destination / 'AUDIT.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--field-root', required=True)
    parser.add_argument('--benchmark-root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.field_root, args.benchmark_root, args.output), indent=2))
