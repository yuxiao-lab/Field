"""Extract small, verifiable plotting tables from a configured saved liver run."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA


def strings(values):
    return np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in values])


def column(group, key):
    value = group[key]
    if isinstance(value, h5py.Group):
        codes = value['codes'][:]
        categories = strings(value['categories'][:])
        return np.where(codes >= 0, categories[np.maximum(codes, 0)], 'NA')
    values = value[:]
    return strings(values) if values.dtype.kind in 'OSU' else values


def spatial_table(path, fields=()):
    with h5py.File(path, 'r') as f:
        xy = f['obsm/spatial'][:]
        frame = pd.DataFrame({'cell_id': column(f['obs'], '_index'), 'x': xy[:, 0], 'y': xy[:, 1]})
        for field in fields:
            frame[field] = column(f['obs'], field)
    return frame


def marker_table(path, genes):
    frame = spatial_table(path)
    with h5py.File(path, 'r') as f:
        names = strings(f['var/_index'][:])
        indices = [list(names).index(gene) for gene in genes]
        node = f['X']
        if isinstance(node, h5py.Group):
            values = sparse.csr_matrix((node['data'][:], node['indices'][:], node['indptr'][:]), shape=tuple(node.attrs['shape']))
            extracted = values[:, indices].toarray()
        else:
            extracted = np.column_stack([node[:, index] for index in indices])
        for gene, values in zip(genes, extracted.T):
            frame[gene] = values
    return frame


def extract(config, output):
    config = json.loads(Path(config).read_text())
    run = Path(config['run_root'])
    roi = Path(config['roi_root'])
    whole = Path(config['whole_sections_root'])
    model = run / 'transfer_inner6'
    arm_name = 'transfer_internal_val_6train2val_H3_50'
    arm = run / 'arms' / arm_name
    pair = 'CS14-15_E2S8__CS17_E1S8'
    source, target = pair.split('__')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    provenance = []

    def record(path, role):
        path = Path(path)
        stat = path.stat()
        provenance.append({'role': role, 'basename': path.name, 'bytes': stat.st_size})

    def save(frame, name):
        frame.to_csv(output / f'{name}.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})

    pairs = pd.read_csv(model / 'pair_manifest.csv')
    save(pairs[['pair_id', 'source_sample', 'target_sample', 'split']], 'pair_split')
    units = pd.read_csv(model / 'unit_manifest.csv')
    save(units[['pair_id', 'unit_id', 'grid', 'unit_level', 'cluster_id', 'n_T1', 'n_T2', 'split']], 'unit_manifest')
    qc = pd.read_csv(roi / 'pairs' / pair / 'ICPC/qc/pre_iteration_qc_summary.csv')
    save(qc, 'qc_counts')
    manifest = pd.read_csv(model / 'views/fm_input_manifest.csv')
    selected = manifest[manifest.pair_id == pair]
    identity = {}
    for section, endpoint in [(source, 'T1'), (target, 'T2')]:
        row = pairs[pairs.pair_id == pair].iloc[0]
        label_path = Path(row[f'{endpoint}_h5ad'])
        labels = spatial_table(label_path, ['celltype', 'final_cluster', 'manual_training_label', 'single_unit_train_eligible'])
        identity[endpoint] = labels
        save(labels, f'{endpoint}_clusters')
        full_path = whole / f'{section}_oriented.h5ad'
        full = spatial_table(full_path, ['celltype'])
        roi_path = roi / 'inputs' / f'{section}.liver_context.h5ad'
        roi_cells = spatial_table(roi_path, ['is_liver_core'])
        full['selected_roi'] = full.cell_id.isin(roi_cells.cell_id)
        save(full, f'{endpoint}_whole')
        save(roi_cells, f'{endpoint}_roi')
        record(full_path, f'{endpoint}_whole_approved_orientation')
        record(roi_path, f'{endpoint}_main_component_roi350')
        record(label_path, f'{endpoint}_icpc_labels')

    chosen = [
        selected[selected.grid == 'single'].sort_values('n_T1').iloc[1],
        selected[selected.grid == 'grid4'].iloc[0],
        selected[selected.grid == 'whole'].iloc[0],
    ]
    for unit_type, row in zip(['single', 'grid4', 'whole'], chosen):
        with np.load(row.membership_file, allow_pickle=False) as z:
            for endpoint, key in [('T1', 'source_obs_names'), ('T2', 'target_obs_names')]:
                data = identity[endpoint].copy()
                data['selected'] = data.cell_id.isin(strings(z[key]))
                data['unit_id'] = row.unit_id
                save(data, f'{endpoint}_unit_{unit_type}')
        record(row.membership_file, f'unit_membership_{unit_type}')

    embeddings = []
    labels = []
    caches = {}
    for endpoint, key in [('T1', 'source_cache_file'), ('T2', 'target_cache_file')]:
        path = selected.iloc[0][key]
        with np.load(path, allow_pickle=False) as z:
            caches[endpoint] = {'spatial': z['spatial'], 'cell_id': strings(z['obs_names']), 'cluster': strings(z['cluster'])}
            embeddings.append(z['embedding'])
            labels.extend([endpoint] * len(z['embedding']))
            assert np.array_equal(caches[endpoint]['cell_id'], identity[endpoint].cell_id.values)
        record(path, f'{endpoint}_actual_nicheformer_cache')
    pca = PCA(n_components=2, svd_solver='full')
    projected = pca.fit_transform(np.vstack(embeddings))
    save(pd.DataFrame({'PC1': projected[:, 0], 'PC2': projected[:, 1], 'endpoint': labels, 'cluster': np.concatenate([caches['T1']['cluster'], caches['T2']['cluster']])}), 'embedding_pca')

    transport_row = selected[selected.unit_id.str.endswith('single::iter00_c2')].iloc[0]
    with np.load(transport_row.pair_file, allow_pickle=False) as z:
        rows = pd.DataFrame({'source_index': z['source_obs_index'], 'target_index': z['target_obs_index']})
        edges = rows.value_counts().rename('sample_count').reset_index().sort_values(['sample_count', 'source_index', 'target_index'], ascending=[False, True, True]).head(40)
        for endpoint, prefix in [('T1', 'source'), ('T2', 'target')]:
            indices = z[f'{prefix}_member_index']
            xy = caches[endpoint]['spatial'][indices]
            save(pd.DataFrame({'cache_index': indices, 'x': xy[:, 0], 'y': xy[:, 1], 'transport_mass': z[f'{prefix}_transport_mass']}), f'{endpoint}_transport_members')
            xy_edges = caches[endpoint]['spatial'][edges[f'{prefix}_index'].values]
            edges[f'{prefix}_x'], edges[f'{prefix}_y'] = xy_edges.T
        save(edges, 'transport_edges')
        total_mass = float(z['transport_mass'])
        n_sampled_edges = len(z['source_obs_index'])
    record(transport_row.pair_file, 'actual_sampled_transport')

    for path, name in [
        (model / 'fm/metrics/final_metrics.csv', 'fm_history'),
        (model / 'decoder/decoder_train_log.csv', 'decoder_history'),
        (arm / 'h3/loss_history.csv', 'endpoint_history'),
    ]:
        save(pd.read_csv(path), name)
        record(path, name)

    test_order = ['CS14-15_E2S10__CS17_E1S6', 'CS14-15_E2S3__CS17_E1S3']
    genes = ['ALB', 'AFP']
    for index, test_pair in enumerate(test_order):
        t1, t2 = test_pair.split('__')
        for name, path in [
            ('source', run / 'independent_test/sections' / f'{t1}.qc.h5ad'),
            ('observed', run / 'independent_test/sections' / f'{t2}.qc.h5ad'),
            ('predicted', arm / 'predictions/h3' / test_pair / 'prediction.h5ad'),
        ]:
            save(marker_table(path, genes), f'test{index}_{name}')
            record(path, f'test{index}_{name}_log1p_CP10K')
    scores = pd.read_csv(run / 'summary/sixarms_base_and_H3/per_test.csv')
    scores = scores[scores.arm == arm_name].rename(columns={'MMD': 'MMDS', 'SDD': 'SDDS', 'TSR': 'TSRS'})
    keep = ['phase', 'pair_key', 'FM_epoch', 'decoder_epoch', 'H3_epoch', 'DES', 'DCS', 'MMDS', 'CSS', 'SDDS', 'ODS', 'TSRS', 'NFS', 'CNS', 'Total', 'n_prediction', 'n_target_CNS', 'n_source_QC', 'n_genes']
    scores = scores[keep].rename(columns={'H3_epoch': 'endpoint_epoch'})
    scores.phase = scores.phase.replace({'h3': 'endpoint_finetuning'})
    save(scores, 'nine_metrics')
    metadata = {
        'example': 'CS14-15 to CS17 liver and context; mouse pretrained transfer; internal validation',
        'evidence': 'Saved completed experiment outputs; visualization extraction only, not a new fit or prediction.',
        'train_pairs': 6, 'validation_pairs': 2, 'test_pairs': 2,
        'train_units': 59, 'validation_units': 16, 'fm_validation_nonwhole_units': 14,
        'selected_epochs': {'fm': 50, 'decoder': 25, 'endpoint_finetuning': 50},
        'epoch_selection': {'fm': 'minimum pair-balanced internal-validation gene displacement MSE (val_gene)', 'decoder': 'minimum internal-validation cellwise Huber loss (val_cell)', 'endpoint_finetuning': 'fixed 50; validation monitoring only'},
        'representative_train_pair': pair, 'independent_test_pairs': test_order,
        'gene_panel_size': 41902, 'marker_genes': genes,
        'pca_explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
        'transport': {'unit_id': transport_row.unit_id, 'sampled_edges': n_sampled_edges, 'shown_edges': len(edges), 'selection': '40 most frequent unique pairs from saved transport draws', 'transport_mass': total_mass},
        'unit_population': 'Frozen saved label1-only memberships, grids 2 to 6, deduplicated. Current Field defaults retain label2 in composite/whole units; rebuilding them defines a new experiment.',
        'spatial_qc': 'Main-component liver ROI selection is shown. No separate post-ICPC spatial-component cleanup output is asserted for this saved run.',
        'test_preparation': 'Independent single-section main-liver ROI350, then one cell>=60/gene>=60 pass, then log1p(CP10K). No paired ICPC mask.',
        'coordinates': 'Original approved whole-section coordinates; never centered or scaled separately for ROI display.',
        'notes': ['All available spatial points are shown.', 'PCA is a display-only projection of frozen encoder outputs.', 'Transport lines are sampled correspondences, not lineage tracking.', 'Markers use identical observed/predicted scale per gene across both tests.'],
        'source_files': provenance,
    }
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    export_parameters(run, model, arm, transport_row, output)
    print(json.dumps({'status': 'PASS', 'output': str(output), 'tables': len(list(output.glob('*.csv.gz'))), 'epochs': metadata['selected_epochs']}))


def export_parameters(run, model, arm, transport_row, output):
    """Save current example parameters without server-specific file paths."""
    read = lambda p: json.loads(Path(p).read_text())
    plan = read(model / 'PLAN.json')
    fm = read(model / 'fm/config.json')
    decoder = read(model / 'audit/DECODER_PROTOCOL.json')
    endpoint = read(arm / 'h3/config.json')
    preparation = read(Path(plan['data_cache_parent']) / 'audit/PREPARED.json')
    forecast = read(arm / 'predictions/h3/CS14-15_E2S10__CS17_E1S6/FORECAST_COMPLETE.json')
    transport = read(Path(transport_row.pair_file).with_suffix('.json'))
    fm_keys = ['epochs', 'batch_size', 'pairs_per_unit', 'learning_rate', 'weight_decay', 'grad_clip', 'seed', 'amp_dtype', 'lambda_spatial', 'lambda_gene', 'lambda_gene_cluster_mean', 'lambda_growth', 'lambda_cluster_center', 'lambda_cluster_cov', 'gene_loss', 'spatial_loss', 'smooth_l1_beta', 'knn_context_k', 'validation_unit_level', 'disable_early_stopping', 'model_config']
    endpoint_keys = ['epochs', 'learning_rate', 'weight_decay', 'grad_clip', 'seed', 'aux_cells', 'aux_every', 'warmup_epochs', 'endpoint_steps', 'target_gradient_ratios', 'gradient_combine', 'shared_stage_frozen', 'knn']
    data = {
        'schema': 'field.tutorial.saved_experiment.v1',
        'purpose': 'Parameters and selection from saved real results, not a ready-to-run training config.',
        'mode': 'mouse_pretrained_transfer_internal_validation',
        'split': {k: plan[k] for k in ['training_pairs', 'validation_pairs', 'test_pairs']},
        'units': {'train': 59, 'validation': 16, 'fm_validation_nonwhole': 14, 'saved_grids': [2, 3, 4, 5, 6], 'saved_population': 'label1-only, including composite and whole memberships; reused exactly for these results'},
        'roi': {'tissue': 'Liver', 'margin': 350, 'main_component_radius_factor': 1.5, 'keep_connected_roi': True, 'reference_frame': 'approved whole section; no ROI normalization'},
        'qc': {'min_genes_per_cell': 60, 'min_cells_per_gene': 60, 'passes': 'cell then gene once'},
        'icpc': {'resolution': .2, 'seed': 42, 'quality_cutoff': .01, 'distance_quantile': .99, 'step1_match_stop_ratio': .1, 'min_remaining_cells_stop': 200},
        'encoder': {'frozen': True, 'species': 'human', 'latent_dimension': 512, 'normalization': 'frozen mouse parent', 'technology_mean_fit_sections': preparation['technology_mean_fit_sections'], 'gene_panel_fit_sections': preparation['gene_panel_fit_sections'], 'validation_used_for_statistics': False, 'test_used_for_statistics': False, 'gene_panel_size': 41902, 'technology_mean_sha256': preparation['new_technology_mean_sha256']},
        'transport_nonwhole': transport['OT_parameters'],
        'transport_whole': {'method': 'sparse unbalanced OT', 'gene_weight': .3, 'pairs_per_unit': 32768},
        'fm': {k: fm[k] for k in fm_keys},
        'decoder': {'epochs': 100, 'selected_epoch': 25, 'selection': 'minimum val_cell (Huber), not val_total', 'learning_rate': .0001, 'cells_per_slice': decoder['cells_per_slice'], 'slices_per_batch': decoder['slices_per_batch'], 'loss_weights': decoder['loss_weights'], 'initialization': decoder['initialization'], 'body_frozen': decoder['body_frozen'], 'learning_rate_policy': decoder['learning_rate_policy'], 'output_genes': 41902},
        'endpoint_finetuning': {k: endpoint[k] for k in endpoint_keys},
        'selection': {'fm': {'epoch': 50, 'criterion': 'pair-balanced validation gene displacement MSE', 'column': 'val_gene'}, 'decoder': {'epoch': 25, 'criterion': 'cellwise validation Huber loss', 'column': 'val_cell'}, 'endpoint_finetuning': {'epoch': 50, 'criterion': 'fixed; validation only monitors'}},
        'inference': {'conditioning_t1': 0., 'conditioning_t2': 1., 'source_stage_id': 0, 'target_stage_id': 1, 'time_unit': 'ordinal stage time, not days', 'geometry_policy': 'source_frame_affine', 'scale_ratio': forecast['stage_scale_ratio'], 'scale_fit_pairs': forecast['stage_scale_fit_training_pairs'], 'steps': forecast['rollout_steps'], 'rollout_batch_size': forecast['rollout_batch_size'], 'decoder_batch_size': forecast['decoder_batch_size'], 'flow_precision': forecast['flow_precision'], 'decoder_precision': forecast['decoder_precision'], 'deoverlap_alpha': forecast['deoverlap_alpha'], 'expression_affine': False, 'source_only': True},
        'artifact_hashes': {'fm_selected': endpoint['baseline_sha256'], 'endpoint_selected': forecast['flow_sha256'], 'decoder_selected': forecast['decoder_sha256'], 'normalization': forecast['normalization_sha256']},
    }
    (output / 'experiment_parameters.json').write_text(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', default=str(Path(__file__).with_name('source_data')))
    args = parser.parse_args()
    extract(args.config, args.output)
