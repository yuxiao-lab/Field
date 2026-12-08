"""Build tutorial outputs from raw sections using the public Field APIs."""
from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd
from scipy import sparse


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False,
                               default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x)) + '\n')
    return path


def _new_directory(path):
    path = Path(path).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def _table(value):
    return pd.read_csv(value, keep_default_na=False) if isinstance(value, (str, Path)) else value.copy()


def read_input_pairs(path, path_base):
    """Resolve original section paths and validate the fixed pair-level split."""
    from field.data_preprocessing import validate_pair_manifest, audit_slice_split_overlap
    pairs = _table(path)
    required = {'source_h5ad', 'target_h5ad', 'source_stage', 'target_stage', 'split'}
    if not required <= set(pairs):
        raise ValueError(f'Input pairs lack {sorted(required - set(pairs))}')
    for side in ('source', 'target'):
        pairs[side + '_h5ad'] = [str((Path(path_base) / p).resolve(strict=True))
                                for p in pairs[side + '_h5ad']]
    pairs['T1_stage'], pairs['T2_stage'] = pairs.source_stage, pairs.target_stage
    pairs['transition'] = pairs.source_stage.astype(str) + '__' + pairs.target_stage.astype(str)
    pairs = validate_pair_manifest(pairs, require_one_to_one=True)
    if not pairs.pair_id.eq(pairs.source_sample + '__' + pairs.target_sample).all():
        raise ValueError('Pair IDs must use source_sample__target_sample for endpoint resources')
    if not audit_slice_split_overlap(pairs).empty:
        raise ValueError('A physical section occurs in more than one split')
    return pairs


def _section_inputs(pairs):
    records = []
    for row in _table(pairs).itertuples(index=False):
        for side in ('source', 'target'):
            records.append(dict(section=getattr(row, side + '_sample'),
                                h5ad=getattr(row, side + '_h5ad'),
                                stage=getattr(row, side + '_stage'), split=row.split))
    result = pd.DataFrame(records)
    if (result.groupby('section')[['h5ad', 'stage', 'split']].nunique() > 1).any().any():
        raise ValueError('Repeated sections disagree on path, stage or split')
    return result.drop_duplicates('section').sort_values('section').reset_index(drop=True)


def prepare_sections(pairs, orientation_json, output, *, roi=None, qc=None):
    """Write oriented sections, original whole-section frames and independent one-pass QC copies."""
    import anndata as ad
    from field.data_preprocessing import apply_spatial_transform, select_tissue_roi, filter_source
    output = _new_directory(output)
    frames = output / 'frames'
    frames.mkdir()
    orientation = json.loads(Path(orientation_json).read_text())
    qc = dict(qc or {'min_genes': 60, 'min_cells': 60})
    rows = []
    for row in _section_inputs(pairs).itertuples(index=False):
        data = ad.read_h5ad(row.h5ad)
        transform = orientation[row.section]
        origin = np.asarray(transform['origin'], np.float64)
        rotation = np.asarray(transform['row_transform'], np.float64)
        matrix = np.eye(3)
        matrix[:2, :2] = rotation.T
        matrix[:2, 2] = -origin @ rotation
        data = apply_spatial_transform(data, matrix, output_key='spatial_oriented', copy=False)
        data.obsm['spatial_native'] = np.array(data.obsm['spatial'], copy=True)
        data.obsm['spatial'] = np.asarray(data.obsm.pop('spatial_oriented'), np.float64)
        xy = data.obsm['spatial']
        center = xy.mean(axis=0)
        rms = float(np.sqrt(np.mean(np.sum((xy - center) ** 2, axis=1))))
        if not np.isfinite(rms) or rms <= 0:
            raise ValueError(f'{row.section}: invalid whole-section radius')
        frame = _json(frames / (row.section + '.json'), dict(
            center=center, rms=rms, n_whole_points=len(xy), raw_source=row.h5ad,
            coordinate_version='recorded_input_orientation', ROI_rescaled=False))
        if roi is not None:
            options = dict(roi)
            if 'component_selection' in options:
                options['component'] = options.pop('component_selection')
            selected = select_tissue_roi(data, **options)
            data = data[selected.roi_mask].copy()
            _json(output / (row.section + '.roi.json'), selected.metadata)
        original = output / (row.section + '.oriented.h5ad')
        data.write_h5ad(original, compression='gzip')
        del data
        qc_path = filter_source(original, output / (row.section + '.qc.h5ad'), **qc)
        rows.append(dict(section=row.section, stage=row.stage, split=row.split,
                         raw_h5ad=row.h5ad, h5ad=str(original), qc_h5ad=str(qc_path), frame=str(frame)))
    sections = pd.DataFrame(rows)
    sections.to_csv(output / 'sections.csv', index=False)
    return sections


def preprocess_pairs(pairs, sections, output, *, icpc_options, cleanup_options=None, cluster_key='final_label'):
    """Run paired ICPC and spatial cleanup, then export review packets and an unfilled decision table."""
    import anndata as ad
    from field.data_preprocessing import run_icpc, clean_spatial_components, prepare_cluster_review
    output = _new_directory(output)
    lookup = _table(sections).set_index('section')
    records, decisions = [], []
    for row in _table(pairs).query("split in ['train', 'val']").itertuples(index=False):
        folder = output / row.pair_id
        folder.mkdir()
        inputs = {name: lookup.loc[name, 'h5ad'] for name in (row.source_sample, row.target_sample)}
        result = run_icpc(inputs, folder / 'icpc', **icpc_options)
        clean_paths = []
        for side, sample in (('source', row.source_sample), ('target', row.target_sample)):
            data = ad.read_h5ad(result['final_h5ad_paths'][sample])
            cleaned, audit = clean_spatial_components(data, cluster_key=cluster_key,
                                                     **dict(cleanup_options or {}))
            clean_path = folder / (side + '.spatial_qc.h5ad')
            cleaned.write_h5ad(clean_path, compression='gzip')
            audit.to_csv(folder / (side + '.components.csv'), index=False)
            clean_paths.append(str(clean_path))
        manifest = prepare_cluster_review(*clean_paths, folder / 'review',
                                          pair_id=row.pair_id, cluster_key=cluster_key)
        record = row._asdict()
        record.update(T1_h5ad=clean_paths[0], T2_h5ad=clean_paths[1], review_manifest=str(manifest))
        records.append(record)
        packets = json.loads(Path(manifest).read_text())
        for cluster in packets['labels']:
            decisions.append(dict(pair_id=row.pair_id, cluster_id=cluster, training_label='', reviewer=''))
    reviews = pd.DataFrame(records)
    reviews.to_csv(output / 'review_table.csv', index=False)
    pd.DataFrame(decisions).to_csv(output / 'label_decisions.csv', index=False)
    return reviews


def apply_manual_review(reviews, decisions_csv, output, *, cluster_key='final_label'):
    """Apply complete explicit human label decisions to new copies without dropping label2 cells."""
    import anndata as ad
    from field.common.io import sha256
    reviews = _table(reviews)
    # Fixed tutorial decisions carry a portable fingerprint of their ICPC inputs.
    if isinstance(decisions_csv, (str, Path)):
        receipt_path = Path(decisions_csv).with_suffix('.manifest.json')
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text())
            if receipt.get('schema_version') != 1 or receipt.get('kind') != 'fixed-example-review-decisions':
                raise ValueError('Unsupported fixed review decisions manifest')
            if sha256(decisions_csv) != receipt['decision_csv_sha256']:
                raise ValueError('Supplied review decision table differs from its manifest')
            if set(reviews.pair_id) != set(receipt['pairs']):
                raise ValueError('Supplied review decisions belong to different pairs')
            for row in reviews.itertuples(index=False):
                current = json.loads(Path(row.review_manifest).read_text())
                expected = receipt['pairs'][row.pair_id]
                if any(current.get(key) != value for key, value in expected.items()):
                    raise ValueError('ICPC clusters differ from the fixed example; review the new cluster images')
    decisions = _table(decisions_csv)
    required = {'pair_id', 'cluster_id', 'training_label', 'reviewer'}
    if not required <= set(decisions) or decisions.duplicated(['pair_id', 'cluster_id']).any():
        raise ValueError('Decisions require one row per pair/cluster, a label and reviewer')
    if not decisions.training_label.isin(['label1', 'label2']).all() or decisions.reviewer.str.strip().eq('').any():
        raise ValueError('Review every cluster image and fill training_label and reviewer before continuing')
    expected = set()
    for row in reviews.itertuples(index=False):
        manifest = json.loads(Path(row.review_manifest).read_text())
        if manifest['pair_id'] != row.pair_id:
            raise ValueError('Review packet and pair identities differ')
        for side, field in (('source', 'T1_h5ad'), ('target', 'T2_h5ad')):
            path = Path(getattr(row, field)).resolve()
            stat = path.stat()
            if (path != Path(manifest[side]).resolve()
                    or stat.st_size != manifest[side + '_bytes']
                    or stat.st_mtime_ns != manifest[side + '_mtime_ns']):
                raise ValueError('Review input changed; generate new packets before applying decisions')
        for packet in manifest['packets']:
            image = Path(row.review_manifest).parent / packet['image']
            if sha256(image) != packet['image_sha256']:
                raise ValueError('Review image changed since packet preparation')
        expected.update((row.pair_id, cluster) for cluster in manifest['labels'])
    supplied = set(zip(decisions.pair_id, decisions.cluster_id))
    if supplied != expected:
        raise ValueError('Decisions must cover exactly the current review packets')
    output = _new_directory(output)
    records = []
    for row in reviews.itertuples(index=False):
        choices = decisions.loc[decisions.pair_id.eq(row.pair_id)].set_index('cluster_id').training_label
        item = row._asdict()
        folder = output / row.pair_id
        folder.mkdir()
        for field in ('T1_h5ad', 'T2_h5ad'):
            data = ad.read_h5ad(item[field])
            stable = data.obs.three_sample_filter_status.astype(str).eq('stable')
            labels = data.obs[cluster_key].astype(str)
            eligible = stable & labels.map(choices).eq('label1')
            data.obs['manual_training_label'] = pd.Categorical(
                np.where(eligible, 'label1', 'label2'), categories=['label1', 'label2'])
            data.obs['single_unit_train_eligible'] = eligible.to_numpy(bool)
            data.uns['tutorial_manual_review'] = dict(
                decisions_sha256=sha256(decisions_csv), pair_id=row.pair_id,
                reviewers=sorted(set(decisions.loc[decisions.pair_id.eq(row.pair_id), 'reviewer'])),
                cells_removed=False)
            destination = folder / (field + '.reviewed.h5ad')
            data.write_h5ad(destination, compression='gzip')
            item[field] = str(destination)
        records.append(item)
    result = pd.DataFrame(records)
    result.to_csv(output / 'reviewed_pairs.csv', index=False)
    return result


def build_units(pairs, output, *, grid_sizes=(6, 5, 4), **options):
    """Export current Field single, grid and whole units with their inherited pair splits."""
    from field.data_preprocessing import build_training_units, validate_training_units, inherit_unit_splits
    output = _new_directory(output)
    pairs = _table(pairs)
    tables = []
    for row in pairs.itertuples(index=False):
        result = build_training_units(row.T1_h5ad, row.T2_h5ad, pair_id=row.pair_id,
                                      grid_sizes=tuple(grid_sizes), **options)
        folder = result.write(output / row.pair_id)
        table = validate_training_units(folder).copy()
        table.attrs = {}
        tables.append(table)
    units = inherit_unit_splits(pd.concat(tables, ignore_index=True), pairs)
    units.to_csv(output / 'all_units.csv', index=False)
    return units


def canonical_sections(pairs, sections, output, *, count_layer='counts'):
    """Deduplicate reviewed cell populations while retaining original full-gene counts and library sizes."""
    import anndata as ad
    pairs, sections = _table(pairs), _table(sections)
    output = _new_directory(output)
    rows = []
    for section in sections.query("split in ['train', 'val']").itertuples(index=False):
        selected = pairs.loc[pairs.source_sample.eq(section.section) | pairs.target_sample.eq(section.section)]
        if selected.empty:
            continue
        raw = ad.read_h5ad(section.h5ad)
        names = pd.Index(raw.obs_names.astype(str))
        keep = np.zeros(raw.n_obs, bool)
        for row in selected.itertuples(index=False):
            field = 'T1_h5ad' if row.source_sample == section.section else 'T2_h5ad'
            data = ad.read_h5ad(getattr(row, field), backed='r')
            try:
                ids = names.get_indexer(data.obs_names.astype(str))
                if np.any(ids < 0) or len(np.unique(ids)) != len(ids):
                    raise ValueError('Reviewed cells are absent from their original section')
                if not np.allclose(raw.obsm['spatial'][ids], data.obsm['spatial'], rtol=0, atol=1e-7):
                    raise ValueError('ICPC must preserve the selected original coordinate frame')
                columns = raw.var_names.get_indexer(data.var_names)
                if (columns < 0).any():
                    raise ValueError('Reviewed genes are absent from their original section')
                for start in range(0, len(ids), 4096):
                    expected = sparse.csr_matrix(raw.layers[count_layer][ids[start:start + 4096]][:, columns])
                    actual = sparse.csr_matrix(data.layers[count_layer][start:start + 4096])
                    if (expected != actual).nnz:
                        raise ValueError('ICPC counts differ from original raw counts')
                keep[ids] = True
            finally:
                data.file.close()
        canonical = raw[keep].copy()
        library = np.asarray(canonical.layers[count_layer].sum(axis=1)).ravel()
        if not len(library) or np.any(library <= 0):
            raise ValueError('Canonical cells must have positive full-gene count libraries')
        canonical.obs['tutorial_full_library_size'] = library
        path = output / (section.section + '.canonical.h5ad')
        canonical.write_h5ad(path, compression='gzip')
        record = section._asdict()
        record.update(qc_h5ad=str(path), canonical_cells=int(keep.sum()))
        rows.append(record)
    result = pd.DataFrame(rows)
    result.to_csv(output / 'sections.csv', index=False)
    return result


def prepare_encoder_mean(sections, output, encoder_options):
    """Fit the human technology mean from unique complete canonical training sections."""
    import anndata as ad
    from field.encoder import gene_mapping, align_human_counts, fit_technology_mean
    output = _new_directory(output)
    sections = _table(sections)
    selected = sections.loc[sections.split.eq('train')]
    if selected.section.duplicated().any():
        raise ValueError('Technology mean requires unique training sections')
    gene_names = set()
    for row in selected.itertuples(index=False):
        data = ad.read_h5ad(row.qc_h5ad, backed='r')
        gene_names.update(data.var_names.astype(str))
        data.file.close()
    mapping = gene_mapping(sorted(gene_names), **{k: encoder_options[k]
        for k in ('model_dir', 'gtf_path', 'hgnc_path')})
    mapping_by_gene = {record['gene']: record for record in mapping}
    pd.DataFrame(mapping).to_csv(output / 'gene_mapping.csv', index=False)
    def aligned_sections():
        for row in selected.itertuples(index=False):
            data = ad.read_h5ad(row.qc_h5ad)
            records = [mapping_by_gene[str(g)] for g in data.var_names]
            aligned = align_human_counts(data.layers[encoder_options.get('count_layer', 'counts')],
                data.var_names, records, min_cells=encoder_options.get('min_encoder_gene_cells', 60))
            del data
            yield row.section, aligned
    mean, metadata = fit_technology_mean(aligned_sections(), section_splits=dict(zip(sections.section, sections.split)))
    np.save(output / 'technology_mean.npy', mean)
    _json(output / 'technology_mean.json', metadata)
    return dict(technology_mean=str(output / 'technology_mean.npy'),
                technology_mean_metadata=str(output / 'technology_mean.json'))


def encode_sections(sections, output, encoder_options):
    """Generate and validate a new frozen embedding for every development section."""
    import anndata as ad
    from field.encoder import embed_source, validate_source_embedding
    output = _new_directory(output)
    records = []
    for row in _table(sections).query("split in ['train', 'val']").itertuples(index=False):
        path = embed_source(row.qc_h5ad, output / (row.section + '.npz'), **encoder_options)
        data = ad.read_h5ad(row.qc_h5ad, backed='r')
        try:
            validate_source_embedding(data, path)
        finally:
            data.file.close()
        records.append(dict(sample_id=row.section, split=row.split, cache_file=str(path),
                            encoder_metadata_file=str(path.with_suffix('.metadata.json'))))
    result = pd.DataFrame(records)
    result.to_csv(output / 'sections_encoded.csv', index=False)
    return result


def prepare_training_resources(pairs, sections, encoded, output, *, count_layer='counts'):
    """Build decoder and endpoint resources from fresh embeddings and reviewed parent populations."""
    import anndata as ad
    from field.common.io import sha256
    from field.training.cache_io import convert_mmap
    from field.training.reader import SectionReader, load_split
    from field.training import decoder_math
    output = _new_directory(output)
    pairs, sections, encoded = _table(pairs), _table(sections), _table(encoded)
    if not set(pairs.split) <= {'train', 'val'} or sections.section.duplicated().any():
        raise ValueError('Prepared fitting inputs require unique development sections without test pairs')
    expected_sections = _section_inputs(pairs).set_index('section').split
    actual_sections = sections.set_index('section').split
    if not expected_sections.sort_index().equals(actual_sections.sort_index()):
        raise ValueError('Canonical section splits must match the reviewed development pairs')
    cache_dir, eligibility = output / 'data/cache/sections', output / 'data/cache/eligibility'
    cache_dir.mkdir(parents=True)
    eligibility.mkdir(parents=True)
    for name in ('resources', 'decoder', 'frames'):
        (output / name).mkdir()
    sources = encoded.set_index('sample_id')
    section_records, section_indices, support = [], {}, {}
    for row in sections.itertuples(index=False):
        if row.split not in {'train', 'val'}:
            continue
        original = Path(sources.loc[row.section, 'cache_file'])
        metadata = json.loads(original.with_suffix('.metadata.json').read_text())
        if (metadata.get('cache_sha256') != sha256(original)
                or metadata.get('embedding_dim') != 512
                or metadata.get('target_T2_used') is not False
                or metadata.get('frozen_model') is not True):
            raise ValueError('A fresh frozen source embedding with valid provenance is required')
        with np.load(original, allow_pickle=False) as loaded:
            values = {k: loaded[k] for k in loaded.files}
        data = ad.read_h5ad(row.qc_h5ad)
        ids = values['obs_names'] if 'obs_names' in values else values['cell_id']
        if not np.array_equal(ids.astype(str), data.obs_names.astype(str)):
            raise ValueError('Encoder and canonical cell order differ')
        counts = sparse.csr_matrix(data.layers[count_layer])
        libraries = np.asarray(counts.sum(axis=1)).ravel().astype(np.float32)
        genes = np.asarray(data.var_names).astype(str)
        full_ids = pd.Index(ids.astype(str))
        active = np.zeros(len(ids), bool)
        section_indices[row.section] = full_ids
        for pair in pairs.itertuples(index=False):
            for side, field in (('source', 'T1_h5ad'), ('target', 'T2_h5ad')):
                if getattr(pair, side + '_sample') != row.section:
                    continue
                reviewed = ad.read_h5ad(getattr(pair, field), backed='r')
                chosen = full_ids.get_indexer(reviewed.obs_names.astype(str))
                reviewed.file.close()
                if (chosen < 0).any():
                    raise ValueError('Reviewed parent cells absent from canonical encoder input')
                active[chosen] = True
        if not active.all() or (libraries <= 0).any():
            raise ValueError('Canonical cells must equal the complete reviewed parent union')
        values.update(genes=genes, library_size=libraries, eligible=active)
        for split in ('train', 'val', 'test'):
            values['eligible_' + split] = active & (row.split == split)
        path = cache_dir / (row.section + '.npz')
        np.savez(path, **values)
        counts_path = cache_dir / (row.section + '.counts.npz')
        sparse.save_npz(counts_path, counts)
        metadata.update(cache_sha256=sha256(path), original_encoder_cache=str(original),
                        original_encoder_cache_sha256=sha256(original), tutorial_prepared_cache=True)
        _json(path.with_suffix('.metadata.json'), metadata)
        convert_mmap(path, output / 'mmap', 'arrays')
        convert_mmap(counts_path, output / 'mmap', 'csr')
        shutil.copy2(row.frame, output / 'frames' / (row.section + '.json'))
        if row.split == 'train':
            detected = np.asarray((counts[active] > 0).sum(axis=0)).ravel()
            for gene, n in zip(genes, detected):
                support[gene] = support.get(gene, 0) + int(n)
        section_records.append(dict(section=row.section, split=row.split, stage=row.stage,
            h5ad=row.qc_h5ad, raw_h5ad=row.raw_h5ad, n_cells=data.n_obs, n_full_genes=data.n_vars,
            full_library_total=float(libraries.sum(dtype=np.float64)), encoder_cache=str(original),
            encoder_cache_sha256=metadata['original_encoder_cache_sha256']))
    for pair in pairs.itertuples(index=False):
        arrays = {}
        for side, field in (('source', 'T1_h5ad'), ('target', 'T2_h5ad')):
            data = ad.read_h5ad(getattr(pair, field), backed='r')
            indices = section_indices[getattr(pair, side + '_sample')].get_indexer(data.obs_names.astype(str))
            data.file.close()
            if (indices < 0).any():
                raise ValueError('Invalid endpoint parent membership')
            arrays[side + '_obs_index'] = indices.astype(np.int64)
        np.savez(eligibility / (pair.pair_id + '.npz'), **arrays)
    panel = np.asarray(sorted(gene for gene, n in support.items() if n >= 1), dtype=str)
    if not len(panel):
        raise ValueError('No genes detected in training cells')
    np.save(output / 'resources/gene_panel.npy', panel)
    pd.DataFrame({'gene': panel, 'detected_training_cells': [support[g] for g in panel]}).to_csv(
        output / 'resources/gene_panel.csv', index=False)
    _json(output / 'sections.json', section_records)
    plan = dict(decoder_mmap_root=str(output / 'mmap'),
                training_pairs=pairs.loc[pairs.split.eq('train'), 'pair_id'].tolist(),
                validation_pairs=pairs.loc[pairs.split.eq('val'), 'pair_id'].tolist())
    _json(output / 'PLAN.json', plan)
    reader = SectionReader(output, panel)
    training = load_split(output, 'train', panel, decoder_math, reader)
    if training is None:
        raise ValueError('No training expression rows')
    total, second = np.zeros(len(panel), np.float64), np.zeros(len(panel), np.float64)
    for start in range(0, len(training.expression), 512):
        x = np.asarray(training.expression[start:start + 512], np.float32)
        total += x.sum(axis=0, dtype=np.float64)
        second += (x * x).sum(axis=0, dtype=np.float64)
    average = total / len(training.expression)
    mean = average.astype(np.float32)
    std = np.sqrt(np.maximum(second / len(training.expression) - average ** 2, 0) + 1e-4).astype(np.float32)
    np.savez(output / 'decoder/train_gene_statistics.npz', genes=panel, mean=mean, std=std)
    _json(output / 'resources/fitting_provenance.json', dict(
        fit_split='train', frozen=True, fit_sample_ids=[r['section'] for r in section_records if r['split'] == 'train'],
        fit_pair_ids=plan['training_pairs'],
        gene_support_min_cells=1, n_training_cells=len(training.expression),
        expression='full-library CP10K, log1p, float16 roundtrip', variance_regularizer=1e-4,
        population='unique union of complete reviewed parent QC cells; label2 retained'))
    _json(output / 'resources/input_output_manifest.json', dict(
        sections=section_records, reviewed_pairs=pairs[['pair_id', 'split', 'T1_h5ad', 'T2_h5ad']].to_dict('records'),
        gene_panel=str(output / 'resources/gene_panel.npy'),
        decoder_statistics=str(output / 'decoder/train_gene_statistics.npz'),
        mmap_root=str(output / 'mmap'), frames=str(output / 'frames'),
        cache_population='all reviewed parent QC cells', counts='original full-gene raw counts',
        spatial_frame='original whole-section frame before ROI', test_used_for_fitting=False))
    pd.DataFrame([dict(sample_id=r['section'], cache_file=str(cache_dir / (r['section'] + '.npz')),
                       encoder_metadata_file=str(cache_dir / (r['section'] + '.metadata.json')))
                  for r in section_records]).to_csv(output / 'sections_encoded.csv', index=False)
    return output


def prepare_normalization(encoded, sections, output, *, pretrained=None):
    """Use frozen mouse normalization or fit the original streaming moments on training sections only."""
    from field.common.io import sha256
    output = _new_directory(output)
    destination = output / 'normalization.npz'
    if pretrained is not None:
        shutil.copy2(pretrained, destination)
        metadata = dict(fit_split='train', frozen=True, origin='pretrained mouse training',
                        source=str(Path(pretrained).resolve()), source_sha256=sha256(pretrained))
    else:
        sources = _table(encoded).set_index('sample_id')
        train = _table(sections).query("split == 'train'")
        sums = [np.zeros(512), np.zeros(512), np.zeros(2), np.zeros(2)]
        n = 0
        for row in train.itertuples(index=False):
            with np.load(sources.loc[row.section, 'cache_file'], allow_pickle=False) as cache:
                q, s = cache['embedding'].astype(np.float64), cache['spatial'].astype(np.float64)
            sums[0] += q.sum(0)
            sums[1] += np.square(q).sum(0)
            sums[2] += s.sum(0)
            sums[3] += np.square(s).sum(0)
            n += len(q)
        if n == 0 or train.section.duplicated().any():
            raise ValueError('Normalization requires unique nonempty training sections')
        qm, sm = sums[0] / n, sums[2] / n
        qs = np.sqrt(np.maximum(sums[1] / n - qm ** 2, 0)) + 1e-6
        ss = np.sqrt(np.maximum(sums[3] / n - sm ** 2, 0)) + 1e-6
        np.savez(destination, q_mean=qm.astype(np.float32), q_std=qs.astype(np.float32),
                 spatial_mean=sm.astype(np.float32), spatial_std=ss.astype(np.float32))
        metadata = dict(fit_split='train', frozen=True, fit_sample_ids=train.section.tolist(),
                        n_cells=n, std_offset=1e-6, population='unique canonical QC sections')
    metadata_path = _json(output / 'normalization.metadata.json', metadata)
    return destination, metadata_path


def fit_stage_scales(pairs, sections, output_path):
    """Fit each transition scale as the geometric median of training whole-section RMS ratios."""
    lookup = _table(sections).set_index('section')
    transitions = {}
    for row in _table(pairs).query("split == 'train'").itertuples(index=False):
        a = json.loads(Path(lookup.loc[row.source_sample, 'frame']).read_text())
        b = json.loads(Path(lookup.loc[row.target_sample, 'frame']).read_text())
        key = row.T1_stage + '__' + row.T2_stage
        entry = transitions.setdefault(key, dict(log_ratios=[], training_pairs=[]))
        entry['log_ratios'].append(float(np.log(b['rms'] / a['rms'])))
        entry['training_pairs'].append(row.pair_id)
    for entry in transitions.values():
        entry['scale_ratio'] = float(np.exp(np.median(entry.pop('log_ratios'))))
    if not transitions:
        raise ValueError('No training transition for scale fitting')
    path = Path(output_path)
    if path.exists():
        raise FileExistsError(path)
    return _json(path, dict(training_only=True, transitions=transitions))


def prediction_scale(pair, scale_resource):
    """Read a fitted training transition scale without consulting the test target geometry."""
    row = pair.to_dict() if hasattr(pair, 'to_dict') else dict(pair)
    start = row.get('T1_stage', row.get('source_stage'))
    end = row.get('T2_stage', row.get('target_stage'))
    scale = json.loads(Path(scale_resource).read_text())
    if scale.get('training_only') is not True:
        raise ValueError('Prediction scale must record train-only fitting')
    return float(scale['transitions'][start + '__' + end]['scale_ratio'])


def prepare_evaluation_expression(source, output_path, *, count_layer='counts'):
    """Write a full-population log1p(CP10K) copy from original counts for evaluation and expression plots."""
    import anndata as ad
    from field.common.io import sha256
    source, output_path = Path(source).resolve(), Path(output_path).resolve()
    if output_path.exists():
        raise FileExistsError(output_path)
    data = ad.read_h5ad(source)
    counts = sparse.csr_matrix(data.layers[count_layer], dtype=np.float64)
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError('Evaluation expression requires finite nonnegative original counts')
    libraries = np.asarray(counts.sum(axis=1)).ravel()
    scale = np.divide(10000.0, libraries, out=np.zeros_like(libraries), where=libraries > 0)
    values = counts.astype(np.float32)
    values.data *= np.repeat(scale.astype(np.float32), np.diff(values.indptr))
    np.log1p(values.data, out=values.data)
    data.X = values
    data.uns['tutorial_evaluation_expression'] = dict(
        source=str(source), source_sha256=sha256(source), count_layer=count_layer,
        normalization='log1p(CP10K)', library='all original genes before expression QC',
        cells_removed=False, coordinates_changed=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(output_path, compression='gzip')
    return output_path


def bind_transport(prepared, flow_dir, *, endpoint_root):
    """Bind one model's accepted OT manifest to the shared freshly generated expression resources."""
    prepared, flow_dir = Path(prepared).resolve(), Path(flow_dir).resolve()
    output = _new_directory(endpoint_root)
    for name in ('data', 'resources', 'decoder', 'frames', 'sections.json'):
        (output / name).symlink_to(prepared / name, target_is_directory=(prepared / name).is_dir())
    table = pd.read_csv(flow_dir / 'fm_input_manifest.csv', keep_default_na=False)
    if not set(table.split) <= {'train', 'val'}:
        raise ValueError('Endpoint OT manifest cannot contain test pairs')
    plan = json.loads((prepared / 'PLAN.json').read_text())
    for split, key in [('train', 'training_pairs'), ('val', 'validation_pairs')]:
        plan[key] = list(dict.fromkeys(table.loc[table.split.eq(split), 'pair_id']))
    _json(output / 'PLAN.json', plan)
    (output / 'views').mkdir()
    table.to_csv(output / 'views/fm_input_manifest.csv', index=False)
    return output
