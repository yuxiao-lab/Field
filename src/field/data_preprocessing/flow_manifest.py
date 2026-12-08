"""Bridge reviewed units and immutable encoder resources to FM supervision."""
from pathlib import Path
import json
import shutil
import tempfile
import warnings
import numpy as np
import pandas as pd
from .manifests import validate_pair_manifest, inherit_unit_splits, audit_slice_split_overlap
from ..common.features import slice_center_rms_spatial
from ..common.io import sha256, dump_json, cache_signature
from ..common.schema import EncodedSlice, Normalization

def _frame(value):
    return pd.read_csv(value, keep_default_na=False, dtype=str) if isinstance(value, (str, Path)) else value.copy()

def _json(value):
    return json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else dict(value)

def _member_rows(names, full_ids, name):
    names = np.asarray(names).astype(str)
    if names.ndim != 1 or not len(names) or len(set(names)) != len(names):
        raise ValueError(f'{name} membership IDs must be nonempty and unique')
    index = pd.Index(full_ids).get_indexer(names)
    if np.any(index < 0):
        raise ValueError(f'{name} unit membership contains IDs missing from its full encoder cache')
    return index.astype(np.int64)

def prepare_flow_manifest(units, pairs, sections, output_dir, *, normalization_path,
                          normalization_metadata, frame_policy='mouse_float32',
                          frames_dir=None, transport_config=None,
                          numerical_failure_policy='skip'):
    """Prepare valid train/val transport caches and audit excluded numerical failures."""
    from ..transport import TransportConfig, compute_unit_transport, save_transport_cache
    from ..transport.dispatch import transport_protocol, unit_seed
    from ..transport.log_ufgw import NumericalConvergenceError
    if numerical_failure_policy not in {'skip', 'raise'}:
        raise ValueError("numerical_failure_policy must be 'skip' or 'raise'")
    if frame_policy not in {'mouse_float32', 'human_fixed_frames', 'global_zscore'}:
        raise ValueError('Unknown spatial frame policy')
    if frame_policy == 'human_fixed_frames' and frames_dir is None:
        raise ValueError('human_fixed_frames requires original whole-section frames_dir')
    if frame_policy != 'human_fixed_frames' and frames_dir is not None:
        raise ValueError('frames_dir is only used with human_fixed_frames')
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    parent = validate_pair_manifest(pairs)
    required = {'split', 'T1_stage', 'T2_stage'}
    if not required.issubset(parent.columns):
        raise ValueError(f'Pair manifest lacks {sorted(required-set(parent.columns))}')
    table = units.units.copy() if hasattr(units, 'memberships') else _frame(units)
    table = inherit_unit_splits(table, parent)
    required = {'unit_id', 'pair_id', 'unit_level', 'n_T1', 'n_T2'}
    if not required.issubset(table.columns) or table.empty or table.unit_id.duplicated().any():
        raise ValueError('Need a nonempty unique-unit manifest with IDs, levels and cell counts')
    if table.unit_id.isna().any() or any(not str(x).strip() or '\n' in str(x) or '\r' in str(x) for x in table.unit_id):
        raise ValueError('Unit IDs must be nonempty and single-line')
    active = table.loc[table.split.isin(['train', 'val'])]
    if active.empty:
        raise ValueError('No train/val units to prepare')
    section_table = _frame(sections)
    if not {'sample_id', 'cache_file'}.issubset(section_table.columns) or section_table.sample_id.duplicated().any():
        raise ValueError('Section manifest needs unique sample_id and cache_file columns')
    section_table['sample_id'] = section_table.sample_id.astype(str)
    if section_table.sample_id.duplicated().any() or any(not x.strip() or '\n' in x or '\r' in x for x in section_table.sample_id):
        raise ValueError('Section sample IDs must be nonempty, unique and single-line')
    section_rows = section_table.set_index('sample_id')
    missing = (set(parent.source_sample) | set(parent.target_sample)) - set(section_rows.index)
    # Test-only sections need not be embedded to build train/val supervision.
    active_parents = parent.loc[parent.split.isin(['train', 'val'])]
    needed = set(active_parents.source_sample) | set(active_parents.target_sample)
    if missing & needed:
        raise ValueError(f'Missing section encoder caches: {sorted(missing & needed)}')
    normalization_path = Path(normalization_path).resolve(strict=True)
    norm = Normalization.load(normalization_path)
    norm_meta = _json(normalization_metadata)
    if norm_meta.get('fit_split') != 'train' or norm_meta.get('frozen') is not True:
        raise ValueError('Normalization must explicitly record a frozen train-fitted origin')
    with np.load(normalization_path, allow_pickle=False) as z:
        if not {'spatial_mean', 'spatial_std'}.issubset(z.files):
            raise ValueError('Training normalization needs spatial_mean and spatial_std in addition to q_mean/q_std')
        spatial_mean, spatial_std = z['spatial_mean'], z['spatial_std']
    if spatial_mean.shape != (2,) or spatial_std.shape != (2,) or not np.isfinite(spatial_mean).all() or not np.isfinite(spatial_std).all() or (spatial_std <= 0).any():
        raise ValueError('Invalid frozen spatial normalization')
    norm_hash = sha256(normalization_path)
    config = TransportConfig(**transport_config) if isinstance(transport_config, dict) else transport_config
    config = config or TransportConfig()
    # Resolve all paths and identities before writing any result files.
    caches, cache_hashes, encoder_hashes, frame_records, frame_hashes = {}, {}, {}, {}, {}
    for sample in sorted(needed):
        row = section_rows.loc[sample]
        cache_path = Path(row.cache_file).resolve(strict=True)
        metadata_file = row.get('encoder_metadata_file', '')
        metadata_path = Path(metadata_file).resolve(strict=True) if metadata_file else cache_path.with_suffix('.metadata.json')
        if not metadata_path.is_file():
            raise ValueError(f'Encoder provenance sidecar is required: {metadata_path}')
        encoder_meta = _json(metadata_path)
        if encoder_meta.get('target_T2_used') is not False or encoder_meta.get('embedding_dim') != 512 or encoder_meta.get('frozen_model', True) is not True:
            raise ValueError('Encoder cache must record target-independent 512D frozen encoding')
        cache = EncodedSlice.load(cache_path)
        with np.load(cache_path, allow_pickle=False) as z:
            eligibility = {split:z['eligible_'+split] for split in ['train','val'] if 'eligible_'+split in z}
        for split, eligible in eligibility.items():
            if eligible.shape != (len(cache.obs_names),) or eligible.dtype != np.dtype(bool):
                raise ValueError(f'Invalid encoder cache eligible_{split} mask')
        q = norm.transform(cache.embedding)
        cache_hashes[sample] = sha256(cache_path)
        encoder_hashes[sample] = sha256(metadata_path)
        if frame_policy == 'human_fixed_frames':
            frame_path = Path(frames_dir) / (cache_path.stem + '.json')
            frame = _json(frame_path)
            center, rms = np.asarray(frame['center'], dtype=np.float64), float(frame['rms'])
            if center.shape != (2,) or not np.isfinite(center).all() or not np.isfinite(rms) or rms <= 0:
                raise ValueError('Invalid fixed whole-section frame')
            s = ((np.asarray(cache.spatial, dtype=np.float64)-center)/rms).astype(np.float32)
            frame_records[cache_path.stem] = frame
            frame_hashes[sample] = sha256(frame_path)
        elif frame_policy == 'mouse_float32':
            s = slice_center_rms_spatial(cache.spatial)
            frame_hashes[sample] = cache_signature({'policy': frame_policy, 'cache': cache_hashes[sample]})
        else:
            s = ((cache.spatial-spatial_mean)/spatial_std).astype(np.float32)
            frame_hashes[sample] = cache_signature({'policy': frame_policy, 'normalization': norm_hash})
        caches[sample] = dict(path=cache_path, ids=cache.obs_names, spatial=s, q=q, eligibility=eligibility)
    if frame_policy == 'human_fixed_frames' and len(frame_records) != len(needed):
        raise ValueError('Human cache basenames must be unique so fixed frame files cannot collide')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.'+output.name+'-', dir=output.parent))
    try:
        shutil.copy2(normalization_path, temporary/'normalization.npz')
        dump_json(temporary/'normalization.metadata.json', dict(norm_meta, source_path=str(normalization_path), source_sha256=norm_hash))
        parent.to_csv(temporary/'pair_manifest.csv', index=False)
        table.to_csv(temporary/'unit_manifest_with_parent_split.csv', index=False)
        table.loc[table.split.eq('test')].to_csv(temporary/'excluded_test_units.csv', index=False)
        audit_slice_split_overlap(parent).to_csv(temporary/'cross_split_slice_overlap.csv', index=False)
        if frame_records:
            (temporary/'frames').mkdir()
            for stem, frame in frame_records.items():
                dump_json(temporary/'frames'/f'{stem}.json', frame)
        records, exclusions = [], []
        parent_rows = parent.set_index('pair_id')
        for _, unit in active.iterrows():
            pair = parent_rows.loc[str(unit.pair_id)]
            if hasattr(units, 'memberships'):
                membership = units.memberships[str(unit.unit_id)]
                member_identity = cache_signature({key: np.asarray(value).tolist() for key, value in membership.items()})
            else:
                path = Path(unit.membership_file).resolve(strict=True)
                with np.load(path, allow_pickle=False) as z:
                    membership = {key: z[key] for key in z.files}
                member_identity = sha256(path)
            src, dst = caches[pair.source_sample], caches[pair.target_sample]
            i0 = _member_rows(membership['source_obs_names'], src['ids'], 'source')
            i1 = _member_rows(membership['target_obs_names'], dst['ids'], 'target')
            if int(unit.n_T1) != len(i0) or int(unit.n_T2) != len(i1):
                raise ValueError('Unit cell counts differ from its exact member IDs')
            for cache, indices in [(src,i0), (dst,i1)]:
                if str(unit.split) in cache['eligibility'] and not cache['eligibility'][str(unit.split)][indices].all():
                    raise ValueError('Unit membership conflicts with full-cache split eligibility')
            identity = dict(membership=member_identity, normalization=norm_hash,
                source_frame=frame_hashes[pair.source_sample], target_frame=frame_hashes[pair.target_sample],
                eligibility=cache_signature(dict(pair_id=str(unit.pair_id),unit_id=str(unit.unit_id),split=str(unit.split),members=member_identity)),
                encoder=[encoder_hashes[pair.source_sample],encoder_hashes[pair.target_sample]],
                source_embedding=cache_hashes[pair.source_sample],target_embedding=cache_hashes[pair.target_sample])
            try:
                result = compute_unit_transport(src['q'][i0], dst['q'][i1], src['spatial'][i0], dst['spatial'][i1],
                            unit_id=str(unit.unit_id), unit_level=str(unit.unit_level), cluster_id=str(unit.get('cluster_id','')),
                            split=str(unit.split), source_member_index=i0, target_member_index=i1, config=config)
            except NumericalConvergenceError as exc:
                if numerical_failure_policy == 'raise':
                    raise
                exclusions.append(dict(unit_id=str(unit.unit_id), pair_id=str(unit.pair_id),
                    unit_level=str(unit.unit_level), split=str(unit.split),
                    n_T1=len(i0), n_T2=len(i1), reason=exc.reason,
                    error_type=type(exc).__name__, error=str(exc), attempts=exc.attempts,
                    input_identity=identity,
                    protocol=transport_protocol(str(unit.unit_level), unit_seed(str(unit.unit_id), config.seed_base), config)))
                continue
            # Retain names as well as full-cache indices for every sampled pair.
            result.arrays['source_obs_names'] = src['ids'][result.arrays['source_obs_index']]
            result.arrays['target_obs_names'] = dst['ids'][result.arrays['target_obs_index']]
            relative = Path('pairs') / f'unit_{len(records):06d}.npz'
            save_transport_cache(temporary/relative, result, input_identity=identity)
            record = unit.to_dict()
            record.update(pair_file=str(output/relative), source_cache_file=str(src['path']), target_cache_file=str(dst['path']),
                          T1_stage=str(pair.T1_stage), T2_stage=str(pair.T2_stage), n_pairs=len(result.arrays['source_obs_index']),
                          source_sample=str(pair.source_sample), target_sample=str(pair.target_sample),
                          unit_level='whole_slice' if str(unit.unit_level)=='whole' else str(unit.unit_level))
            records.append(record)
        columns = list(dict.fromkeys([*table.columns, 'pair_file', 'source_cache_file', 'target_cache_file',
                                      'T1_stage', 'T2_stage', 'n_pairs', 'source_sample', 'target_sample']))
        accepted = pd.DataFrame(records, columns=columns)
        accepted.to_csv(temporary/'fm_input_manifest.csv', index=False)
        active.loc[active.unit_id.isin(accepted.unit_id)].to_csv(temporary/'eligible_unit_manifest.csv', index=False)
        excluded_columns = ['unit_id', 'pair_id', 'unit_level', 'split', 'n_T1', 'n_T2',
                            'reason', 'error_type', 'error', 'attempts', 'input_identity', 'protocol']
        excluded_table = pd.DataFrame(exclusions, columns=excluded_columns)
        for column in ['attempts', 'input_identity', 'protocol']:
            excluded_table[column] = excluded_table[column].map(lambda value: json.dumps(value, allow_nan=False))
        excluded_table.to_csv(temporary/'excluded_numerical_units.csv', index=False)
        status = 'complete' if records else 'no_usable_units'
        dump_json(temporary/'excluded_numerical_units.json', dict(status=status, policy=numerical_failure_policy,
            n_excluded=len(exclusions), records=exclusions))
        counts = {split: dict(input=int(active.split.eq(split).sum()), kept=int(accepted.split.eq(split).sum()),
                              numerical_excluded=sum(row['split'] == split for row in exclusions))
                  for split in ['train', 'val']}
        missing_splits = [split for split, count in counts.items() if count['input'] and not count['kept']]
        training_ready = bool(counts['train']['kept'] and not missing_splits)
        dataset_kwargs = {'uot_dir': str(output), 'normalization_path': str(output/'normalization.npz'),
                          'spatial_coordinate_mode': 'global_zscore' if frame_policy=='global_zscore' else 'slice_center_rms'}
        if frame_records:
            dataset_kwargs['frames_dir'] = str(output/'frames')
        report = dict(status=status, n_units=len(records), n_units_input=len(active), n_units_kept=len(records),
                      n_units_numerical_excluded=len(exclusions), numerical_failure_policy=numerical_failure_policy,
                      counts_by_split=counts, training_ready=training_ready, missing_splits=missing_splits,
                      n_test_units_excluded=int(table.split.eq('test').sum()),
                      frame_policy=frame_policy, frozen_normalization_sha256=norm_hash,
                      source_cache_sha256=cache_hashes, encoder_metadata_sha256=encoder_hashes,
                      dataset_kwargs=dataset_kwargs, test_transport_used=False,
                      parent_splits_preserved=True, membership_mapping='obs_names to full encoder cache row')
        dump_json(temporary/'COMPLETE.json', report)
        if output.exists():
            raise FileExistsError(output)
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    if exclusions:
        warnings.warn(f'Excluded {len(exclusions)} numerical OT failures; audit: {output / "excluded_numerical_units.json"}',
                      UserWarning, stacklevel=2)
    return report
