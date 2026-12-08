"""Compare frozen human embryo populations with Field's current unit builder."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import h5py
from anndata._io.specs import read_elem
import numpy as np
import pandas as pd

from field.data_preprocessing import (
    validate_pair_manifest, inherit_unit_splits, audit_slice_split_overlap,
    build_training_units, validate_training_units,
)


def digest(ids):
    return hashlib.sha256(('\n'.join(sorted(map(str, ids))) + '\n').encode()).hexdigest()


def section(path):
    with h5py.File(path, 'r') as f:
        obs, xy = read_elem(f['obs']), read_elem(f['obsm']['spatial'])
    return SimpleNamespace(obs=obs, obs_names=obs.index, obsm={'spatial': xy}, filename=str(path))


def key(row):
    return row.T1_cell_ids_sha256, row.T2_cell_ids_sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(root/'pair_manifest.csv', keep_default_na=False)
    units = pd.read_csv(root/'unit_manifest_all.csv', keep_default_na=False)
    before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns)
              for p in [root/'pair_manifest.csv', root/'unit_manifest_all.csv']}
    report = {'status': 'RUNNING', 'root': str(root), 'pairs': len(pairs),
              'historical_units_all': len(units), 'models': {}, 'arm_consistency': {},
              'rebuilding_grids': [6, 5, 4], 'scientific_training_rerun': False}
    arm_list = json.loads((root/'ARMS.json').read_text())['arms']
    fold_rows = []
    frozen_model_units = {}
    model_maps = {}
    old57_summary = []
    for model in ['scratch_fixed46', 'scratch_inner38', 'transfer_fixed46', 'transfer_inner38']:
        modelroot = root/model
        plan = json.loads((modelroot/'PLAN.json').read_text())
        splitkey = 'inner_split' if 'inner' in model else 'fixed_split'
        adapted = pairs.copy()
        adapted['split'] = adapted[splitkey]
        validated = validate_pair_manifest(adapted, require_one_to_one=True)
        overlap = audit_slice_split_overlap(validated)
        assert overlap.empty, (model, 'physical-section split overlap')
        derived = inherit_unit_splits(units, validated)
        active = pd.read_csv(modelroot/'unit_manifest.csv', keep_default_na=False)
        fm = pd.read_csv(modelroot/'views/fm_input_manifest.csv', keep_default_na=False)
        expected = derived.loc[~derived.split.eq('test') & ~derived.unit_id.isin(plan['excluded_single_unit_ids'])]
        common_columns = ['pair_id', 'unit_id', 'split', 'unit_level', 'n_T1', 'n_T2',
                          'T1_cell_ids_sha256', 'T2_cell_ids_sha256', 'membership_file']
        for table in [active, fm]:
            a = expected.set_index('unit_id')[common_columns[0:1]+common_columns[2:]].sort_index()
            b = table.set_index('unit_id')[common_columns[0:1]+common_columns[2:]].sort_index()
            b['unit_level'] = b['unit_level'].replace({'whole_slice': 'whole'})
            if table is fm:
                a['unit_level'] = np.where(a.unit_level.eq('whole'), 'whole', 'cluster')
                b['unit_level'] = np.where(b.unit_level.eq('whole'), 'whole', 'cluster')
            assert a.astype(str).equals(b.astype(str)), (model, 'manifest mismatch')
        for split, plankey in [('train', 'training_pairs'), ('val', 'validation_pairs'), ('test', 'test_pairs')]:
            assert set(validated.loc[validated.split.eq(split), 'pair_id']) == set(plan[plankey])
        selectedarms = [arm for arm in arm_list if Path(arm['model_root']).name == model]
        for arm in selectedarms:
            for split, armkey in [('train', 'train_pairs'), ('val', 'val_pairs'), ('test', 'test_pairs')]:
                assert set(arm[armkey]) == set(validated.loc[validated.split.eq(split), 'pair_id'])
        counts = validated.split.value_counts().to_dict()
        activecounts = active.split.value_counts().to_dict()
        oldroot = Path(json.loads((modelroot/'audit/PREPARED.json').read_text())['old57_model_root'])
        prior_pairs = pd.read_csv(oldroot/'pair_manifest.csv', keep_default_na=False)
        prior_units = pd.read_csv(oldroot/'unit_manifest.csv', keep_default_na=False)
        prior_all_units = pd.read_csv(oldroot.parent/'unit_manifest_all.csv', keep_default_na=False)
        p_old = prior_pairs.set_index('pair_id')
        p_now = validated.set_index('pair_id')
        original_pair_ids = set(p_old.index)
        assert len(original_pair_ids) == 57
        for pair_id in original_pair_ids:
            assert p_old.loc[pair_id, splitkey] == p_now.loc[pair_id, splitkey]
        old_active = active[active.pair_id.isin(original_pair_ids)]
        compare = ['pair_id','unit_id','split','unit_level','n_T1','n_T2',
                   'T1_cell_ids_sha256','T2_cell_ids_sha256','membership_file']
        all_compare = [column for column in compare if column != 'split']
        original_all = units.loc[units.pair_id.isin(original_pair_ids)]
        assert original_all[all_compare].sort_values('unit_id').reset_index(drop=True).astype(str).equals(
            prior_all_units[all_compare].sort_values('unit_id').reset_index(drop=True).astype(str))
        assert old_active[compare].sort_values('unit_id').reset_index(drop=True).astype(str).equals(
            prior_units[compare].sort_values('unit_id').reset_index(drop=True).astype(str)), model
        new = active.loc[~active.pair_id.isin(original_pair_ids)]
        assert len(new) == 248
        assert validated.loc[~validated.pair_id.isin(original_pair_ids), 'transition'].eq('18_to_20').all()
        report['models'][model] = dict(pair_counts=counts, active_unit_counts=activecounts,
            physical_slice_overlap=0, old57_pair_splits_exact=True,
            old57_active_units_exact=len(old_active), added_active_units=len(new),
            old57_all_units_exact=len(original_all),
            added_units_by_split=new.split.value_counts().to_dict(),
            excluded_unit_ids=plan['excluded_single_unit_ids'], fm_manifest_exact=True,
            stage_order=plan['stage_order'], stage_time_map=plan['stage_time_map'],
            normalization_mode=plan['normalization_mode'], selected_arms=[a['name'] for a in selectedarms])
        frozen_model_units[model] = active
        model_maps[model] = fm
        validated.to_csv(out/f'{model}_pairs.csv', index=False)
        active.to_csv(out/f'{model}_units.csv', index=False)
        for transition, group in validated.groupby('transition'):
            fold_rows.append(dict(model=model, transition=transition, n_pairs=len(group),
                                  **{s: int(group.split.eq(s).sum()) for s in ['train','val','test']}))
        old57_summary.append(dict(model=model, old57_pairs=57, old57_units=len(old_active),
                                  new_pairs=6, new_development_pairs=5, new_test_pairs=1,
                                  new_units=len(new), original_pairs_and_units_exact=True))
    for fold in ['fixed46', 'inner38']:
        left = frozen_model_units['scratch_'+fold]
        right = frozen_model_units['transfer_'+fold]
        cols = ['pair_id','unit_id','split','n_T1','n_T2','T1_cell_ids_sha256','T2_cell_ids_sha256']
        assert left[cols].sort_values('unit_id').reset_index(drop=True).equals(
            right[cols].sort_values('unit_id').reset_index(drop=True))
        report['arm_consistency'][fold] = 'scratch/transfer unit IDs, member hashes, counts and splits exact'
    pd.DataFrame(fold_rows).to_csv(out/'split_counts_by_transition.csv', index=False)
    pd.DataFrame(old57_summary).to_csv(out/'old57_incremental_comparison.csv', index=False)
    report['excluded_single_units'] = sorted(set().union(*[
        set(v['excluded_unit_ids']) for v in report['models'].values()]))
    records, rebuilt_rows, pairrecords, validation_records = [], [], [], []
    actual_memberships = {}
    for i, pair in enumerate(pairs.itertuples(index=False), 1):
        started = time.monotonic()
        old = units.loc[units.pair_id.eq(pair.pair_id)]
        sources = [section(pair.T1_h5ad), section(pair.T2_h5ad)]
        for path in [Path(pair.T1_h5ad), Path(pair.T2_h5ad)]:
            before[str(path)] = (path.stat().st_size, path.stat().st_mtime_ns)
        oldkeys = set()
        stored = {}
        for row in old.itertuples(index=False):
            with np.load(row.membership_file, allow_pickle=False) as z:
                membership = {name: z[name] for name in z.files}
            for side, data, n, h in zip(['source','target'], sources, [row.n_T1,row.n_T2],
                                       [row.T1_cell_ids_sha256,row.T2_cell_ids_sha256]):
                ids = membership[side+'_obs_names'].astype(str)
                indices = membership[side+'_member_index_in_h5ad']
                assert ids.shape == indices.shape == (n,)
                assert len(np.unique(ids)) == n
                assert indices.dtype.kind in 'iu' and (indices >= 0).all() and (indices < len(data.obs)).all()
                assert np.array_equal(np.asarray(data.obs_names).astype(str)[indices], ids)
                assert digest(ids) == h
            expectedkey = hashlib.sha256((pair.pair_id+'|'+row.T1_cell_ids_sha256+'|'+row.T2_cell_ids_sha256).encode()).hexdigest()
            assert expectedkey == row.exact_membership_key
            assert key(row) not in oldkeys
            oldkeys.add(key(row)); stored[row.unit_id] = membership
        prior_folder = Path(old.iloc[0].membership_file).parent.parent
        try:
            validate_training_units(prior_folder)
            export_status = 'accepted'
        except (ValueError, FileNotFoundError) as exc:
            export_status = str(exc)
        validation_records.append(dict(pair_id=pair.pair_id, current_directory_validator=export_status))
        meta = json.loads((prior_folder/'COMPLETE.json').read_text())
        options = dict(grid_sizes=tuple(meta['grid_sizes']), include_single=meta['include_single'],
                       include_whole=meta['include_whole'], cluster_key=meta['cluster_key'],
                       eligibility_key=meta['eligibility_key'], label_key=meta['label_key'],
                       min_cells_per_grid=meta['min_cells_per_grid'],
                       min_cells_per_unit=meta['min_cells_per_unit'], similarity_threshold=meta['similarity_threshold'])
        fresh = build_training_units(*sources, pair_id=pair.pair_id, **options)
        newkeys = {key(row): row for row in fresh.units.itertuples(index=False)}
        newids = {row.unit_id: row for row in fresh.units.itertuples(index=False)}
        for row in old.itertuples(index=False):
            match = newkeys.get(key(row))
            sameid = newids.get(row.unit_id)
            ordered = False
            if match is not None:
                ordered = all(np.array_equal(stored[row.unit_id][s+'_obs_names'],
                                            fresh.memberships[match.unit_id][s+'_obs_names']) for s in ['source','target'])
            records.append(dict(pair_id=pair.pair_id, historical_unit_id=row.unit_id,
                unit_level=row.unit_level, historical_n_T1=row.n_T1, historical_n_T2=row.n_T2,
                historical_T1_hash=row.T1_cell_ids_sha256, historical_T2_hash=row.T2_cell_ids_sha256,
                historical_exact_membership_key=row.exact_membership_key,
                is_excluded_single=row.unit_id in report['excluded_single_units'],
                membership_file_verified=True, ordered_ids_and_indices_verified=True,
                current_exact_match=match is not None, current_ordered_match=ordered,
                current_matching_unit_id='' if match is None else match.unit_id,
                current_same_id_exists=sameid is not None,
                current_same_id_n_T1='' if sameid is None else sameid.n_T1,
                current_same_id_n_T2='' if sameid is None else sameid.n_T2))
        fr = fresh.units.copy()
        fr['is_new_membership'] = [key(row) not in oldkeys for row in fr.itertuples(index=False)]
        fr.drop(columns=['T1_h5ad','T2_h5ad']).to_csv(out/f'rebuilt_{i:02d}_manifest.csv', index=False)
        rebuilt_rows.append(fr.drop(columns=['T1_h5ad','T2_h5ad']))
        pairrecords.append(dict(pair_id=pair.pair_id, transition=pair.transition,
            fixed_split=pair.fixed_split, inner_split=pair.inner_split,
            historical_units=len(old), current_rebuilt_units=len(fresh.units),
            historical_memberships_retained=len(oldkeys & set(newkeys)),
            current_new_memberships=len(set(newkeys)-oldkeys),
            grid_sizes=';'.join(map(str, options['grid_sizes'])),
            source_full_cells=len(sources[0].obs), target_full_cells=len(sources[1].obs),
            source_label1_cells=int(sources[0].obs[options['eligibility_key']].sum()),
            target_label1_cells=int(sources[1].obs[options['eligibility_key']].sum())))
        print(f'PAIR {i}/63 {pair.pair_id}: old={len(old)} current={len(fresh.units)} exact={len(oldkeys & set(newkeys))} seconds={time.monotonic()-started:.2f}', flush=True)
        pd.DataFrame(records).to_csv(out/'unit_identity_comparison.csv.gz', index=False)
        pd.DataFrame(pairrecords).to_csv(out/'pair_rebuild_comparison.csv', index=False)
    identity = pd.DataFrame(records)
    rebuilt = pd.concat(rebuilt_rows, ignore_index=True)
    rebuilt.to_csv(out/'current_rebuilt_units.csv.gz', index=False)
    pd.DataFrame(validation_records).to_csv(out/'directory_schema_compatibility.csv', index=False)
    report['historical_membership_arrays_verified'] = len(identity)
    report['current_rebuild'] = dict(n_units=len(rebuilt), exact_old_membership_matches=int(identity.current_exact_match.sum()),
        matched_memberships_with_changed_unit_id=int((identity.current_exact_match &
            identity.historical_unit_id.ne(identity.current_matching_unit_id)).sum()),
        old_memberships_not_reproduced=int((~identity.current_exact_match).sum()),
        new_memberships=int(rebuilt.is_new_membership.sum()),
        per_level=identity.groupby('unit_level').agg(historical_units=('historical_unit_id','size'),
                    exact_matches=('current_exact_match','sum')).reset_index().to_dict('records'))
    for fold, splitkey in [('fixed', 'fixed_split'), ('internal_val', 'inner_split')]:
        selected = rebuilt.copy()
        selected['split'] = selected.pair_id.map(pairs.set_index('pair_id')[splitkey])
        selected = selected.loc[~selected.split.eq('test') & ~selected.unit_id.isin(report['excluded_single_units'])]
        report['current_rebuild'][fold+'_active_unit_counts'] = selected.split.value_counts().to_dict()
    report['directory_validator_results'] = dict(Counter(v['current_directory_validator'] for v in validation_records))
    pd.DataFrame([dict(path=k, size=v[0], mtime_ns=v[1]) for k,v in before.items()]).to_csv(out/'protected_input_stats.csv', index=False)
    assert all((Path(k).stat().st_size, Path(k).stat().st_mtime_ns) == v for k,v in before.items())
    report['protected_inputs_unchanged'] = True
    report['status'] = 'AUDIT_COMPLETE'
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report['current_rebuild'], indent=2), flush=True)


if __name__ == '__main__':
    main()
