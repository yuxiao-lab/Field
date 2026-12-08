"""Exact memberships, eligibility, row alignment and non-overwriting exports."""
import json
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from field.data_preprocessing import build_training_units


def sample(prefix, labels=('c0', 'c0', 'c1', 'c1', 'reject')):
    a = ad.AnnData(np.arange(len(labels)*3).reshape(len(labels), 3))
    a.obs_names = [f'{prefix}{i}' for i in range(len(labels))]
    a.obs['final_cluster'] = labels
    a.obs['manual_training_label'] = ['label1']*(len(labels)-1)+['label2']
    a.obs['single_unit_train_eligible'] = [True]*(len(labels)-1)+[False]
    a.obs['three_sample_filter_status'] = ['stable']*len(labels)
    a.obsm['spatial'] = np.array([[0,0], [0,1], [1,0], [1,1], [2,2]], dtype=float)
    return a


def test_single_whole_grids_exact_memberships_and_write(tmp_path):
    a, b = sample('s'), sample('t')
    before = a.X.copy(), a.obsm['spatial'].copy()
    r = build_training_units(a, b, pair_id='p', min_cells_per_grid=1, min_cells_per_unit=1)
    assert set(r.grids) == {2,3,4,5,6}
    assert len(r.units) == 4  # whole, c0, c1, and the combined c0/c1 grid unit.
    assert r.units.iloc[0].unit_level == 'whole'
    assert r.candidate_units.shape[0] > r.units.shape[0]
    assert r.aliases.retained_unit_id.notna().all()
    whole = r.memberships[r.units.iloc[0].unit_id]
    np.testing.assert_array_equal(whole['source_member_index_in_h5ad'], [0,1,2,3,4])
    for row in r.units.loc[r.units.unit_level.eq('single')].itertuples(index=False):
        member = r.memberships[row.unit_id]
        assert 's4' not in member['source_obs_names']
        assert 't4' not in member['target_obs_names']
    assert 's4' in whole['source_obs_names'] and 't4' in whole['target_obs_names']
    np.testing.assert_array_equal(a.X, before[0])
    np.testing.assert_array_equal(a.obsm['spatial'], before[1])
    output = r.write(tmp_path/'units')
    manifest = pd.read_csv(output/'all_units_unique_membership.csv')
    assert len(manifest) == 4
    assert json.loads((output/'COMPLETE.json').read_text())['duplicates_removed'] > 0
    for row in manifest.itertuples():
        with np.load(row.membership_file, allow_pickle=False) as m:
            np.testing.assert_array_equal(a.obs_names.to_numpy()[m['source_member_index_in_h5ad']], m['source_obs_names'])
    with pytest.raises(FileExistsError):
        r.write(output)


def test_dedup_does_not_collapse_same_source_different_target():
    a, b = sample('s'), sample('t', ('c0','c0','c0','c0','reject'))
    r = build_training_units(a,b,pair_id='p',grid_sizes=(),min_cells_per_unit=1)
    assert len(r.units) == 2  # whole differs from single c0 on source side.
    assert set(r.units.unit_level) == {'whole','single'}


def test_backed_input_preserves_h5ad_bytes_and_original_row_indices(tmp_path):
    import hashlib
    a,b=sample('s'),sample('t')
    # Eligible subset is deliberately noncontiguous.
    a.obs.loc['s1','single_unit_train_eligible']=False
    a.obs.loc['s1','manual_training_label']='label2'
    paths=[tmp_path/'a.h5ad',tmp_path/'b.h5ad']
    a.write_h5ad(paths[0]);b.write_h5ad(paths[1])
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    old=list(map(sha,paths))
    r=build_training_units(*paths,pair_id='p',grid_sizes=(),min_cells_per_unit=1)
    assert list(map(sha,paths)) == old
    np.testing.assert_array_equal(r.memberships['p::whole::roi']['source_member_index_in_h5ad'], [0,1,2,3,4])
    np.testing.assert_array_equal(r.memberships['p::single::c0']['source_member_index_in_h5ad'], [0])


@pytest.mark.parametrize('problem', ['label2','unstable','string_boolean','duplicate_names'])
def test_reject_invalid_training_eligibility(problem):
    a,b=sample('s'),sample('t')
    if problem=='label2':a.obs.loc['s0','manual_training_label']='label2'
    elif problem=='unstable':a.obs.loc['s0','three_sample_filter_status']='other'
    elif problem=='string_boolean':a.obs['single_unit_train_eligible']=['True']*5
    else:a.obs_names=['dup']*5
    with pytest.raises(ValueError):
        build_training_units(a,b,pair_id='p',grid_sizes=(),min_cells_per_unit=1)


def test_empty_units_and_pair_specific_dedup_keys(tmp_path):
    a,b=sample('s'),sample('t')
    r=build_training_units(a,b,pair_id='p',grid_sizes=(),min_cells_per_unit=100)
    assert r.units.empty and r.aliases.empty
    r.write(tmp_path/'empty')
    x=build_training_units(a,b,pair_id='p',grid_sizes=(),min_cells_per_unit=1)
    y=build_training_units(a,b,pair_id='q',grid_sizes=(),min_cells_per_unit=1)
    assert not set(x.units.exact_membership_key)&set(y.units.exact_membership_key)
