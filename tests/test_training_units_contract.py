"""Training-unit metadata, grid semantics and portable export contracts."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from field.data_preprocessing import augment_grid_units, build_training_units


class MetadataOnly:
    """Minimal annotation input whose expression matrix must never be accessed."""

    def __init__(self, prefix='s'):
        self.obs = pd.DataFrame(
            {
                'final_cluster': ['c0', 'reject', 'c0', 'c1', 'reject', 'c1'],
                'single_unit_train_eligible': [True, False, True, True, False, True],
                'manual_training_label': ['label1', 'label2', 'label1', 'label1', 'label2', 'label1'],
                'three_sample_filter_status': ['stable'] * 6,
            },
            index=[f'{prefix}{i}' for i in range(6)],
        )
        self.obsm = {'spatial': np.array([[0, 0], [0, .5], [0, 1], [1, 0], [2, 2], [1, 1]], dtype=float)}
        self.filename = None

    @property
    def obs_names(self):
        return self.obs.index

    @property
    def n_obs(self):
        return len(self.obs)

    @property
    def X(self):
        raise AssertionError('Training-unit construction must not access X')


def build(source=None, target=None, **kwargs):
    options = dict(pair_id='pair', grid_sizes=(), min_cells_per_grid=1, min_cells_per_unit=1)
    options.update(kwargs)
    return build_training_units(source or MetadataOnly('s'), target or MetadataOnly('t'), **options)


def grid(source=None, target=None, **kwargs):
    options = dict(pair_id='pair', min_cells_per_grid=1, min_cells_per_unit=1)
    options.update(kwargs)
    return augment_grid_units(source or MetadataOnly('s'), target or MetadataOnly('t'), 2, **options)


@pytest.mark.parametrize('key', ['include_single', 'include_whole'])
@pytest.mark.parametrize('value', [0, 1, 'false', None])
def test_include_flags_require_boolean(key, value):
    with pytest.raises(ValueError):
        build(**{key: value})


@pytest.mark.parametrize('key', ['min_cells_per_grid', 'min_cells_per_unit'])
@pytest.mark.parametrize('value', [True, 0, -1, 1.5, np.nan, '1'])
@pytest.mark.parametrize('entrypoint', [build, grid])
def test_minimum_counts_require_positive_integers_even_without_grids(key, value, entrypoint):
    with pytest.raises(ValueError):
        entrypoint(**{key: value})


@pytest.mark.parametrize('value', [True, np.nan, np.inf, -np.inf, -.01, 1.01, '0.6', 1j])
@pytest.mark.parametrize('entrypoint', [build, grid])
def test_similarity_requires_finite_real_probability_even_without_grids(value, entrypoint):
    with pytest.raises(ValueError):
        entrypoint(similarity_threshold=value)


@pytest.mark.parametrize('value', [True, 1, 2.5, '2'])
def test_builder_rejects_invalid_grid_size(value):
    with pytest.raises(ValueError):
        build(grid_sizes=(value,))


def test_numpy_integer_parameters_write_valid_export(tmp_path):
    result = build(grid_sizes=(np.int64(2),), min_cells_per_grid=np.int64(1),
                   min_cells_per_unit=np.int64(1), similarity_threshold=np.float64(.6))
    output = result.write(tmp_path / 'units')
    from field.data_preprocessing import validate_training_units
    actual = validate_training_units(output)
    assert actual.unit_id.tolist() == result.units.unit_id.tolist()


def invalid_metadata(data, problem):
    if problem == 'string_eligibility':
        data.obs['single_unit_train_eligible'] = ['False'] * len(data.obs)
    elif problem == 'missing_eligibility':
        data.obs['single_unit_train_eligible'] = pd.array([True, False, True, True, False, pd.NA], dtype='boolean')
    elif problem == 'no_eligible':
        data.obs['single_unit_train_eligible'] = False
    elif problem == 'unstable':
        data.obs.loc['s0', 'three_sample_filter_status'] = 'other'
    elif problem == 'label2':
        data.obs.loc['s0', 'manual_training_label'] = 'label2'
    elif problem in ('empty_cluster', 'other_cluster', 'semicolon_cluster', 'missing_cluster'):
        data.obs.loc['s0', 'final_cluster'] = {
            'empty_cluster': '', 'other_cluster': 'other',
            'semicolon_cluster': 'a;b', 'missing_cluster': None,
        }[problem]
    elif problem == 'duplicate_ids':
        data.obs.index = ['duplicate'] * len(data.obs)
    elif problem == 'newline_id':
        data.obs.index = ['s\n0', 's1', 's2', 's3', 's4', 's5']
    elif problem == 'empty_id':
        data.obs.index = ['', 's1', 's2', 's3', 's4', 's5']
    elif problem == 'spatial_vector':
        data.obsm['spatial'] = np.arange(len(data.obs), dtype=float)
    elif problem == 'spatial_one_column':
        data.obsm['spatial'] = np.zeros((len(data.obs), 1))
    elif problem == 'spatial_wrong_rows':
        data.obsm['spatial'] = np.zeros((len(data.obs) - 1, 2))
    elif problem == 'spatial_nan':
        data.obsm['spatial'][0, 0] = np.nan
    elif problem == 'spatial_inf':
        data.obsm['spatial'][0, 0] = np.inf
    else:
        raise AssertionError(problem)


@pytest.mark.parametrize('problem', [
    'string_eligibility', 'missing_eligibility', 'unstable',
    'empty_cluster', 'other_cluster', 'semicolon_cluster', 'missing_cluster',
    'duplicate_ids', 'newline_id', 'empty_id', 'spatial_vector',
    'spatial_one_column', 'spatial_wrong_rows', 'spatial_nan', 'spatial_inf',
])
@pytest.mark.parametrize('entrypoint', [build, grid])
def test_builder_and_direct_grid_share_metadata_validation(problem, entrypoint):
    data = MetadataOnly()
    invalid_metadata(data, problem)
    with pytest.raises(ValueError):
        entrypoint(source=data)


def test_builder_enforces_its_explicit_manual_label_contract():
    data = MetadataOnly()
    invalid_metadata(data, 'label2')
    with pytest.raises(ValueError):
        build(source=data)


def test_direct_grid_uses_eligibility_without_inferring_manual_labels():
    source, target = MetadataOnly('s'), MetadataOnly('t')
    expected = grid(source, target)
    # Direct grids have no label_key API. Coexisting manual/auto annotations
    # cannot override the already determined boolean eligibility column.
    source.obs['manual_training_label'] = 'label2'
    source.obs['auto_training_label'] = 'label1'
    actual = grid(source, target)
    pd.testing.assert_frame_equal(actual.source_cells, expected.source_cells)
    pd.testing.assert_frame_equal(actual.units, expected.units)


@pytest.mark.parametrize('key', ['final_cluster', 'single_unit_train_eligible', 'spatial'])
@pytest.mark.parametrize('entrypoint', [build, grid])
def test_missing_required_metadata_has_clear_error(key, entrypoint):
    data = MetadataOnly()
    if key == 'spatial':
        del data.obsm[key]
    else:
        del data.obs[key]
    with pytest.raises(KeyError):
        entrypoint(source=data)


def test_metadata_only_inputs_keep_noncontiguous_original_rows():
    source, target = MetadataOnly('s'), MetadataOnly('t')
    original_source_xy = source.obsm['spatial'].copy()
    original_target_xy = target.obsm['spatial'].copy()
    result = build(source, target, grid_sizes=(2, 3))
    whole = result.memberships['pair::whole::roi']
    np.testing.assert_array_equal(whole['source_member_index_in_h5ad'], np.arange(6))
    np.testing.assert_array_equal(whole['target_member_index_in_h5ad'], np.arange(6))
    single = result.memberships['pair::single::c0']
    np.testing.assert_array_equal(single['source_member_index_in_h5ad'], [0, 2])
    np.testing.assert_array_equal(single['target_member_index_in_h5ad'], [0, 2])
    for member in result.memberships.values():
        for side, data in [('source', source), ('target', target)]:
            indices = member[f'{side}_member_index_in_h5ad']
            np.testing.assert_array_equal(data.obs_names.to_numpy()[indices], member[f'{side}_obs_names'])
    np.testing.assert_array_equal(source.obsm['spatial'], original_source_xy)
    np.testing.assert_array_equal(target.obsm['spatial'], original_target_xy)


def dominant_bin_data(prefix):
    data = MetadataOnly(prefix)
    data.obs['final_cluster'] = ['a', 'a', 'b', 'b', 'c', 'c']
    data.obs['single_unit_train_eligible'] = True
    data.obs['manual_training_label'] = 'label1'
    data.obsm['spatial'] = np.array([[0, 0], [1, 1], [1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
    return data


def test_complete_clusters_and_dominant_bin_ties_are_deterministic():
    source, target = dominant_bin_data('s'), dominant_bin_data('t')
    first = grid(source, target)
    # Cluster a straddles two equally occupied bins; all of a goes to g00_00.
    a = first.source_cells.loc[first.source_cells.cluster.eq('a')]
    assert set(a.cell_grid_id) == {'g00_00', 'g01_01'}
    assert a.grid_id.tolist() == ['g00_00', 'g00_00']
    assert first.source_cells.groupby('cluster').grid_id.nunique().eq(1).all()
    order = [5, 3, 1, 4, 2, 0]
    source.obs = source.obs.iloc[order].copy()
    source.obsm['spatial'] = source.obsm['spatial'][order]
    second = grid(source, target)
    pd.testing.assert_series_equal(
        first.source_cells.set_index('cell_id').grid_id.sort_index(),
        second.source_cells.set_index('cell_id').grid_id.sort_index(),
    )


def test_default_similarity_and_zero_threshold_adjacency_semantics():
    source, target = dominant_bin_data('s'), dominant_bin_data('t')
    default = grid(source, target)
    explicit = grid(source, target, similarity_threshold=.6)
    pd.testing.assert_frame_equal(default.units, explicit.units)
    assert len(default.units) == 3
    merged = grid(source, target, similarity_threshold=0)
    assert len(merged.units) == 1
    assert merged.units.iloc[0].cluster_id == 'a;b;c'
    assert merged.units.iloc[0].n_T1 == merged.units.iloc[0].n_T2 == 6


def test_grid_minimum_is_inclusive_and_empty_candidates_keep_schema():
    source, target = dominant_bin_data('s'), dominant_bin_data('t')
    populated = grid(source, target, min_cells_per_grid=2)
    empty = grid(source, target, min_cells_per_grid=3)
    assert len(populated.units) == 3
    assert empty.units.empty
    assert list(empty.units.columns) == list(populated.units.columns)
    assert {'pair_id', 'grid', 'unit_id', 'source_macro_id', 'cluster_id', 'n_T1', 'n_T2', 'source_grid_ids'} <= set(empty.units.columns)


def test_three_digit_grid_coordinates_are_not_truncated():
    source, target = dominant_bin_data('s'), dominant_bin_data('t')
    result = augment_grid_units(source, target, np.int64(101), pair_id='pair',
                                min_cells_per_grid=1, min_cells_per_unit=1)
    b = result.source_cells.loc[result.source_cells.cluster.eq('b')]
    c = result.source_cells.loc[result.source_cells.cluster.eq('c')]
    assert b.grid_x.eq(100).all() and b.grid_y.eq(0).all()
    assert c.grid_x.eq(0).all() and c.grid_y.eq(100).all()
    assert result.source_grids.grid_x.between(0, 100).all()
    assert result.source_grids.grid_y.between(0, 100).all()


def test_failed_membership_write_is_atomic_and_retryable(tmp_path, monkeypatch):
    result = build()
    assert len(result.units) >= 2
    output = tmp_path / 'units'
    original = np.savez_compressed
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError('injected NPZ failure')
        return original(*args, **kwargs)

    monkeypatch.setattr(np, 'savez_compressed', fail_second)
    with pytest.raises(OSError, match='injected NPZ failure'):
        result.write(output)
    assert not output.exists()
    assert not list(tmp_path.glob('.units-*'))
    monkeypatch.setattr(np, 'savez_compressed', original)
    result.write(output)
    from field.data_preprocessing import validate_training_units
    assert len(validate_training_units(output)) == len(result.units)


def export(tmp_path):
    result = build(grid_sizes=(2,))
    output = result.write(tmp_path / 'units')
    return result, output


def test_validator_reads_writer_output_and_empty_export(tmp_path):
    from field.data_preprocessing import validate_training_units
    result, output = export(tmp_path)
    actual = validate_training_units(output)
    expected = pd.read_csv(output / 'all_units_unique_membership.csv', keep_default_na=False)
    pd.testing.assert_frame_equal(actual, expected)
    assert len(actual) == len(result.units)
    empty = build(min_cells_per_unit=100).write(tmp_path / 'empty')
    assert validate_training_units(empty).empty


def test_validator_preserves_literal_na_cell_and_cluster_names(tmp_path):
    from field.data_preprocessing import validate_training_units
    source, target = MetadataOnly('s'), MetadataOnly('t')
    for data in (source, target):
        data.obs.index = ['NA', *data.obs.index[1:]]
        data.obs['final_cluster'] = data.obs['final_cluster'].replace({'c0': 'NA'})
    output = build(source, target, grid_sizes=(2,)).write(tmp_path / 'literal_na')
    actual = validate_training_units(output)
    single = actual.loc[actual.unit_level.eq('single') & actual.cluster_id.eq('NA')]
    assert len(single) == 1
    with np.load(single.iloc[0].membership_file, allow_pickle=False) as members:
        assert members['source_obs_names'].tolist() == ['NA', 's2']
        assert members['target_obs_names'].tolist() == ['NA', 't2']


@pytest.mark.parametrize('damage', [
    'missing_complete', 'broken_complete', 'missing_csv', 'broken_csv',
    'missing_npz', 'broken_npz', 'count', 'index', 'name', 'member_length',
])
def test_validator_rejects_incomplete_corrupt_or_inconsistent_payload(tmp_path, damage):
    from field.data_preprocessing import validate_training_units
    _, output = export(tmp_path)
    manifest_path = output / 'all_units_unique_membership.csv'
    manifest = pd.read_csv(manifest_path)
    membership_path = Path(manifest.iloc[0].membership_file)
    if damage == 'missing_complete':
        (output / 'COMPLETE.json').unlink()
    elif damage == 'broken_complete':
        (output / 'COMPLETE.json').write_text('{broken json')
    elif damage == 'missing_csv':
        manifest_path.unlink()
    elif damage == 'broken_csv':
        manifest_path.write_text('not,a,manifest\n')
    elif damage == 'missing_npz':
        membership_path.unlink()
    elif damage == 'broken_npz':
        membership_path.write_bytes(b'not an NPZ archive')
    elif damage == 'count':
        manifest.loc[0, 'n_T1'] += 1
        manifest.to_csv(manifest_path, index=False)
    else:
        with np.load(membership_path, allow_pickle=False) as archive:
            members = {key: archive[key].copy() for key in archive.files}
        if damage == 'index':
            members['source_member_index_in_h5ad'][0] = 999
        elif damage == 'name':
            members['source_obs_names'][0] = 'xx'
        elif damage == 'member_length':
            members['source_obs_names'] = members['source_obs_names'][:-1]
        np.savez_compressed(membership_path, **members)
    with pytest.raises((ValueError, FileNotFoundError)):
        validate_training_units(output)


def test_h5ad_paths_never_read_expression_datasets(tmp_path, monkeypatch):
    import anndata as ad
    import h5py
    from scipy import sparse

    metadata = MetadataOnly('s')
    counts = sparse.csr_matrix(np.arange(18).reshape(6, 3))
    data = ad.AnnData(X=counts.copy(), obs=metadata.obs.copy())
    data.layers['count'] = counts.copy()
    data.obsm['spatial'] = metadata.obsm['spatial'].copy()
    path = tmp_path / 'annotated.h5ad'
    data.write_h5ad(path)
    expected_path = str(path.resolve())
    original_getitem = h5py.Dataset.__getitem__
    reads = []

    def reject_expression_reads(dataset, *args, **kwargs):
        name = dataset.name
        reads.append(name)
        if (name == '/X' or name.startswith('/X/')
                or name.startswith('/layers/')
                or name == '/raw/X' or name.startswith('/raw/X/')):
            raise AssertionError(f'Unexpected expression dataset read: {name}')
        return original_getitem(dataset, *args, **kwargs)

    # Installing this after writing catches disk reads by the actual loader,
    # including expression layers that a backed AnnData loader may materialize.
    monkeypatch.setattr(h5py.Dataset, '__getitem__', reject_expression_reads)
    monkeypatch.chdir(tmp_path)
    result = build_training_units(
        Path('annotated.h5ad'), 'annotated.h5ad', pair_id='guard',
        grid_sizes=(2,), min_cells_per_grid=1, min_cells_per_unit=1,
    )
    assert any(name.startswith('/obs/') for name in reads)
    assert '/obsm/spatial' in reads
    assert result.units.T1_h5ad.eq(expected_path).all()
    assert result.units.T2_h5ad.eq(expected_path).all()
    assert result.metadata['source_h5ad'] == result.metadata['target_h5ad'] == expected_path
    whole = result.memberships['guard::whole::roi']
    for side in ('source', 'target'):
        np.testing.assert_array_equal(whole[f'{side}_member_index_in_h5ad'], np.arange(6))
        np.testing.assert_array_equal(whole[f'{side}_obs_names'], metadata.obs_names.to_numpy())


def scoped_data(prefix):
    """Interleave approved, composite-only and non-cluster ROI rows."""
    data = MetadataOnly(prefix)
    data.obs['final_cluster'] = ['c0', 'c2', 'c0', 'c2', 'c1', 'other']
    data.obs['manual_training_label'] = ['label1', 'label2', 'label1', 'label2', 'label1', 'label2']
    data.obs['single_unit_train_eligible'] = [True, False, True, False, True, False]
    data.obs['three_sample_filter_status'] = ['stable'] * 5 + ['other']
    data.obsm['spatial'] = np.array([[0, 0], [.1, .1], [.15, .15], [.2, .2], [1, 1], [2, 2]])
    return data


def test_label2_enters_complete_cluster_composites_and_whole_but_never_single():
    source, target = scoped_data('s'), scoped_data('t')
    result = build(source, target, grid_sizes=(2,))
    singles = result.candidate_units.loc[result.candidate_units.unit_level.eq('single')]
    assert set(singles.cluster_id) == {'c0', 'c1'}
    for row in singles.itertuples(index=False):
        for side in ('source', 'target'):
            assert not set(result.memberships[row.unit_id][f'{side}_obs_names']) & {f'{side[0]}1', f'{side[0]}3', f'{side[0]}5'}
    composite = result.candidate_units.loc[
        result.candidate_units.unit_level.eq('grid2') & result.candidate_units.cluster_id.eq('c0;c2')
    ].iloc[0]
    assert composite.n_T1 == composite.n_T2 == 4
    for side in ('source', 'target'):
        np.testing.assert_array_equal(
            result.memberships[composite.unit_id][f'{side}_member_index_in_h5ad'], [0, 1, 2, 3]
        )
        np.testing.assert_array_equal(
            result.memberships['pair::whole::roi'][f'{side}_member_index_in_h5ad'], np.arange(6)
        )
    for cells in (result.source_cells, result.target_cells):
        assert cells.eligible.tolist() == [True, False, True, False, True, False]
        assert cells.composite_eligible.tolist() == [True] * 5 + [False]
        assert cells.icpc_stable.tolist() == [True] * 5 + [False]
    for cells in (result.grids[2].source_cells, result.grids[2].target_cells):
        assert set(cells.cluster) == {'c0', 'c1', 'c2'}
        assert cells.single_eligible.tolist() == [True, False, True, False, True]
    assert result.metadata['schema_version'] == 2
    assert result.metadata['selection_policy'] == 'single_reviewed_grid_stable_whole_qc_v2'


@pytest.mark.parametrize('include_whole', [False, True])
def test_label2_only_cluster_never_becomes_single_through_grid_or_exact_dedup(include_whole):
    source, target = dominant_bin_data('s'), dominant_bin_data('t')
    for data in (source, target):
        data.obs['final_cluster'] = 'c2'
        data.obs['manual_training_label'] = 'label2'
        data.obs['single_unit_train_eligible'] = False
    result = build(source, target, grid_sizes=(2, 3), include_whole=include_whole)
    assert all(item.units.empty for item in result.grids.values())
    assert result.candidate_units.unit_level.tolist() == (['whole'] if include_whole else [])
    assert result.units.available_levels.tolist() == (['whole'] if include_whole else [])
    assert result.aliases.unit_level.tolist() == (['whole'] if include_whole else [])
    if include_whole:
        assert result.units.iloc[0].unit_id == 'pair::whole::roi'
        assert result.units.iloc[0].n_T1 == result.units.iloc[0].n_T2 == 6


def test_all_label2_multi_cluster_composite_aliases_whole_without_single_level():
    source, target = dominant_bin_data('s'), dominant_bin_data('t')
    for data in (source, target):
        data.obs['manual_training_label'] = 'label2'
        data.obs['single_unit_train_eligible'] = False
    result = build(source, target, grid_sizes=(2,), similarity_threshold=0)
    assert result.candidate_units.unit_level.tolist() == ['whole', 'grid2']
    assert len(result.units) == 1
    assert result.units.iloc[0].unit_id == 'pair::whole::roi'
    assert result.units.iloc[0].available_levels == 'whole;grid2'
    assert result.aliases.retained_unit_id.eq('pair::whole::roi').all()


@pytest.mark.parametrize('side', ['source', 'target'])
def test_single_cluster_grid_requires_single_eligibility_on_both_sides(side):
    source, target = dominant_bin_data('s'), dominant_bin_data('t')
    for data in (source, target):
        data.obs['final_cluster'] = 'a'
    data = source if side == 'source' else target
    data.obs.iloc[0, data.obs.columns.get_loc('single_unit_train_eligible')] = False
    data.obs.iloc[0, data.obs.columns.get_loc('manual_training_label')] = 'label2'
    result = grid(source, target)
    assert not result.source_cells.empty and not result.target_cells.empty
    assert result.units.empty


@pytest.mark.parametrize('missing_cluster', [None, '', 'nan', 'None'])
def test_non_single_missing_clusters_remain_in_whole_as_other(missing_cluster):
    source, target = scoped_data('s'), scoped_data('t')
    source.obs.loc['s5', 'final_cluster'] = missing_cluster
    result = build(source, target, grid_sizes=(2,))
    assert result.source_cells.loc[5, 'cluster'] == 'other'
    assert not result.source_cells.loc[5, 'eligible']
    assert not result.source_cells.loc[5, 'composite_eligible']
    assert 's5' in result.memberships['pair::whole::roi']['source_obs_names']


@pytest.mark.parametrize('entrypoint', [build, grid])
def test_semicolon_cluster_rejected_even_when_not_single_eligible(entrypoint):
    source = scoped_data('s')
    source.obs.loc['s5', 'final_cluster'] = 'other;bad'
    with pytest.raises(ValueError):
        entrypoint(source=source)


def test_label2_composite_requires_multiple_actual_clusters_on_both_sides():
    source, target = dominant_bin_data('s'), dominant_bin_data('t')
    for data in (source, target):
        data.obs['manual_training_label'] = 'label2'
        data.obs['single_unit_train_eligible'] = False
    target.obs['final_cluster'] = 'a'
    result = grid(source, target, similarity_threshold=0)
    assert result.source_cells.cluster.nunique() == 3
    assert result.target_cells.cluster.nunique() == 1
    assert result.units.empty


@pytest.mark.parametrize('has_status', [False, True])
def test_projected_other_from_final_label_is_whole_only(has_status):
    source, target = MetadataOnly('s'), MetadataOnly('t')
    for data in (source, target):
        data.obs['final_label'] = data.obs['final_cluster']
        data.obs.iloc[1, data.obs.columns.get_loc('final_label')] = 'other'
        if not has_status:
            del data.obs['three_sample_filter_status']
    result = build(source, target, grid_sizes=(2,))
    for cells in (result.source_cells, result.target_cells):
        assert not cells.loc[1, 'icpc_stable']
        assert not cells.loc[1, 'composite_eligible']
    assert 's1' in result.memberships['pair::whole::roi']['source_obs_names']
    assert 's1' not in result.grids[2].source_cells.cell_id.to_list()


@pytest.mark.parametrize('entrypoint', [build, grid])
def test_stable_final_label_cluster_identity_mismatch_rejected(entrypoint):
    source = MetadataOnly('s')
    source.obs['final_label'] = source.obs['final_cluster']
    source.obs.loc['s1', 'final_label'] = 'different_stable_cluster'
    with pytest.raises(ValueError):
        entrypoint(source=source)


def test_other_only_roi_exports_whole_with_empty_single_and_composite_scopes(tmp_path):
    from field.data_preprocessing import validate_training_units
    source, target = MetadataOnly('s'), MetadataOnly('t')
    for data in (source, target):
        data.obs['final_cluster'] = 'other'
        data.obs['manual_training_label'] = 'label2'
        data.obs['single_unit_train_eligible'] = False
        data.obs['three_sample_filter_status'] = 'other'
    result = build(source, target, grid_sizes=(2,))
    assert result.units.unit_level.tolist() == ['whole']
    assert result.units.iloc[0].cluster_id == 'other'
    assert result.grids[2].source_cells.empty and result.grids[2].target_cells.empty
    checked = validate_training_units(result.write(tmp_path / 'other_only'))
    assert checked.iloc[0].unit_id == 'pair::whole::roi'
    assert checked.iloc[0].n_T1 == checked.iloc[0].n_T2 == 6
