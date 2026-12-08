import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch

from field.training.cache_io import convert_mmap
from field.training.endpoint_data import PreparedEndpointStore


def resources(tmp_path, *, population=None, eligible=None, library_value=None, n_cells=20,
              count_shift=0, legacy=False, prepared_name='prepared'):
    root = tmp_path / prepared_name
    source_dir = root / 'data/cache/sections'
    eligibility_dir = root / 'data/cache/eligibility'
    source_dir.mkdir(parents=True)
    eligibility_dir.mkdir(parents=True)
    (root / 'views').mkdir()
    mmap = tmp_path / 'mmap'
    rng = np.random.default_rng(823)
    genes = np.array([f'g{i}' for i in range(40)])
    raw, arrays, directories = {}, {}, {}
    for name in ('a', 'b'):
        raw[name] = rng.poisson(2, (n_cells, len(genes))).astype(np.float64)
        raw[name][:, 0] += count_shift
        library = raw[name].sum(1).astype(np.float32) + .5
        if library_value is not None and name == 'a':
            library[0] = library_value
        arrays[name] = dict(genes=genes, library_size=library,
            embedding=rng.normal(size=(n_cells, 512)).astype(np.float32),
            spatial=rng.normal(size=(n_cells, 2)).astype(np.float64),
            eligible_train=np.ones(n_cells, bool) if eligible is None else eligible,
            eligible_val=np.ones(n_cells, bool))
        source = source_dir / f'{name}.npz'
        counts = source_dir / f'{name}.counts.npz'
        np.savez(source, **arrays[name])
        sparse.save_npz(counts, sparse.csr_matrix(raw[name]))
        directories[name] = (convert_mmap(source, mmap, 'arrays'), convert_mmap(counts, mmap, 'csr'))
        if legacy:
            for directory in directories[name]:
                marker = directory / 'COMPLETE.json'
                record = json.loads(marker.read_text())
                for value in record['arrays'].values():
                    value.pop('sha256')
                marker.write_text(json.dumps(record))
    (root / 'PLAN.json').write_text(json.dumps(dict(decoder_mmap_root=str(mmap))))
    ids = np.arange(n_cells)[::-1] if population is None else np.asarray(population)
    target_ids = np.roll(np.arange(n_cells), 3)
    np.savez(eligibility_dir / 'a__b.npz', source_obs_index=ids, target_obs_index=target_ids)
    common = dict(pair_id='a__b', split='train', T1_h5ad='a.h5ad', T2_h5ad='b.h5ad',
        source_cache_file=str(source_dir / 'a.npz'), target_cache_file=str(source_dir / 'b.npz'),
        T1_stage='E9.5', T2_stage='E10.5')
    manifest = pd.DataFrame([dict(common, unit_id='a__b::single', unit_level='single'),
                             dict(common, unit_id='a__b::whole', unit_level='whole')])
    manifest.to_csv(root / 'views/fm_input_manifest.csv', index=False)
    checkpoint = tmp_path / f'{prepared_name}_decoder.pt'
    payload = dict(genes=genes[::-1], mean=np.linspace(0, 1, 40, dtype=np.float32), std=np.ones(40, np.float32))
    torch.save(payload, checkpoint)
    return SimpleNamespace(root=root, checkpoint=checkpoint, payload=payload, raw=raw,
        arrays=arrays, directories=directories, manifest=manifest, ids=ids, target_ids=target_ids,
        plan=dict(training_pairs=['a__b'], validation_pairs=[]))


def store(fixture, cache_dir=None):
    return PreparedEndpointStore(fixture.root, fixture.plan, fixture.checkpoint, cache_dir=cache_dir)


def endpoint_key(side='source'):
    return f'human-endpoint://a__b/{side}'


def original_values(fixture, name, ids):
    values = fixture.raw[name][ids][:, ::-1].astype(np.float32)
    values *= 10000 / fixture.arrays[name]['library_size'][ids, None]
    np.log1p(values, out=values)
    return values.astype(np.float16).astype(np.float32)


def test_order_rounding_mean_blocks_and_coordinates_are_unchanged(tmp_path):
    fixture = resources(tmp_path, n_cells=1030)
    prepared = store(fixture)
    selection = np.array([5, 0, 5, 1000, 17])
    expected = original_values(fixture, 'a', fixture.ids[selection])
    actual = prepared.rows(endpoint_key(), selection)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    total = np.zeros(40, np.float64)
    for begin in range(0, len(fixture.ids), 512):
        total += original_values(fixture, 'a', fixture.ids[begin:begin+512]).sum(0, dtype=np.float64)
    np.testing.assert_array_equal(prepared.slice_mean(endpoint_key()).view(np.uint32),
                                  (total / len(fixture.ids)).astype(np.float32).view(np.uint32))
    np.testing.assert_array_equal(prepared.coordinates(endpoint_key()),
                                  fixture.arrays['a']['spatial'][fixture.ids].astype(np.float32))
    assert not prepared.indices(endpoint_key()).flags.writeable
    assert len(prepared.table) == 1
    source, target, mask, count = prepared.slice_stats(endpoint_key(), endpoint_key('target'))
    assert source.shape == target.shape == mask.shape == (40,)
    assert mask.all() and count == len(fixture.target_ids)


@pytest.mark.parametrize('population', [np.arange(20) + .25, np.arange(20).astype(float),
    np.ones(20, bool), np.arange(20).reshape(4, 5), np.array([], np.int64),
    np.r_[-1, np.arange(1, 20)], np.r_[np.arange(19), 20], np.r_[np.arange(19), 18], np.arange(15)])
def test_population_indices_reject_coercion_bounds_and_duplicate_cells(tmp_path, population):
    with pytest.raises((ValueError, IndexError)):
        store(resources(tmp_path, population=population))


@pytest.mark.parametrize('selection', [[.5], [True], [-1], [20], [[0]], np.array([], np.int64)])
def test_row_selection_rejects_invalid_positions(tmp_path, selection):
    prepared = store(resources(tmp_path))
    with pytest.raises((ValueError, IndexError)):
        prepared.rows(endpoint_key(), selection)


@pytest.mark.parametrize('eligible', [np.ones(20, np.int8), np.ones((20, 1), bool),
                                     np.ones(19, bool), np.zeros(20, bool)])
def test_split_eligibility_requires_boolean_full_length_and_selected_membership(tmp_path, eligible):
    with pytest.raises(ValueError, match='eligib'):
        store(resources(tmp_path, eligible=eligible))


@pytest.mark.parametrize('library', [0., -1., np.nan, np.inf])
def test_selected_library_sizes_must_be_finite_and_positive(tmp_path, library):
    with pytest.raises(ValueError, match='library'):
        store(resources(tmp_path, library_value=library))


@pytest.mark.parametrize('case', ['duplicate_train', 'overlap', 'test', 'heldout_with_empty_test', 'string_plan',
                                  'missing_pair', 'manifest_test', 'manifest_overlap', 'inconsistent_cache',
                                  'inconsistent_stage', 'missing_field'])
def test_pair_plan_and_manifest_resources_cannot_disagree(tmp_path, case):
    fixture = resources(tmp_path)
    if case == 'duplicate_train': fixture.plan['training_pairs'] *= 2
    elif case == 'overlap': fixture.plan['validation_pairs'] = ['a__b']
    elif case == 'test': fixture.plan['test_pairs'] = ['a__b']
    elif case == 'heldout_with_empty_test': fixture.plan.update(test_pairs=[], heldout_pairs=['a__b'])
    elif case == 'string_plan': fixture.plan['training_pairs'] = 'a__b'
    elif case == 'missing_pair': fixture.plan['training_pairs'] = ['a__missing']
    elif case == 'manifest_test': fixture.manifest['split'] = 'test'
    elif case == 'manifest_overlap': fixture.manifest.loc[1, 'split'] = 'val'
    elif case == 'inconsistent_cache': fixture.manifest.loc[1, 'source_cache_file'] = 'different.npz'
    elif case == 'inconsistent_stage': fixture.manifest.loc[1, 'T1_stage'] = 'E10.5'
    else: fixture.manifest = fixture.manifest.drop(columns=['T1_stage'])
    fixture.manifest.to_csv(fixture.root / 'views/fm_input_manifest.csv', index=False)
    with pytest.raises(ValueError):
        store(fixture)


@pytest.mark.parametrize('field,value', [('genes', np.array([['g0']])), ('genes', np.array(['g0', 'g0'])),
    ('mean', np.zeros((40, 1))), ('mean', np.full(40, np.nan)), ('std', np.zeros(40))])
def test_decoder_panel_and_statistics_contract(tmp_path, field, value):
    fixture = resources(tmp_path)
    fixture.payload[field] = value
    torch.save(fixture.payload, fixture.checkpoint)
    with pytest.raises(ValueError):
        store(fixture)


def test_statistics_require_source_then_target_of_same_pair(tmp_path):
    prepared = store(resources(tmp_path))
    for first, second in ((endpoint_key('target'), endpoint_key()), (endpoint_key(), endpoint_key())):
        with pytest.raises(ValueError, match='source and target'):
            prepared.slice_stats(first, second)


def test_legacy_mean_keys_bind_source_identity_when_content_hashes_are_missing(tmp_path):
    first = resources(tmp_path / 'one', legacy=True)
    second = resources(tmp_path / 'two', count_shift=5, legacy=True)
    shared = tmp_path / 'means'
    left, right = store(first, shared), store(second, shared)
    left_mean, right_mean = left.slice_mean(endpoint_key()), right.slice_mean(endpoint_key())
    assert not np.array_equal(left_mean, right_mean)
    assert len(list(shared.glob('*/COMPLETE.json'))) == 2
    expected = original_values(second, 'a', second.ids).sum(0, dtype=np.float64) / len(second.ids)
    np.testing.assert_array_equal(right_mean, expected.astype(np.float32))


def test_modern_mean_cache_is_shared_by_equal_content_and_rejects_corruption(tmp_path, monkeypatch):
    first, second = resources(tmp_path / 'one'), resources(tmp_path / 'two')
    shared = tmp_path / 'means'
    left, right = store(first, shared), store(second, shared)
    expected = left.slice_mean(endpoint_key())
    monkeypatch.setattr(right, 'rows', lambda *args: pytest.fail('Equal-content mean should be reused'))
    np.testing.assert_array_equal(right.slice_mean(endpoint_key()), expected)
    assert len(list(shared.glob('*/COMPLETE.json'))) == 1
    value = next(shared.glob('*/mean.npy'))
    np.save(value, expected + 1)
    with pytest.raises(ValueError, match='SHA256'):
        store(second, shared).slice_mean(endpoint_key())


def test_default_means_share_across_sibling_groups_and_plan_links(tmp_path, monkeypatch):
    prepared_root = tmp_path / 'prepared'
    first = resources(prepared_root, prepared_name='scratch')
    second = resources(prepared_root, prepared_name='transfer')
    second.payload.update(mean=second.payload['mean'] + 2, std=second.payload['std'] * 3)
    torch.save(second.payload, second.checkpoint)
    for group in (first, second):
        view = tmp_path / 'runs' / group.root.name / 'endpoint_prepared'
        view.mkdir(parents=True)
        for name in ('PLAN.json', 'data', 'views'):
            (view / name).symlink_to(group.root / name, target_is_directory=name != 'PLAN.json')
        group.root = view
    left, right = store(first), store(second)
    shared = prepared_root / 'shared_endpoint_cache' / 'expression_means'
    assert left.mean_cache_dir == right.mean_cache_dir == shared
    expected = left.slice_mean(endpoint_key())
    monkeypatch.setattr(right, 'rows', lambda *args: pytest.fail('Matching group mean must be reused'))
    np.testing.assert_array_equal(right.slice_mean(endpoint_key()), expected)
    assert len(list(shared.glob('*/COMPLETE.json'))) == 1


@pytest.mark.parametrize('change', ['population', 'order', 'split', 'panel', 'counts', 'library'])
def test_shared_means_separate_changed_expression_inputs(tmp_path, monkeypatch, change):
    first = resources(tmp_path, prepared_name='scratch', n_cells=21)
    options = dict(prepared_name='transfer', n_cells=21)
    if change == 'population': options['population'] = np.arange(20)
    elif change == 'order': options['population'] = np.arange(21)
    elif change == 'counts': options['count_shift'] = 5
    elif change == 'library': options['library_value'] = 1000
    second = resources(tmp_path, **options)
    if change == 'panel':
        second.payload['genes'] = second.payload['genes'][::-1].copy()
        torch.save(second.payload, second.checkpoint)
    if change == 'split':
        second.manifest['split'] = 'val'
        training = second.manifest.copy()
        training['pair_id'] = 'b__a'
        training['split'] = 'train'
        training['unit_id'] = training['unit_id'].str.replace('a__b', 'b__a', regex=False)
        for source, target in (('T1_h5ad', 'T2_h5ad'), ('source_cache_file', 'target_cache_file')):
            training[source], training[target] = second.manifest[target], second.manifest[source]
        pd.concat([training, second.manifest]).to_csv(second.root / 'views/fm_input_manifest.csv', index=False)
        np.savez(second.root / 'data/cache/eligibility/b__a.npz',
                 source_obs_index=second.ids, target_obs_index=second.target_ids)
        second.plan = dict(training_pairs=['b__a'], validation_pairs=['a__b'])
    left, right = store(first), store(second)
    left.slice_mean(endpoint_key())
    calls = []
    original = right.rows
    def read(key, selection):
        calls.append(selection.copy())
        return original(key, selection)
    monkeypatch.setattr(right, 'rows', read)
    right.slice_mean(endpoint_key())
    assert len(calls) == 1
    assert len(list(left.mean_cache_dir.glob('*/COMPLETE.json'))) == 2


def test_explicit_mean_cache_directory_overrides_shared_default(tmp_path):
    fixture = resources(tmp_path)
    explicit = tmp_path / 'custom_means'
    prepared = store(fixture, str(explicit))
    prepared.slice_mean(endpoint_key())
    assert prepared.mean_cache_dir == explicit
    assert len(list(explicit.glob('*/COMPLETE.json'))) == 1
    assert not (tmp_path / 'shared_endpoint_cache').exists()


def test_concurrent_groups_publish_and_calculate_each_mean_once(tmp_path, monkeypatch):
    first = resources(tmp_path, prepared_name='scratch', n_cells=1030)
    second = resources(tmp_path, prepared_name='transfer', n_cells=1030)
    left, right = store(first), store(second)
    start, mutex, calls = Barrier(2), Lock(), []
    for prepared in (left, right):
        original = prepared.rows
        def read(key, selection, original=original):
            with mutex:
                calls.append(selection.copy())
            time.sleep(.02)
            return original(key, selection)
        monkeypatch.setattr(prepared, 'rows', read)
    def calculate(prepared):
        start.wait(timeout=10)
        return prepared.slice_mean(endpoint_key())
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(calculate, (left, right)))
    np.testing.assert_array_equal(results[0], results[1])
    assert [len(selection) for selection in calls] == [512, 512, 6]
    assert len(list(left.mean_cache_dir.glob('*/COMPLETE.json'))) == 1
    assert not list(left.mean_cache_dir.glob('*/*.tmp'))


@pytest.mark.parametrize('change', ['pair_stage', 'pair_cache', 'panel', 'mean', 'std'])
def test_resource_identity_binds_effective_pair_table_and_decoder_statistics(tmp_path, change):
    prepared = store(resources(tmp_path))
    original = prepared.resource_identity()
    if change == 'pair_stage': prepared.table.loc[0, 'T1_stage'] = 'E8.5'
    elif change == 'pair_cache': prepared.table.loc[0, 'source_cache_file'] = 'another.npz'
    elif change == 'panel': prepared.genes = prepared.genes[::-1]
    elif change == 'mean': prepared.mean = prepared.mean + 1
    else: prepared.std = prepared.std + 1
    assert prepared.resource_identity() != original
