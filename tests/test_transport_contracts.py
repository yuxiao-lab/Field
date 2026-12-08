"""Boundary and cache-integrity contracts for transport supervision."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from field.transport import (TransportConfig, UnitTransport, compute_unit_transport,
                             load_transport_cache, save_transport_cache,
                             transport_protocol, unit_seed)
from field.transport.dispatch import UFGW_PARAMETERS, WHOLE_OT_PARAMETERS


@pytest.fixture
def inputs():
    """Provide finite nonzero latent rows with differently sized source and target units."""
    rng = np.random.default_rng(128)
    return rng.normal(size=(3, 4)), rng.normal(size=(4, 4)), rng.normal(size=(3, 2)), rng.normal(size=(4, 2))


@pytest.fixture
def solver_result(monkeypatch):
    """Expose a deterministic solver result for testing the dispatch trust boundary."""
    from field.transport import pair_builders
    result = SimpleNamespace(
        source_indices=np.array([0, 2, 2, 1]), target_indices=np.array([3, 0, 2, 1]),
        transport_mass=1., source_mass=np.array([.2, .3, .5]),
        target_mass=np.array([.1, .2, .3, .4]),
        diagnostics={'solver_converged': True, 'termination_reason': 'tolerance_reached'})
    result.sample_pairs = lambda n_pairs, rng: (result.source_indices, result.target_indices)
    monkeypatch.setattr(pair_builders.ScalableUFGWPairBuilder, 'build', lambda *args, **kwargs: result)
    return result


def run_transport(inputs, **kwargs):
    """Invoke the public dispatch with a small fixed pair population."""
    return compute_unit_transport(*inputs, unit_id='contract', unit_level='single', split='train',
                                  config=TransportConfig(n_pairs=4), **kwargs)


@pytest.mark.parametrize('name,value', [
    ('n_pairs', 0), ('n_pairs', -1), ('n_pairs', 3.5), ('n_pairs', 4.),
    ('n_pairs', True), ('n_pairs', '4'), ('n_pairs', np.iinfo(np.intp).max + 1),
    ('seed_base', -1), ('seed_base', 2**32), ('seed_base', 1.),
    ('seed_base', False), ('seed_base', '42')])
def test_config_rejects_invalid_integer_values(name, value):
    """Reject ambiguous or out-of-range counts and seeds before numerical work."""
    with pytest.raises(ValueError, match=name):
        TransportConfig(**{name: value})


@pytest.mark.parametrize('seed', [-1, 2**32, 42., True])
def test_public_seed_helpers_reject_implicit_conversion(seed):
    """Apply the same strict seed contract to directly callable helpers."""
    with pytest.raises(ValueError, match='seed'):
        unit_seed('unit', seed)
    with pytest.raises(ValueError, match='seed'):
        transport_protocol('single', seed)


def test_partial_overrides_preserve_active_scientific_defaults():
    """Merge partial overrides into the active protocol instead of constructor defaults."""
    config = TransportConfig(n_pairs=np.int64(8), seed_base=np.int64(42),
                             ufgw_parameters={'max_iter': 7}, whole_parameters={'n_neighbors': 5})
    local = transport_protocol('single', unit_seed('unit', config.seed_base), config)
    whole = transport_protocol('whole', 42, config)
    assert local['solver_parameters'] == dict(UFGW_PARAMETERS, max_iter=7)
    assert whole['solver_parameters'] == dict(WHOLE_OT_PARAMETERS, n_neighbors=5, n_pairs=8)
    assert local['solver_parameters']['fgw_structure_weight'] == 8.
    assert local['solver_parameters']['structure_scale_percentile'] == 100.
    assert UFGW_PARAMETERS['max_iter'] == 100
    assert WHOLE_OT_PARAMETERS['n_neighbors'] == 32
    json.dumps(local, allow_nan=False)



def test_protocol_records_numerical_dependency_versions(monkeypatch):
    """Capture numerical library versions and explicitly identify absent optional dependencies."""
    from field.transport import dispatch
    def installed_version(name):
        """Simulate installed versions without importing numerical solver packages."""
        if name == 'pynndescent':
            raise dispatch.import_metadata.PackageNotFoundError(name)
        return 'version-' + name
    monkeypatch.setattr(dispatch.import_metadata, 'version', installed_version)
    protocol = transport_protocol('single', 42)
    assert protocol['dependency_versions'] == {
        name: 'not-installed' if name == 'pynndescent' else 'version-' + name
        for name in ('POT', 'numpy', 'scipy', 'scikit-learn', 'pynndescent')}


def test_log_solver_code_and_retry_policy_are_part_of_cache_identity():
    """Identify the real log backend and its bounded numerical retry policy."""
    from field.common.io import sha256
    from field.transport import dispatch
    protocol = transport_protocol('single', 42)
    parameters = protocol['solver_parameters']
    assert parameters['unbalanced_solver'] == 'sinkhorn_log'
    assert tuple(map(tuple, parameters['retry_iteration_limits'])) == ((100, 300), (300, 1000), (1000, 3000))
    assert parameters['max_iter'] == 100 and parameters['max_iter_ot'] == 300
    assert parameters['tolerance'] == 1e-5 and parameters['tolerance_ot'] == 1e-6
    assert protocol['implementation_sha256']['log_ufgw.py'] == sha256(Path(dispatch.__file__).with_name('log_ufgw.py'))


@pytest.mark.parametrize('kind', ['zero_features', 'zero_source', 'zero_target', 'nonfinite', 'complex'])
def test_dispatch_rejects_undefined_cost_inputs(inputs, kind):
    """Reject inputs that cannot define finite real transport costs."""
    q0, q1, s0, s1 = inputs
    if kind == 'zero_features':
        q0, q1 = q0[:, :0], q1[:, :0]
    elif kind == 'zero_source':
        q0[0] = 0
    elif kind == 'zero_target':
        q1[0] = 0
    elif kind == 'nonfinite':
        s0[0, 0] = np.nan
    else:
        q0 = q0.astype(complex) + 1j
    with pytest.raises(ValueError, match='feature dimension|zero-norm|finite real'):
        run_transport((q0, q1, s0, s1))


@pytest.mark.parametrize('members', [np.array([0, 1, 2**31]), np.array([0, 1, 2**32], dtype=np.uint64),
                                    np.array([-1, 1, 2]), np.array([1, 1, 2]), np.array([0., 1., 2.])])
def test_dispatch_rejects_unrepresentable_or_ambiguous_members(inputs, members):
    """Prevent wrapped or ambiguous full-cache indices in serialized supervision."""
    with pytest.raises(ValueError, match='Member indices'):
        run_transport(inputs, source_member_index=members)


def test_dispatch_preserves_unsorted_member_mapping_and_mass(inputs, solver_result):
    """Preserve exact index mapping and masses from a converged transport plan."""
    source, target = np.array([8, 2, 5]), np.array([91, 44, 2, 7])
    result = run_transport(inputs, source_member_index=source, target_member_index=target)
    np.testing.assert_array_equal(result.arrays['source_obs_index'], source[solver_result.source_indices])
    np.testing.assert_array_equal(result.arrays['target_obs_index'], target[solver_result.target_indices])
    for side, expected in [('source', solver_result.source_mass), ('target', solver_result.target_mass)]:
        values = result.arrays[f'{side}_transport_mass']
        np.testing.assert_array_equal(values, expected.astype(np.float32))
        assert values.sum(dtype=np.float64) == pytest.approx(result.arrays['transport_mass'])
    np.testing.assert_array_equal(result.arrays['pair_weight'], np.full(4, .25, dtype=np.float32))
    assert result.diagnostics['solver_converged'] is True
    assert result.diagnostics['termination_reason'] == 'tolerance_reached'


@pytest.mark.parametrize('status', [False, None, 'false', 1])
def test_dispatch_rejects_unverified_convergence_before_sampling(inputs, solver_result, status):
    """Reject failed or missing convergence before creating sampled supervision."""
    if status is None:
        solver_result.diagnostics.pop('solver_converged')
    else:
        solver_result.diagnostics['solver_converged'] = status
    def forbidden(*args, **kwargs):
        pytest.fail('An unverified transport plan must never be sampled')
    solver_result.sample_pairs = forbidden
    with pytest.raises(RuntimeError, match='converge'):
        run_transport(inputs)


@pytest.mark.parametrize('attribute,value', [
    ('source_indices', np.array([-1, 0, 1, 2])),
    ('source_indices', np.array([0, 1, 2, 3])),
    ('target_indices', np.array([0, 1, 2, 4])),
    ('source_indices', np.array([0., 1., 2., 0.])),
    ('source_indices', np.array([[0, 1, 2, 0]])),
    ('source_indices', np.array([0, 1, 2])),
    ('transport_mass', np.nan), ('transport_mass', np.inf), ('transport_mass', 0.),
    ('transport_mass', -1.), ('transport_mass', np.array([1.])),
    ('source_mass', np.array([.2, .8])),
    ('source_mass', np.array([-.1, .4, .7])),
    ('source_mass', np.array([np.nan, .3, .7])),
    ('source_mass', np.array([.1, .2, .3])),
    ('target_mass', np.array([.1, .2, .3, np.inf])),
    ('target_mass', np.array([.1, .2, .3, .5]))])
def test_dispatch_rejects_invalid_solver_outputs(inputs, solver_result, attribute, value):
    """Reject malformed solver outputs before writing transport supervision."""
    setattr(solver_result, attribute, value)
    with pytest.raises(RuntimeError, match='transport|sampled indices'):
        run_transport(inputs)


def test_dispatch_rejects_marginal_overflow_in_storage(inputs, solver_result):
    """Reject finite solver masses that cannot survive the established float32 storage format."""
    solver_result.transport_mass = 1e40
    solver_result.source_mass = np.array([.2, .3, .5]) * 1e40
    solver_result.target_mass = np.array([.1, .2, .3, .4]) * 1e40
    with pytest.raises(RuntimeError, match='stored source'):
        run_transport(inputs)


@pytest.mark.parametrize('bad_output', ['negative_index', 'unnormalized_marginal', 'nonconverged'])
def test_whole_dispatch_validates_solver_outputs(inputs, monkeypatch, bad_output):
    """Validate sparse solver indices, normalized marginals, and its existing convergence requirement."""
    from field.transport import sparse_uot
    result = SimpleNamespace(source_local_index=np.array([0, 2, 2, 1]),
        target_local_index=np.array([3, 0, 2, 1]), transport_mass=2.,
        row_mass=np.array([.2, .3, .5]), col_mass=np.array([.1, .2, .3, .4]),
        stats={'sinkhorn_converged': True})
    if bad_output == 'negative_index':
        result.source_local_index[0] = -1
    elif bad_output == 'unnormalized_marginal':
        result.row_mass *= 2
    else:
        result.stats['sinkhorn_converged'] = False
    monkeypatch.setattr(sparse_uot, 'solve_sparse_whole_slice_uot', lambda *args, **kwargs: result)
    with pytest.raises(RuntimeError, match='sampled indices|marginal|did not converge'):
        compute_unit_transport(*inputs, unit_id='whole', unit_level='whole', split='train',
                               config=TransportConfig(n_pairs=4))


@pytest.fixture
def cache_result():
    """Provide a small serializable transport payload with complete input identities."""
    identity = {key: 'hash' for key in ('membership', 'normalization', 'source_frame', 'target_frame',
                                      'eligibility', 'encoder', 'source_embedding', 'target_embedding')}
    result = UnitTransport({'source_obs_index': np.array([1, 2]), 'unit_id': np.asarray('unit')},
                           {'transport_mass': 1.}, {'solver': 'fixture', 'version': 'contract'})
    return result, identity


def test_cache_rejects_changed_payload(tmp_path, cache_result):
    """Detect changed array bytes even when their input signature remains unchanged."""
    result, identity = cache_result
    path = tmp_path / 'pairs.npz'
    save_transport_cache(path, result, input_identity=identity)
    restored = load_transport_cache(path, input_identity=identity, protocol=result.protocol)
    np.testing.assert_array_equal(restored.arrays['source_obs_index'], [1, 2])
    np.savez_compressed(path, source_obs_index=np.array([-999, 888]))
    with pytest.raises(ValueError, match='checksum'):
        load_transport_cache(path, input_identity=identity, protocol=result.protocol)


@pytest.mark.parametrize('flag', ['solver_converged', 'sinkhorn_converged'])
def test_failed_coupling_is_never_published(tmp_path, cache_result, flag):
    """Refuse explicitly failed couplings before creating any cache files."""
    result, identity = cache_result
    result.diagnostics[flag] = False
    with pytest.raises((ValueError, RuntimeError), match='converg'):
        save_transport_cache(tmp_path / 'pairs.npz', result, input_identity=identity)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('solver,flag', [('ScalableUFGWPairBuilder', 'solver_converged'),
    ('whole_slice_sparse_uot', 'sinkhorn_converged')])
def test_current_protocol_requires_verified_convergence(tmp_path, cache_result, solver, flag):
    """Require explicit successful convergence for caches created by the current protocol."""
    from field.transport.dispatch import PROTOCOL_VERSION
    result, identity = cache_result
    result.protocol.update(version=PROTOCOL_VERSION, solver=solver)
    path = tmp_path / 'pairs.npz'
    with pytest.raises((ValueError, RuntimeError), match='converg'):
        save_transport_cache(path, result, input_identity=identity)
    result.diagnostics[flag] = True
    save_transport_cache(path, result, input_identity=identity)
    metadata_path = path.with_suffix('.json')
    metadata = json.loads(metadata_path.read_text())
    metadata['diagnostics'].pop(flag)
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises((ValueError, RuntimeError), match='converg'):
        load_transport_cache(path, input_identity=identity, protocol=result.protocol)


@pytest.mark.parametrize('flag', ['solver_converged', 'sinkhorn_converged'])
def test_failed_archived_coupling_is_not_loaded_as_supervision(tmp_path, cache_result, flag):
    """Reject archived numerical failures even when their cache checksums are valid."""
    result, identity = cache_result
    path = tmp_path / 'pairs.npz'
    save_transport_cache(path, result, input_identity=identity)
    metadata_path = path.with_suffix('.json')
    metadata = json.loads(metadata_path.read_text())
    metadata['diagnostics'][flag] = False
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises((ValueError, RuntimeError), match='converg'):
        load_transport_cache(path, input_identity=identity, protocol=result.protocol)


@pytest.mark.parametrize('changed', ['protocol', 'input_identity', 'missing_checksum'])
def test_cache_rejects_inconsistent_sidecar(tmp_path, cache_result, changed):
    """Check sidecar content instead of trusting its stored signature alone."""
    result, identity = cache_result
    path = tmp_path / 'pairs.npz'
    save_transport_cache(path, result, input_identity=identity)
    metadata_path = path.with_suffix('.json')
    metadata = json.loads(metadata_path.read_text())
    if changed == 'protocol':
        metadata['transport_protocol']['solver'] = 'other'
    elif changed == 'input_identity':
        metadata['input_identity']['membership'] = 'other'
    else:
        metadata.pop('payload_sha256')
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='identity differs|checksum'):
        load_transport_cache(path, input_identity=identity, protocol=result.protocol)


@pytest.mark.parametrize('overwrite', [False, True])
@pytest.mark.parametrize('failure', ['diagnostics', 'npz_write', 'publish_metadata'])
def test_cache_failed_save_preserves_previous_files(tmp_path, cache_result, monkeypatch, overwrite, failure):
    """Leave no partial cache or temporary files when staging or publication fails."""
    from field.transport import dispatch
    result, identity = cache_result
    path = tmp_path / 'pairs.npz'
    if overwrite:
        save_transport_cache(path, result, input_identity=identity)
    before = {file.name: file.read_bytes() for file in tmp_path.iterdir()}
    result.arrays['source_obs_index'] = np.array([99, 88])
    if failure == 'diagnostics':
        result.diagnostics['solver_final_error'] = float('nan')
    elif failure == 'npz_write':
        def fail_write(destination, **arrays):
            """Simulate a failed write after a partial payload reaches the temporary file."""
            Path(destination).write_bytes(b'partial payload')
            raise OSError('injected npz failure')
        monkeypatch.setattr(dispatch.np, 'savez_compressed', fail_write)
    else:
        operation = 'replace' if overwrite else 'link'
        original = getattr(dispatch.os, operation)
        def fail_publication(source, destination, **kwargs):
            """Fail the metadata commit after the array payload has been published."""
            if Path(destination) == path.with_suffix('.json') and Path(source).suffix == '.json':
                raise OSError('injected metadata publication failure')
            return original(source, destination, **kwargs)
        monkeypatch.setattr(dispatch.os, operation, fail_publication)
    with pytest.raises((ValueError, OSError)):
        save_transport_cache(path, result, input_identity=identity, overwrite=overwrite)
    after = {file.name: file.read_bytes() for file in tmp_path.iterdir()}
    assert after == before


def test_cache_successful_overwrite_updates_both_files(tmp_path, cache_result):
    """Publish matching new arrays and metadata while removing all staging files."""
    result, identity = cache_result
    path = tmp_path / 'pairs.npz'
    save_transport_cache(path, result, input_identity=identity)
    result.arrays['source_obs_index'] = np.array([3, 4])
    result.diagnostics['transport_mass'] = 2.
    save_transport_cache(path, result, input_identity=identity, overwrite=True)
    restored = load_transport_cache(path, input_identity=identity, protocol=result.protocol)
    np.testing.assert_array_equal(restored.arrays['source_obs_index'], [3, 4])
    assert restored.diagnostics['transport_mass'] == 2.
    assert {file.name for file in tmp_path.iterdir()} == {'pairs.npz', 'pairs.json'}
