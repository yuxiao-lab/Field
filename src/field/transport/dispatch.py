"""Current mouse/human unit transport, including the whole-unit special case."""
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import metadata as import_metadata
from pathlib import Path
import hashlib
import json
import os
import tempfile

import numpy as np

from ..common.io import cache_signature, sha256

PROTOCOL_VERSION = 'mouse_parent_ufgw_beta8_wxy05_structmax_whole_gene03_log_v2'
WHOLE_OT_PARAMETERS = dict(n_pairs=32768, reg=.03, reg_m=1., spatial_weight=5.,
    gene_weight=.3, spatial_align_method='affine_rbf', n_neighbors=32, projection_dim=32,
    scale_samples=65536, max_iter=200, tolerance=1e-4, n_jobs=2)
UFGW_PARAMETERS = dict(gene_weight=1., direct_xy_weight=.5, fgw_structure_weight=8.,
    unbalanced_weight=1., entropy_reg=.03, spatial_align_method='affine_rbf',
    cost_scale_percentile=50., structure_scale_percentile=100., max_dense_cells=2000,
    max_dense_entries=4000000, n_landmarks=512, landmark_projection_dim=32,
    max_iter=100, tolerance=1e-5, max_iter_ot=300, tolerance_ot=1e-6,
    unbalanced_solver='sinkhorn_log',
    retry_iteration_limits=((100, 300), (300, 1000), (1000, 3000)))
_CACHE_IDENTITIES = {'membership', 'normalization', 'source_frame', 'target_frame',
                     'eligibility', 'encoder', 'source_embedding', 'target_embedding'}


def _integer(value, name, minimum, maximum):
    """Validate an integer without silently truncating or wrapping it."""
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or not minimum <= value <= maximum):
        raise ValueError(f'{name} must be an integer in [{minimum}, {maximum}]')
    return int(value)


@dataclass(frozen=True)
class TransportConfig:
    n_pairs: int = 32768
    seed_base: int = 42
    whole_parameters: dict = field(default_factory=lambda: dict(WHOLE_OT_PARAMETERS))
    ufgw_parameters: dict = field(default_factory=lambda: dict(UFGW_PARAMETERS))

    def __post_init__(self):
        """Validate transport counts, seeds, and parameter override mappings."""
        _integer(self.n_pairs, 'n_pairs', 1, np.iinfo(np.intp).max)
        _integer(self.seed_base, 'seed_base', 0, np.iinfo(np.uint32).max)
        if not all(isinstance(value, Mapping) for value in (self.whole_parameters, self.ufgw_parameters)):
            raise ValueError('Solver parameter overrides must be mappings')


@dataclass
class UnitTransport:
    arrays: dict
    diagnostics: dict
    protocol: dict


def unit_seed(unit_id, seed_base=42):
    """Derive the reproducible unsigned 32-bit seed for a unit."""
    seed_base = _integer(seed_base, 'seed_base', 0, np.iinfo(np.uint32).max)
    return (seed_base + int(hashlib.sha1(str(unit_id).encode()).hexdigest()[:8], 16)) % 2**32



def _dependency_versions():
    """Identify numerical dependencies without importing their solver modules."""
    versions = {}
    for distribution in ('POT', 'numpy', 'scipy', 'scikit-learn', 'pynndescent'):
        try:
            versions[distribution] = import_metadata.version(distribution)
        except import_metadata.PackageNotFoundError:
            versions[distribution] = 'not-installed'
    return versions


def transport_protocol(unit_level, seed, config=None):
    """Record complete active solver parameters and implementation identities."""
    config = config or TransportConfig()
    seed = _integer(seed, 'seed', 0, np.iinfo(np.uint32).max)
    whole = unit_level in ('whole', 'whole_slice')
    params = dict(WHOLE_OT_PARAMETERS if whole else UFGW_PARAMETERS)
    params.update(config.whole_parameters if whole else config.ufgw_parameters)
    if whole:
        params['n_pairs'] = int(config.n_pairs)
    return dict(version=PROTOCOL_VERSION, seed=seed,
        seed_rule=f'({config.seed_base} + int(SHA1(unit_id)[:8],16)) mod 2**32',
        solver='whole_slice_sparse_uot' if whole else 'ScalableUFGWPairBuilder',
        numerical_backend=('field_sparse_log_uot' if whole else
            'field_log_ufgw_float64' if params.get('unbalanced_solver') == 'sinkhorn_log'
            else 'pot_fused_unbalanced_gromov_wasserstein'),
        solver_parameters=params, n_pairs=int(config.n_pairs),
        nonwhole_mass_mode='cell_count_ratio',
        marginal_storage='empirical_from_sampled_pairs' if whole else 'solver_transported_masses',
        dependency_versions=_dependency_versions(),
        implementation_sha256={name: sha256(Path(__file__).with_name(name))
            for name in ('geometry.py', 'pair_builders.py', 'sparse_uot.py', 'dispatch.py', 'log_ufgw.py')})


def _real_array(values, name):
    """Require finite real numeric arrays before entering numerical solvers."""
    values = np.asarray(values)
    if (not np.issubdtype(values.dtype, np.number)
            or np.issubdtype(values.dtype, np.complexfloating)
            or not np.isfinite(values).all()):
        raise ValueError(f'{name} must contain finite real numbers')
    return values


def _sampled_indices(values, n_cells, n_pairs, name):
    """Validate sampled local indices before indexing or counting them."""
    values = np.asarray(values)
    if (values.shape != (n_pairs,) or not np.issubdtype(values.dtype, np.integer)
            or np.any(values < 0) or np.any(values >= n_cells)):
        raise RuntimeError(f'Invalid {name} sampled indices from transport solver')
    return values.astype(np.int64, copy=False)


def _transport_mass(value):
    """Require a finite positive scalar transport mass from the solver."""
    value = np.asarray(value)
    if (value.shape != () or not np.issubdtype(value.dtype, np.number)
            or np.issubdtype(value.dtype, np.complexfloating)
            or not np.isfinite(value) or value <= 0):
        raise RuntimeError('Invalid transport population or mass')
    return float(value)


def _marginal(values, n_cells, mass, name, *, stored=False):
    """Require finite nonnegative marginals with the declared total mass."""
    values = np.asarray(values)
    if (values.shape != (n_cells,) or not np.issubdtype(values.dtype, np.number)
            or np.issubdtype(values.dtype, np.complexfloating)
            or not np.isfinite(values).all() or np.any(values < 0)):
        raise RuntimeError(f'Invalid {name} transport marginal')
    if not np.isclose(values.sum(dtype=np.float64), mass, rtol=1e-5 if stored else 1e-6, atol=0):
        raise RuntimeError(f'{name} transport marginal does not sum to transport mass')
    return values


def compute_unit_transport(q0, q1, s0, s1, *, unit_id, unit_level,
                           cluster_id='', split, source_member_index=None,
                           target_member_index=None, config=None):
    """Build validated train/val pair caches with full-section member indices."""
    if split not in ('train', 'val'):
        raise ValueError('Only train/val units may enter transport supervision')
    is_grid = (isinstance(unit_level, str) and unit_level.startswith('grid')
               and unit_level[4:].isdigit() and int(unit_level[4:]) >= 1)
    if unit_level not in ('whole', 'whole_slice', 'cluster', 'single', 'composite', 'multi') and not is_grid:
        raise ValueError(f'Unknown unit_level: {unit_level!r}')
    config = config or TransportConfig()
    q0, q1, s0, s1 = [_real_array(value, name) for value, name in
                       zip((q0, q1, s0, s1), ('q0', 'q1', 's0', 's1'))]
    if (q0.ndim != 2 or q1.ndim != 2 or q0.shape[1] != q1.shape[1]
            or not q0.shape[1] or s0.shape != (len(q0), 2) or s1.shape != (len(q1), 2)
            or not len(q0) or not len(q1)):
        raise ValueError('Expected nonempty q0/q1 with a shared nonzero feature dimension and n×2 coordinates')
    if any(np.any(np.all(q == 0, axis=1)) for q in (q0, q1)):
        raise ValueError('Transport embeddings must not contain zero-norm rows')
    members = []
    for values, n in ((source_member_index, len(q0)), (target_member_index, len(q1))):
        values = np.arange(n) if values is None else np.asarray(values)
        if (values.shape != (n,) or not np.issubdtype(values.dtype, np.integer)
                or np.any(values < 0) or np.any(values > np.iinfo(np.int32).max)
                or len(np.unique(values)) != n):
            raise ValueError('Member indices must be unique nonnegative int32-compatible integers aligned to unit rows')
        members.append(values)
    i0, i1 = members
    seed = unit_seed(unit_id, config.seed_base)
    protocol = transport_protocol(unit_level, seed, config)
    if unit_level in ('whole', 'whole_slice'):
        from .sparse_uot import solve_sparse_whole_slice_uot
        result = solve_sparse_whole_slice_uot(np.c_[s0, q0], np.c_[s1, q1],
                    seed=seed, **protocol['solver_parameters'])
        a = _sampled_indices(result.source_local_index, len(i0), config.n_pairs, 'source')
        b = _sampled_indices(result.target_local_index, len(i1), config.n_pairs, 'target')
        mass = _transport_mass(result.transport_mass)
        for name, n in (('row_mass', len(i0)), ('col_mass', len(i1))):
            if hasattr(result, name):
                _marginal(getattr(result, name), n, 1., name)
        rm = np.bincount(a, minlength=len(i0)).astype(np.float64) / config.n_pairs * mass
        cm = np.bincount(b, minlength=len(i1)).astype(np.float64) / config.n_pairs * mass
        qa = dict(result.stats)
        qa['whole_slice_marginal_storage'] = 'empirical_from_sampled_pairs'
        if not qa.get('sinkhorn_converged', False):
            raise RuntimeError('Whole-unit sparse UOT did not converge')
    else:
        from .pair_builders import ScalableUFGWPairBuilder
        result = ScalableUFGWPairBuilder(**protocol['solver_parameters'], random_state=seed).build(
            q0, q1, s0, s1, np.full(len(i0), 1 / len(i0)),
            np.full(len(i1), 1 / len(i0)), unit_id=str(unit_id), cluster_id=str(cluster_id))
        if result.diagnostics.get('solver_converged') is not True:
            raise RuntimeError('Unit U-FGW transport did not converge; no pairs were sampled')
        a, b = result.sample_pairs(config.n_pairs, np.random.default_rng(seed))
        a = _sampled_indices(a, len(i0), config.n_pairs, 'source')
        b = _sampled_indices(b, len(i1), config.n_pairs, 'target')
        mass = _transport_mass(result.transport_mass)
        rm, cm, qa = np.asarray(result.source_mass), np.asarray(result.target_mass), dict(result.diagnostics)
    rm = _marginal(rm, len(i0), mass, 'source')
    cm = _marginal(cm, len(i1), mass, 'target')
    with np.errstate(over='ignore', under='ignore'):
        rm, cm = rm.astype(np.float32), cm.astype(np.float32)
    _marginal(rm, len(i0), mass, 'stored source', stored=True)
    _marginal(cm, len(i1), mass, 'stored target', stored=True)
    arrays = dict(source_obs_index=i0[a].astype(np.int32), target_obs_index=i1[b].astype(np.int32),
        source_member_index=i0.astype(np.int32), target_member_index=i1.astype(np.int32),
        source_transport_mass=rm, target_transport_mass=cm,
        pair_weight=np.full(config.n_pairs, 1 / config.n_pairs, dtype=np.float32),
        transported_source_mass=rm.copy(), received_target_mass=cm.copy(),
        transport_mass=np.asarray(mass), unit_id=np.asarray(str(unit_id)))
    return UnitTransport(arrays, qa, protocol)


def _temporary_path(directory, suffix):
    """Reserve a temporary cache path beside its final destination."""
    with tempfile.NamedTemporaryFile(dir=directory, suffix=suffix, delete=False) as stream:
        return Path(stream.name)


def _publish_cache(staged, *, overwrite):
    """Publish staged cache files and roll back earlier publications on failure."""
    backups, published = {}, []
    try:
        if overwrite:
            for destination in staged:
                if destination.exists() or destination.is_symlink():
                    backup = _temporary_path(destination.parent, '.backup')
                    backups[destination] = backup
                    backup.unlink()
                    os.link(destination, backup, follow_symlinks=False)
        for destination, temporary in staged.items():
            if overwrite:
                os.replace(temporary, destination)
            else:
                os.link(temporary, destination)
            published.append(destination)
    except BaseException:
        for destination in reversed(published):
            if destination in backups:
                os.replace(backups[destination], destination)
            else:
                destination.unlink(missing_ok=True)
        raise
    finally:
        for temporary in (*staged.values(), *backups.values()):
            temporary.unlink(missing_ok=True)


def save_transport_cache(path, result, *, input_identity, overwrite=False):
    """Stage checksummed arrays and metadata before publishing a recoverable cache pair."""
    if not isinstance(input_identity, Mapping) or not _CACHE_IDENTITIES.issubset(input_identity):
        missing = _CACHE_IDENTITIES - set(input_identity) if isinstance(input_identity, Mapping) else _CACHE_IDENTITIES
        raise ValueError(f'Missing cache identities: {sorted(missing)}')
    _check_cached_convergence(result.diagnostics, result.protocol)
    path = Path(path)
    metadata = path.with_suffix('.json')
    if path == metadata:
        raise ValueError('Transport array path must differ from its .json metadata path')
    if not overwrite and (path.exists() or metadata.exists() or path.is_symlink() or metadata.is_symlink()):
        raise FileExistsError(path)
    signature = cache_signature(dict(inputs=input_identity, protocol=result.protocol))
    # Validate JSON before creating or replacing any files.
    record = dict(input_signature=signature, input_identity=input_identity,
                  transport_protocol=result.protocol, diagnostics=result.diagnostics)
    json.dumps(record, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = {}
    try:
        temporary = _temporary_path(path.parent, '.npz')
        staged[path] = temporary
        np.savez_compressed(temporary, **result.arrays)
        record['payload_sha256'] = sha256(temporary)
        staged[metadata] = _temporary_path(path.parent, '.json')
        staged[metadata].write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        _publish_cache(staged, overwrite=overwrite)
    finally:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)
    return path


def load_transport_cache(path, *, input_identity, protocol):
    """Load a cache only when its inputs, sidecar protocol, and payload checksum agree."""
    path = Path(path)
    metadata = json.loads(path.with_suffix('.json').read_text())
    expected = cache_signature(dict(inputs=input_identity, protocol=protocol))
    recorded = cache_signature(dict(inputs=metadata.get('input_identity'), protocol=metadata.get('transport_protocol')))
    if metadata.get('input_signature') != expected or recorded != expected:
        raise ValueError('Transport cache identity differs from requested inputs/protocol')
    if not metadata.get('payload_sha256') or sha256(path) != metadata['payload_sha256']:
        raise ValueError('Transport cache payload checksum differs from its metadata')
    _check_cached_convergence(metadata['diagnostics'], metadata['transport_protocol'])
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    return UnitTransport(arrays, metadata['diagnostics'], metadata['transport_protocol'])


def _check_cached_convergence(diagnostics, protocol):
    """Reject failed solver records before cache publication or training reuse."""
    whole = protocol.get('solver') == 'whole_slice_sparse_uot'
    key = 'sinkhorn_converged' if whole else 'solver_converged'
    strict = protocol.get('version') == PROTOCOL_VERSION
    value = diagnostics.get(key)
    failed = any(diagnostics.get(flag) is False for flag in ('solver_converged', 'sinkhorn_converged'))
    if failed or (strict and value is not True):
        raise ValueError('Transport cache does not record successful solver convergence')
