"""Load existing evaluation references by explicit paths, never experiment discovery."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from ..common.io import sha256
from .reference import EvaluationReference, _validate_integer, _validate_reference


@dataclass(frozen=True)
class FrozenReferenceConfig:
    """Identify frozen artifacts and the complete populations used for cell counts."""

    pair_key: str
    truth_directory: str
    nfs_directory: str
    n_source_total: int
    n_target_total: int
    truth_reference_sha256: str
    nfs_reference_sha256: str
    sampling_key: str
    population_definition: str
    # Prediction sampling cap does not resize the stored truth arrays.
    cell_cap: int = 15000
    min_genes: int = 60
    min_cells: int = 60


def load_frozen_reference(config):
    """Load hash-checked truth artifacts with explicit full counts and manifest-relative paths."""
    if isinstance(config, (str, Path)):
        path = Path(config).expanduser().resolve()
        values = json.loads(path.read_text())
        for key in ('truth_directory', 'nfs_directory'):
            resource = Path(values[key]).expanduser()
            values[key] = str(resource if resource.is_absolute() else path.parent / resource)
        config = FrozenReferenceConfig(**values)
    elif isinstance(config, dict):
        config = FrozenReferenceConfig(**config)
    if not isinstance(config, FrozenReferenceConfig):
        raise TypeError('Expected FrozenReferenceConfig, mapping, or JSON manifest path')
    for name in ('pair_key', 'sampling_key', 'population_definition'):
        value = getattr(config, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Explicit {name} must be a nonempty string')
    for name, minimum in (('n_source_total', 1), ('n_target_total', 1), ('cell_cap', 16),
                          ('min_genes', 0), ('min_cells', 0)):
        _validate_integer(name, getattr(config, name), minimum=minimum)
    truth_dir, nfs_dir = Path(config.truth_directory).expanduser(), Path(config.nfs_directory).expanduser()

    def check_hash(file, expected):
        if not isinstance(expected, str) or not expected or sha256(file) != expected:
            raise ValueError(f'Frozen reference hash mismatch: {file}')

    check_hash(truth_dir / 'reference.json', config.truth_reference_sha256)
    check_hash(nfs_dir / 'reference.json', config.nfs_reference_sha256)
    truth_metadata = json.loads((truth_dir / 'reference.json').read_text())
    nfs_metadata = json.loads((nfs_dir / 'reference.json').read_text())
    for metadata in (truth_metadata, nfs_metadata):
        if not isinstance(metadata, dict):
            raise ValueError('Frozen reference metadata must be a mapping')
        if metadata.get('pair_key', config.pair_key) != config.pair_key:
            raise ValueError('Frozen reference pair identifier differs from config')
    original_hash = nfs_metadata.get('original_reference_sha256')
    if original_hash is not None and original_hash != config.truth_reference_sha256:
        raise ValueError('Frozen NFS reference identifies a different truth reference')
    for directory, metadata, filename, key in (
            (truth_dir, truth_metadata, 'truth_samples.npz', 'truth_samples_sha256'),
            (truth_dir, truth_metadata, 'main_anchor.npz', 'main_anchor_sha256'),
            (truth_dir, truth_metadata, 'truth_DEG.npz', 'truth_DEG_sha256'),
            (nfs_dir, nfs_metadata, 'anchor.npz', 'anchor_sha256')):
        if key in metadata:
            check_hash(directory / filename, metadata[key])

    def read_arrays(path, required):
        with np.load(path, allow_pickle=False) as z:
            if not set(required) <= set(z.files):
                raise ValueError(f'Frozen artifact {path.name} is missing fields: {sorted(set(required) - set(z.files))}')
            return {key: z[key] for key in z.files}

    truth = read_arrays(truth_dir / 'truth_samples.npz', ('genes', 'source_x', 'target_x', 'target_xy'))
    main = read_arrays(truth_dir / 'main_anchor.npz', ())
    deg = read_arrays(truth_dir / 'truth_DEG.npz', ('up', 'down'))
    nfs = read_arrays(nfs_dir / 'anchor.npz', ())
    if 'genes' in deg and not np.array_equal(deg['genes'], truth['genes']):
        raise ValueError('Frozen DEG gene order differs from truth samples')
    floor, ceiling = dict(truth_metadata['floor']), dict(truth_metadata['ceiling'])
    floor['neighborhood_mmd'] = nfs_metadata['floor']['NFS']
    ceiling['neighborhood_mmd'] = nfs_metadata['ceiling']['NFS']
    reference = EvaluationReference(pair_key=config.pair_key, genes=truth['genes'],
        source_x=truth['source_x'], target_x=truth['target_x'], target_xy=truth['target_xy'],
        main_anchor=main, nfs_anchor=nfs, truth_up=deg['up'], truth_down=deg['down'],
        floor=floor, ceiling=ceiling, cell_cap=config.cell_cap,
        min_genes=config.min_genes, min_cells=config.min_cells,
        n_source_total=config.n_source_total, n_target_total=config.n_target_total,
        reference_kind='frozen', sampling_key=config.sampling_key,
        population_definition=config.population_definition,
        source_provenance=dict(truth_directory=str(truth_dir), nfs_directory=str(nfs_dir),
            truth_reference_sha256=config.truth_reference_sha256,
            nfs_reference_sha256=config.nfs_reference_sha256))
    _validate_reference(reference)
    for prefix, samples, total in (('source', len(reference.source_x), config.n_source_total),
                                    ('target', len(reference.target_x), config.n_target_total)):
        row_key, id_key = f'{prefix}_rows', f'{prefix}_cell_ids'
        if row_key in truth:
            rows = truth[row_key]
            if (rows.shape != (samples,) or rows.dtype.kind not in 'iu'
                    or np.any(rows < 0) or np.any(rows >= total)
                    or not np.all(rows[1:] > rows[:-1])):
                raise ValueError(f'Frozen {row_key} must be sorted unique integer indices within the population')
        if id_key in truth and (truth[id_key].shape != (samples,) or truth[id_key].dtype.kind not in 'US'):
            raise ValueError(f'Frozen {id_key} must match the sampled cell count')
    for metadata in (truth_metadata, nfs_metadata):
        for key, count in (('n_genes', len(reference.genes)), ('n_source', len(reference.source_x)),
                           ('n_target', len(reference.target_x)), ('n_truth_up', len(reference.truth_up)),
                           ('n_truth_down', len(reference.truth_down))):
            if key in metadata:
                _validate_integer(f'Frozen metadata {key}', metadata[key], minimum=0)
                if metadata[key] != count:
                    raise ValueError(f'Frozen metadata {key} differs from artifact count')
    return reference
