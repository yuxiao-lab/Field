"""Read paired train/validation expression with verified populations and mean caches."""
from pathlib import Path
import fcntl
import hashlib
import json
import os

import numpy as np
import pandas as pd
import torch

from field.common.io import sha256 as sha
from .cache_io import _read_audit
from .checkpoints import write_json as atomic_json
from .dataset import _index_array
from .reader import SectionReader, read_mmap_section


_PAIR_FIELDS = ('T1_h5ad', 'T2_h5ad', 'source_cache_file', 'target_cache_file',
                'T1_stage', 'T2_stage')


def _planned_pairs(plan, key):
    values = plan.get(key, [])
    if isinstance(values, (str, bytes)):
        raise ValueError(f'{key} must be a sequence of pair identifiers')
    values = list(values)
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f'{key} contains an invalid pair identifier')
    if len(set(values)) != len(values):
        raise ValueError(f'{key} contains duplicate pairs')
    return values


class PreparedEndpointStore:
    """Expose paired CP10K rows and share verified means beside canonical prepared roots."""

    def __init__(self, root, plan, decoder_checkpoint, reader_class=SectionReader, cache_dir=None):
        self.root, self.plan = Path(root), plan
        plan_path = self.root / 'PLAN.json'
        prepared_root = plan_path.resolve().parent if plan_path.is_file() else self.root
        self.mean_cache_dir = (Path(cache_dir) if cache_dir is not None else
                               prepared_root.parent / 'shared_endpoint_cache' / 'expression_means')
        checkpoint = torch.load(decoder_checkpoint, map_location='cpu', mmap=True, weights_only=False)
        genes = np.asarray(checkpoint['genes']).astype(str)
        if genes.ndim != 1 or not len(genes) or len(set(genes)) != len(genes):
            raise ValueError('Decoder genes must be a nonempty unique one-dimensional panel')
        self.genes = genes.tolist()
        self.mean = np.asarray(checkpoint['mean'], dtype=np.float32)
        self.std = np.asarray(checkpoint['std'], dtype=np.float32)
        if (self.mean.shape != genes.shape or self.std.shape != genes.shape
                or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all()
                or np.any(self.std <= 0)):
            raise ValueError('Decoder expression statistics must be finite vectors with positive scales')
        del checkpoint
        training = _planned_pairs(plan, 'training_pairs')
        validation = _planned_pairs(plan, 'validation_pairs')
        forbidden = set(_planned_pairs(plan, 'test_pairs')) | set(_planned_pairs(plan, 'heldout_pairs'))
        if not training or set(training) & set(validation) or (set(training) | set(validation)) & forbidden:
            raise ValueError('Endpoint train/validation pairs must be nonempty for train, disjoint and exclude test/heldout')
        manifest = pd.read_csv(self.root / 'views/fm_input_manifest.csv')
        required = {'pair_id', 'split', *_PAIR_FIELDS}
        if not required.issubset(manifest.columns):
            raise ValueError(f'Endpoint manifest is missing fields: {sorted(required-set(manifest.columns))}')
        if (manifest[list(required)].isna().any().any()
                or any(manifest[key].astype(str).str.strip().eq('').any() for key in required)):
            raise ValueError('Endpoint manifest contains missing pair fields')
        if not set(manifest.split) <= {'train', 'val'} or set(manifest.pair_id) & forbidden:
            raise ValueError('Endpoint manifest must exclude test/heldout populations')
        if set(manifest.loc[manifest.split.eq('train'), 'pair_id']) & set(manifest.loc[manifest.split.eq('val'), 'pair_id']):
            raise ValueError('Endpoint manifest has train/validation pair overlap')
        self.reader = reader_class(self.root, self.genes, max_sections=4)
        self.maps, self.records, self.stats = {}, [], {}
        for split, pairs in (('train', training), ('val', validation)):
            for pair in pairs:
                sections = pair.split('__')
                if len(sections) != 2 or not all(sections):
                    raise ValueError(f'Endpoint pair must identify source__target sections: {pair}')
                candidates = manifest.loc[manifest.pair_id.eq(pair) & manifest.split.eq(split)]
                if candidates.empty:
                    raise ValueError(f'Endpoint pair is absent from its manifest split: {pair}, {split}')
                if any(candidates[field].nunique(dropna=False) != 1 for field in _PAIR_FIELDS):
                    raise ValueError(f'Endpoint units disagree on parent-pair resources: {pair}')
                row = candidates.iloc[0].to_dict()
                with np.load(self.root / 'data/cache/eligibility' / f'{pair}.npz', allow_pickle=False) as saved:
                    populations = (saved['source_obs_index'], saved['target_obs_index'])
                for side, section, population in zip(('source', 'target'), sections, populations):
                    data = self.reader.get(section)
                    n_cells = len(data['library_size'])
                    ids = _index_array(population, n_cells, f'{pair}/{side} cell indices')
                    if len(ids) <= 15 or len(ids) != len(np.unique(ids)):
                        raise ValueError(f'{pair}/{side} requires more than 15 unique endpoint cells')
                    libraries = data['library_size'][ids]
                    if not np.isfinite(libraries).all() or np.any(libraries <= 0):
                        raise ValueError(f'{pair}/{side} requires finite positive library sizes')
                    eligible = read_mmap_section(self.root, section, ['eligible_' + split])['eligible_' + split]
                    if eligible.dtype != np.bool_ or eligible.shape != (n_cells,):
                        raise ValueError(f'{section}: eligibility must be a boolean vector with one entry per cell')
                    if not np.all(eligible[ids]):
                        raise ValueError('Pair cells are outside the fitting split eligible population')
                    ids.flags.writeable = False
                    mask = data['columns'] >= 0
                    mask.flags.writeable = False
                    key = f'human-endpoint://{pair}/{side}'
                    self.maps[key] = dict(section=section, indices=ids, mask=mask,
                                          pair_id=pair, split=split, side=side)
                    field = 'T1_h5ad' if side == 'source' else 'T2_h5ad'
                    row['original_' + field], row[field] = row[field], key
                row.update(source_section=sections[0], target_section=sections[1])
                self.records.append(row)
        self.table = pd.DataFrame(self.records)

    def rows(self, key, indices):
        """Read selected population positions with the original expression rounding."""
        rec = self.maps[str(key)]
        selection = _index_array(indices, len(rec['indices']), 'Endpoint row selection')
        ids = rec['indices'][selection]
        data = self.reader.get(rec['section'])
        present = data['columns'] >= 0
        block = data['counts'][ids][:, data['columns'][present]].toarray().astype(np.float32)
        block *= 10000 / data['library_size'][ids, None]
        np.log1p(block, out=block)
        values = np.zeros((len(ids), len(self.genes)), np.float16)
        values[:, present] = block
        return values.astype(np.float32)

    def slice_mean(self, key):
        """Cache means by panel, ordered population and audited expression resources."""
        key = str(key)
        if key in self.stats:
            return self.stats[key]
        rec = self.maps[key]
        n = len(rec['indices'])
        arrays, csr = self.reader.paths(rec['section'])
        array_audit, csr_audit = _read_audit(arrays), _read_audit(csr)
        identity = dict(version='original_CP10K_float16_rows_float64_block512_sum_v1',
            section=rec['section'], split=rec['split'],
            genes_sha256=hashlib.sha256(json.dumps(self.genes, separators=(',', ':')).encode()).hexdigest(),
            selected_row_indices_sha256=hashlib.sha256(rec['indices'].tobytes()).hexdigest(),
            library_size=array_audit['arrays']['library_size'],
            source_gene_order=array_audit['arrays']['genes'],
            CSR_content={name: csr_audit['arrays'][name] for name in ('data', 'indices', 'indptr', 'shape')},
            cells=n, n_genes=len(self.genes))
        expression_records = [identity['library_size'], identity['source_gene_order'], *identity['CSR_content'].values()]
        if any('sha256' not in record for record in expression_records):
            identity['legacy_sources'] = dict(arrays=array_audit['source'], csr=csr_audit['source'])
        content_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

        def calculate():
            total = np.zeros(len(self.genes), np.float64)
            for start in range(0, n, 512):
                total += self.rows(key, np.arange(start, min(start + 512, n))).sum(0, dtype=np.float64)
            result = (total / n).astype(np.float32)
            if not np.isfinite(result).all():
                raise ValueError('Endpoint expression mean is not finite')
            return result

        if self.mean_cache_dir is None:
            result = calculate()
        else:
            shared = self.mean_cache_dir / content_key
            shared.mkdir(parents=True, exist_ok=True)
            with (shared / '.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                done, value = shared / 'COMPLETE.json', shared / 'mean.npy'
                if done.exists():
                    previous = json.loads(done.read_text())
                    if previous.get('inputs') != identity or sha(value) != previous.get('mean_sha256'):
                        raise ValueError('Endpoint expression mean cache identity or SHA256 differs')
                    result = np.load(value, allow_pickle=False)
                    if result.shape != (len(self.genes),) or result.dtype != np.float32 or not np.isfinite(result).all():
                        raise ValueError('Endpoint expression mean cache has invalid shape, dtype or values')
                else:
                    result = calculate()
                    temporary = shared / f'mean.{os.getpid()}.tmp'
                    try:
                        with temporary.open('wb') as stream:
                            np.save(stream, result, allow_pickle=False)
                        temporary.replace(value)
                    finally:
                        temporary.unlink(missing_ok=True)
                    atomic_json(done, dict(inputs=identity, mean_sha256=sha(value),
                        expression_matrix_cached=False, shared_across_matching_panels_splits_and_populations=True))
        self.stats[key] = result
        return result

    def slice_stats(self, t1, t2):
        """Return ordered source/target means and the shared measured-gene mask."""
        source, target = self.maps[str(t1)], self.maps[str(t2)]
        if (source['pair_id'] != target['pair_id'] or source['split'] != target['split']
                or source['side'] != 'source' or target['side'] != 'target'):
            raise ValueError('Endpoint statistics require source and target from the same pair and split')
        mask = source['mask'] & target['mask']
        if mask.sum() < 32:
            raise ValueError('Original DE top-k loss requires at least 32 common decoder genes')
        return self.slice_mean(t1), self.slice_mean(t2), mask, len(target['indices'])

    def coordinates(self, key):
        """Return finite target coordinates in the stored population order."""
        rec = self.maps[str(key)]
        spatial = read_mmap_section(self.root, rec['section'], ['spatial'])['spatial']
        if spatial.shape != (len(self.reader.get(rec['section'])['library_size']), 2):
            raise ValueError('Endpoint spatial coordinates must have two columns and one row per cell')
        result = np.asarray(spatial[rec['indices']], np.float32)
        if not np.isfinite(result).all():
            raise ValueError('Endpoint spatial coordinates must be finite')
        return result

    def indices(self, key):
        return self.maps[str(key)]['indices']

    def resource_identity(self):
        """Bind endpoint row order, pair resources and decoder panel statistics."""
        digest = hashlib.sha256()
        digest.update(self.table.to_json(orient='records').encode())
        digest.update(json.dumps(self.genes, separators=(',', ':')).encode())
        digest.update(self.mean.tobytes())
        digest.update(self.std.tobytes())
        for key, rec in sorted(self.maps.items()):
            digest.update(key.encode())
            digest.update(rec['indices'].tobytes())
            for directory in self.reader.paths(rec['section']):
                digest.update((directory / 'COMPLETE.json').read_bytes())
        return digest.hexdigest()
