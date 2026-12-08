"""Human vocabulary alignment and explicitly train-fitted technology means."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import sparse

def _validate_counts(counts):
    values = counts.data if sparse.issparse(counts) else np.asarray(counts)
    if not np.isfinite(values).all() or (values < 0).any() or not np.allclose(values, np.rint(values), atol=1e-5, rtol=0):
        raise ValueError('Expected finite nonnegative raw integer counts')

def _mean_digest(mean):
    return hashlib.sha256(np.ascontiguousarray(mean, dtype=np.float64).tobytes()).hexdigest()

def align_human_counts(counts, gene_names, mapping, *, min_cells=60):
    """Aggregate mapped human counts into 20,310 columns and filter genes without dropping cells."""
    names = list(map(str, gene_names))
    if len(set(names)) != len(names):
        raise ValueError('Source gene IDs must be unique')
    if len(counts.shape) != 2 or counts.shape[1] != len(names) or counts.shape[0] == 0:
        raise ValueError('Counts shape does not match source genes or has no cells')
    if isinstance(min_cells, (bool, np.bool_)) or not isinstance(min_cells, (int, np.integer)) or min_cells < 1:
        raise ValueError('min_cells must be a positive integer')
    _validate_counts(counts)
    records = mapping.to_dict('records') if hasattr(mapping, 'to_dict') else mapping
    lookup = {}
    for record in records:
        name, token = str(record['gene']), int(record['token_id'])
        if name in lookup:
            raise ValueError(f'Duplicate mapping record: {name}')
        if token != -1 and not 30 <= token < 20340:
            raise ValueError(f'Invalid Nicheformer gene token {token}')
        lookup[name] = token
    if set(names) - set(lookup):
        raise ValueError('Mapping must explicitly include every source gene, including unmatched genes')
    tokens = np.asarray([lookup[g] for g in names], dtype=np.int64)
    cols = np.flatnonzero(tokens >= 30)
    conversion = sparse.csr_matrix((np.ones(len(cols)), (cols, tokens[cols]-30)), shape=(len(names), 20310))
    aligned = (sparse.csr_matrix(counts) @ conversion).astype(np.float32).tocsr()
    keep = np.asarray((aligned > 0).sum(0)).ravel() >= min_cells
    aligned = aligned.multiply(keep[None, :]).tocsr()
    aligned.eliminate_zeros()
    aligned.sort_indices()
    if (np.asarray(aligned.sum(1)).ravel() <= 0).any():
        raise ValueError('At least one cell has no encoder genes after per-section gene QC')
    return aligned

def fit_technology_mean(sections, *, section_splits, block_size=1024):
    """Fit frozen detected-cell CP10K means from each complete training section exactly once."""
    if isinstance(block_size, (bool, np.bool_)) or not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    total = np.zeros(20310, dtype=np.float64)
    detected = np.zeros(20310, dtype=np.int64)
    seen, cell_counts = set(), {}
    for sample_id, counts in sections:
        sample_id = str(sample_id)
        if not sample_id.strip() or '\n' in sample_id or '\r' in sample_id or sample_id in seen:
            raise ValueError('Section IDs must be nonempty and supplied exactly once')
        if section_splits.get(sample_id) != 'train':
            raise ValueError(f'Technology-mean fitting requires train-only sections: {sample_id}')
        seen.add(sample_id)
        counts = sparse.csr_matrix(counts, copy=True)
        if counts.shape[1] != 20310 or not counts.shape[0]:
            raise ValueError('Expected nonempty aligned counts with 20,310 gene columns')
        _validate_counts(counts)
        counts.eliminate_zeros()
        counts.sum_duplicates()
        cell_counts[sample_id] = int(counts.shape[0])
        for start in range(0, counts.shape[0], block_size):
            a = counts[start:start+block_size].astype(np.float64)
            library = np.asarray(a.sum(1)).ravel()
            if (library <= 0).any():
                raise ValueError('Cannot fit technology mean from empty encoder cells')
            a.data *= np.repeat(10000 / library, np.diff(a.indptr))
            total += np.asarray(a.sum(0)).ravel()
            detected += np.bincount(a.indices, minlength=20310)
    if not seen:
        raise ValueError('No training sections supplied')
    mean = np.divide(total, detected, out=np.zeros_like(total), where=detected > 0)
    metadata = {'fit_split': 'train', 'fit_sample_ids': sorted(seen), 'fit_cell_counts': cell_counts,
                'normalization': 'CP10K / detected-cell technology mean',
                'vocabulary_size': 20310, 'frozen': True, 'mean_sha256': _mean_digest(mean),
                'source_scope': 'unique complete QC training sections'}
    return mean, metadata

def validate_technology_mean(technology_mean, metadata):
    """Validate a frozen human technology mean and its recorded training provenance without refitting."""
    mean = np.load(technology_mean, allow_pickle=False) if isinstance(technology_mean, (str, Path)) else np.asarray(technology_mean)
    if mean.shape != (20310,) or not np.isfinite(mean).all() or (mean < 0).any():
        raise ValueError('Technology mean must be a finite nonnegative vector of length 20,310')
    if isinstance(metadata, (str, Path)):
        metadata = json.loads(Path(metadata).read_text())
    if not isinstance(metadata, dict):
        raise ValueError('Human encoding requires explicit technology-mean training provenance')
    metadata = dict(metadata)
    samples = metadata.get('fit_sample_ids')
    if metadata.get('fit_split') != 'train' or metadata.get('frozen') is not True or not isinstance(samples, list) or not samples:
        raise ValueError('Technology mean must be frozen and record its training sample IDs')
    if any(not isinstance(s, str) or not s.strip() or '\n' in s or '\r' in s for s in samples) or len(samples) != len(set(samples)):
        raise ValueError('Technology mean training sample IDs must be unique and nonempty')
    digest = _mean_digest(mean)
    if 'mean_sha256' in metadata and metadata['mean_sha256'] != digest:
        raise ValueError('Technology mean does not match its recorded hash')
    metadata['mean_sha256'] = digest
    metadata.setdefault('normalization', 'CP10K / detected-cell technology mean')
    metadata['vocabulary_size'] = 20310
    return mean, metadata
