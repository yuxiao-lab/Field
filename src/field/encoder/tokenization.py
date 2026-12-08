"""Preserve distinct mouse raw-count and official human technology-normalized token rankings."""

def _tokenize(counts,tokens,max_length):
    """Rank positive mouse counts stably in source-column order after sparse canonicalization."""
    import numpy as np
    import torch
    from ._integrity import canonical_counts
    counts=canonical_counts(counts)
    ids=np.zeros((counts.shape[0],max_length),dtype=np.int64)
    mask=np.zeros(ids.shape,dtype=bool)
    ids[:,:3]=[6,0,4];mask[:,0]=True;mask[:,2]=True
    for i in range(counts.shape[0]):
        row=counts.getrow(i);nonzero,values=row.indices,row.data
        if len(nonzero):
            order=np.argsort(-values,kind='stable')[:max_length-3]
            ranked=tokens[nonzero[order]]
            ids[i,3:3+len(ranked)]=ranked;mask[i,3:3+len(ranked)]=True
    return torch.from_numpy(ids),torch.from_numpy(mask)


import numpy as np
from scipy.sparse import issparse
from sklearn.utils import sparsefuncs
from functools import lru_cache

def sf_normalize(X):
    """Normalize the input matrix to a scale of 10000."""
    X = X.copy()
    counts = np.array(X.sum(axis=1))
    # avoid zero devision error
    counts += counts == 0.
    # normalize to 10000. counts
    scaling_factor = 10000. / counts

    if issparse(X):
        sparsefuncs.inplace_row_scale(X, scaling_factor)
    else:
        np.multiply(X, scaling_factor.reshape((-1, 1)), out=X)

    return X

def _sub_tokenize_data(x: np.array, max_seq_len: int = -1, aux_tokens: int = 30):
    """Tokenize the input gene vector"""
    scores_final = np.empty((x.shape[0], max_seq_len if max_seq_len > 0 else x.shape[1]))
    for i, cell in enumerate(x):
        nonzero_mask = np.nonzero(cell)[0]
        sorted_indices = nonzero_mask[np.argsort(-cell[nonzero_mask])][:max_seq_len] 
        sorted_indices = sorted_indices + aux_tokens # we reserve some tokens for padding etc (just in case)
        if max_seq_len:
            scores = np.zeros(max_seq_len, dtype=np.int32)
        else:
            scores = np.zeros_like(cell, dtype=np.int32)
        scores[:len(sorted_indices)] = sorted_indices.astype(np.int32)

        scores_final[i, :] = scores

    return scores_final


@lru_cache(maxsize=1)
def _human_ranker():
    # The official implementation is Numba compiled. Keep its sorting/tie
    # behavior rather than silently replacing it with NumPy's Python path.
    import numba
    return numba.jit(nopython=True, nogil=True)(_sub_tokenize_data)


def tokenize_human(counts, technology_mean, max_length=1500):
    """Official human [5, 0, 4] context and CP10K/technology-mean ranking."""
    import torch
    if max_length != 1500:
        raise ValueError('The audited human tokenizer requires max_length=1500')
    values = counts.toarray() if issparse(counts) else np.asarray(counts)
    if values.ndim != 2 or values.shape[1] != 20310:
        raise ValueError('Human counts must have the official 20,310 gene columns')
    mean = np.asarray(technology_mean)
    if mean.shape != (20310,) or not np.isfinite(mean).all() or (mean < 0).any():
        raise ValueError('Invalid technology mean')
    safe = mean + (mean == 0)
    # Canonical human counts are float32, as in the original preparation.
    normalized = sf_normalize(values.astype(np.float32, copy=False)) / safe[None, :]
    ranked = _human_ranker()(normalized, 1497, 30).astype(np.int64)
    ids = np.column_stack([np.tile([5, 0, 4], (len(values), 1)), ranked])
    return torch.from_numpy(ids), torch.from_numpy(ids != 0)
