"""Array contracts shared by encoding, transport, training and prediction."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class EncodedSlice:
    obs_names: np.ndarray
    spatial: np.ndarray
    embedding: np.ndarray

    def validate(self, latent_dim=512):
        ids = np.asarray(self.obs_names).astype(str)
        xy, q = np.asarray(self.spatial), np.asarray(self.embedding)
        if ids.ndim != 1 or len(set(ids)) != len(ids) or not len(ids):
            raise ValueError('Cell IDs must be nonempty and unique')
        if xy.shape != (len(ids), 2) or q.shape != (len(ids), latent_dim):
            raise ValueError('Cell, spatial and embedding dimensions disagree')
        if not np.isfinite(xy).all() or not np.isfinite(q).all():
            raise ValueError('Coordinates and embeddings must be finite')
        return self

    @classmethod
    def load(cls, path, *, latent_dim=512):
        with np.load(path, allow_pickle=False) as z:
            if 'obs_names' in z and 'cell_id' in z and not np.array_equal(z['obs_names'].astype(str), z['cell_id'].astype(str)):
                raise ValueError('Embedding cache cell_id and obs_names disagree')
            names = z['obs_names'] if 'obs_names' in z else z['cell_id']
            result = cls(names.astype(str), z['spatial'].astype(np.float32), z['embedding'].astype(np.float32))
        return result.validate(latent_dim)


@dataclass(frozen=True)
class Normalization:
    q_mean: np.ndarray
    q_std: np.ndarray

    def validate(self, latent_dim=512):
        m, s = np.asarray(self.q_mean), np.asarray(self.q_std)
        if m.shape != (latent_dim,) or s.shape != (latent_dim,):
            raise ValueError('Embedding normalization dimension mismatch')
        if not np.isfinite(m).all() or not np.isfinite(s).all() or np.any(s <= 0):
            raise ValueError('Embedding mean/std must be finite, with positive std')
        return self

    @classmethod
    def load(cls, path, *, latent_dim=512):
        with np.load(path, allow_pickle=False) as z:
            result = cls(z['q_mean'].astype(np.float32), z['q_std'].astype(np.float32))
        return result.validate(latent_dim)

    def transform(self, q):
        return ((np.asarray(q, dtype=np.float32) - self.q_mean) / self.q_std).astype(np.float32)


def validate_decoder_panel(genes, mean, std, n_genes):
    genes = np.asarray(genes).astype(str)
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    if genes.shape != (n_genes,) or len(set(genes)) != n_genes or not n_genes:
        raise ValueError('Decoder genes must be nonempty, unique and in checkpoint order')
    if any(not gene.strip() for gene in genes):
        raise ValueError('Decoder panel contains empty gene names')
    if mean.shape != genes.shape or std.shape != genes.shape:
        raise ValueError('Expression statistics do not match decoder genes')
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError('Invalid expression mean/std')
    return genes, mean, std
