"""Fixed-anchor evaluation kernels; no experiment paths or dynamic imports."""
import hashlib
import h5py
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu,wasserstein_distance
from sklearn.decomposition import PCA

def seed(key):
    return int.from_bytes(hashlib.blake2b(('42|'+str(key)).encode(), digest_size=8).digest(), 'little') % (2**32 - 1)


def choose(n, cap, rng):
    if n <= cap:
        return np.arange(n, dtype=np.int64)
    if cap <= 5000:
        return np.sort(rng.choice(n, cap, replace=False))
    # Retain the exact original 5k draw, then extend from one fixed permutation.
    # Thus 5k is contained in 15k, and 15k is contained in 20k for each input.
    base = np.sort(rng.choice(n, 5000, replace=False))
    remaining = np.ones(n, dtype=bool)
    remaining[base] = False
    extra = rng.permutation(np.flatnonzero(remaining))[:cap-5000]
    return np.sort(np.concatenate([base, extra]))


def slice_x(node, rows):
    """Read CSR directly: installed anndata/SciPy backed slicing is incompatible."""
    rows = np.asarray(rows, dtype=np.int64)
    if isinstance(node,h5py.Dataset):
        # Sequential row blocks avoid a huge HDF5 fancy-selection operation.
        # Preserve row order and exact stored float32 values.
        result = np.empty((len(rows),node.shape[1]),dtype=np.float32)
        for start in range(0,node.shape[0],1024):
            stop=min(start+1024,node.shape[0])
            left,right=np.searchsorted(rows,[start,stop])
            if right>left:
                block=np.asarray(node[start:stop,:],dtype=np.float32)
                result[left:right]=block[rows[left:right]-start]
        return result
    if str(node.attrs.get('encoding-type','')) != 'csr_matrix':
        raise RuntimeError('Only dense and CSR X encodings supported')
    first,last = int(rows[0]),int(rows[-1])+1
    ptr = np.asarray(node['indptr'][first:last+1],dtype=np.int64)
    begin,end = int(ptr[0]),int(ptr[-1])
    matrix = sparse.csr_matrix((np.asarray(node['data'][begin:end]),
             np.asarray(node['indices'][begin:end],dtype=np.int32),ptr-begin),
             shape=(last-first,int(node.attrs['shape'][1])))
    return matrix if np.array_equal(rows,np.arange(first,last)) else matrix[rows-first]


def truth_stats(m, target, source):
    p = np.empty(target.shape[1], dtype=np.float64)
    for start in range(0, len(p), 128):
        p[start:start+128] = mannwhitneyu(target[:, start:start+128], source[:, start:start+128], axis=0, alternative='two-sided').pvalue
    delta = target.mean(axis=0) - source.mean(axis=0)
    sig = (m.bh_fdr(p) <= .05) & (np.abs(delta) >= .75)
    return np.flatnonzero(sig & (delta > 0)), np.flatnonzero(sig & (delta < 0))


def des_score(mean, source_mean, up, down, available):
    candidates = np.flatnonzero(available)
    def overlap(values):
        order = candidates[np.argsort(values[candidates])]
        pu = set(order[-min(len(up), len(order)):]) if len(up) else set()
        pdn = set(order[:min(len(down), len(order))]) if len(down) else set()
        return (len(pu & set(up)) + len(pdn & set(down))) / max(len(up)+len(down), 1)
    # Chance correction is truth-only and must not change for missing genes.
    all_order = np.argsort(source_mean)
    def base(order):
        return ((len(set(order[-len(up):]) & set(up)) if len(up) else 0) +
                (len(set(order[:len(down)]) & set(down)) if len(down) else 0)) / max(len(up)+len(down), 1)
    chance = max(base(all_order), base(np.argsort(-source_mean)))
    if len(up)+len(down) == 0 or chance >= 1-1e-12:
        return 0.
    return float((overlap(mean-source_mean)-chance)/(1-chance))


def nb(x, xy, centers, k=15):
    tree = cKDTree(xy)
    nn = tree.query(xy[centers], k=k+1)[1]
    neighbors = np.empty((len(centers), k), dtype=np.int64)
    for i, center in enumerate(centers):
        values = nn[i][nn[i] != center]
        neighbors[i] = values[:k]
    out = np.empty((len(centers), x.shape[1]), dtype=np.float32)
    for start in range(0, len(centers), 64):
        out[start:start+64] = x[neighbors[start:start+64]].mean(axis=1, dtype=np.float32)
    return out


def distance_draw(n, rng):
    left = rng.integers(0, n, size=200000)
    right = rng.integers(0, n-1, size=200000)
    right += right >= left
    return left, right


def anchor(m, x, xy, pair_seed, gene_pairs):
    rng = np.random.default_rng(pair_seed)
    indices = choose(len(x), 2000, rng)
    model = PCA(n_components=min(30, len(indices)-1, x.shape[1]), svd_solver='randomized', random_state=pair_seed)
    model.fit(x[indices])
    features = model.transform(x[indices])
    centers = choose(len(x), 2000, rng)
    neighborhood = nb(x, xy, centers)
    z, radius = m.canonicalize_2d(xy)
    dl, dr = distance_draw(len(z), np.random.default_rng(pair_seed+3))
    return dict(target_features=features, pca_mean=model.mean_, pca_components=model.components_,
                mmd_gamma=m._median_gamma(features, np.random.default_rng(pair_seed+1)),
                nfs_target=neighborhood, nfs_gamma=m._median_gamma(neighborhood, np.random.default_rng(pair_seed+2)),
                target_distances=np.sqrt(np.sum((z[dl]-z[dr])**2,axis=1)),
                distance_left=dl, distance_right=dr,
                target_xy=xy, target_radius=radius, mmd_indices=indices, nfs_centers=centers,
                css_left=gene_pairs[0], css_right=gene_pairs[1], anchor_seed=pair_seed)


def mmd_fixed(m, a, b, gamma):
    aa, bb, ab = (m._squared_euclidean(x, y) for x,y in [(a,a),(b,b),(a,b)])
    values = []
    for scale in [.25,.5,1.,2.,4.]:
        kaa, kbb, kab = (np.exp(-float(gamma)*scale*x) for x in [aa,bb,ab])
        values.append((kaa.sum()-np.trace(kaa))/(len(a)*(len(a)-1)) + (kbb.sum()-np.trace(kbb))/(len(b)*(len(b)-1)) - 2*kab.mean())
    return float(np.mean(values))


def raw(m, x, xy, target, source, a, up, down, available):
    s = int(a['anchor_seed'])
    selected = choose(len(x), 2000, np.random.default_rng(s+10))
    features = (x[selected]-a['pca_mean']) @ a['pca_components'].T
    centers = choose(len(x), 2000, np.random.default_rng(s+11))
    nx = nb(x, xy, centers)
    css = 0.
    left, right = a['css_left'], a['css_right']
    for start in range(0, len(left), 256):
        l, r = left[start:start+256], right[start:start+256]
        v = np.sqrt(np.abs(x[:,l]-x[:,r])).mean(axis=0)
        t = np.sqrt(np.abs(target[:,l]-target[:,r])).mean(axis=0)
        css += float(np.sum((v-t)**2))
    z, radius = m.canonicalize_2d(xy)
    return dict(de_score=des_score(x.mean(axis=0), source.mean(axis=0), up, down, available),
                de_direction=m.directional_concordance(x,target,source),
                mmd_u=mmd_fixed(m,features,a['target_features'],a['mmd_gamma']),
                variogram=css/len(left),
                d2_shape=float(wasserstein_distance(m._pair_distances(z,np.random.default_rng(s+12),200000),a['target_distances'])),
                occupancy_dice=m.occupancy_dice_2d(xy,a['target_xy']),
                scale_log_ratio_abs=float(abs(np.log(float(a['target_radius'])/radius))),
                neighborhood_mmd=mmd_fixed(m,nx,a['nfs_target'],a['nfs_gamma']))

