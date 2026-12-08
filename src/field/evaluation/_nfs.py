"""Retained single-bandwidth NFS kernel."""
import numpy as np
from scipy.spatial.distance import cdist


def mmd(a, b, gamma):
    aa = np.exp(-gamma * cdist(a, a, 'sqeuclidean'))
    bb = np.exp(-gamma * cdist(b, b, 'sqeuclidean'))
    ab = np.exp(-gamma * cdist(a, b, 'sqeuclidean'))
    return float((aa.sum() - np.trace(aa)) / (len(a) * (len(a) - 1))
                 + (bb.sum() - np.trace(bb)) / (len(b) * (len(b) - 1)) - 2 * ab.mean())
