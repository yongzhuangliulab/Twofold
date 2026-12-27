"""Neighborhoods, kernels, spatial autocorrelation and the shift between the modalities. Distances are in micrometres."""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

TILE = 500.0                                # side of the square tiles used for cross-fitting
FINE = 50.0                                 # width of the finest Gaussian kernel
NEIGHBORS = {"hex": 6, "square": 8}         # size of the first ring


def row_mean(B):
    """Binary adjacency matrix -> matrix that averages over the neighbors of each row (zero for rows without any)."""
    B = sp.csr_matrix(B, dtype=np.float64)
    degree = np.asarray(B.sum(1)).ravel()
    return (sp.diags(1.0 / np.maximum(degree, 1.0)) @ B).tocsr()


def first_ring(xy, pitch, k=6, reach=1.5):
    """Averages over the first ring, the up to k nearest spots within `reach` spacings.
    Returns two matrices: with the spot itself and without it."""
    n = len(xy)
    d, j = cKDTree(xy).query(xy, k=min(k + 1, n), distance_upper_bound=reach * pitch)
    d, j = np.atleast_2d(d), np.atleast_2d(j)
    ok = np.isfinite(d[:, 1:]) & (j[:, 1:] < n)
    rows = np.repeat(np.arange(n)[:, None], d.shape[1] - 1, 1)[ok]
    A = sp.csr_matrix((np.ones(len(rows)), (rows, j[:, 1:][ok])), shape=(n, n))
    degree = np.asarray(A.sum(1)).ravel()
    with_self = sp.diags(1.0 / (degree + 1.0)) @ (A + sp.identity(n, format="csr"))
    without_self = sp.diags(1.0 / np.maximum(degree, 1.0)) @ A
    return with_self.tocsr(), without_self.tocsr()


def band(xy, low, high):
    """Binary symmetric matrix of the pairs of positions at a distance in [low, high)."""
    pairs = cKDTree(xy).query_pairs(r=high, output_type="ndarray")
    if len(pairs):
        d = np.sqrt(((xy[pairs[:, 0]] - xy[pairs[:, 1]]) ** 2).sum(1))
        pairs = pairs[(d >= low) & (d < high)]
    n = len(xy)
    if not len(pairs):
        return sp.csr_matrix((n, n))
    rows, cols = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def ring(xy, pitch, order):
    """Pairs at order - 0.5 to order + 0.5 spacings (order 2: second ring, order 3: third ring)."""
    return band(xy, (order - 0.5) * pitch + 1e-9, (order + 0.5) * pitch + 1e-9)


def kernel_matrix(source, target, width, tree=None):
    """Gaussian kernel average (cut at three widths) that carries values from the source to the target positions.
    A target without a source in reach takes the nearest one."""
    tree = tree or cKDTree(source)
    D = cKDTree(target).sparse_distance_matrix(tree, max_distance=3.0 * width, output_type="coo_matrix")
    W = sp.csr_matrix((np.exp(-0.5 * (D.data / width) ** 2), (D.row, D.col)), shape=(len(target), len(source)))
    total = np.asarray(W.sum(1)).ravel()
    empty = total <= 0
    if empty.any():
        _, nearest = tree.query(target, k=1)
        W = W + sp.csr_matrix((np.ones(int(empty.sum())), (np.flatnonzero(empty), nearest[empty])), shape=W.shape)
        total = np.asarray(W.sum(1)).ravel()
    return sp.diags(1.0 / total) @ W


def morans_i(V, W):
    """Moran's I of every column of V; W is a symmetric binary matrix."""
    S0 = float(W.sum())
    Vc = V - V.mean(0)
    den = np.einsum("ij,ij->j", Vc, Vc)
    return (len(V) / max(S0, 1e-12)) * np.einsum("ij,ij->j", Vc, W @ Vc) / np.where(den > 0, den, 1.0)


def tile_index(xy, tile=TILE):
    """Number of the square tile of every position (0, 1, ...) and the number of tiles."""
    xy = np.asarray(xy, float)
    t = np.floor((xy - xy.min(0)) / tile).astype(np.int64)
    _, index = np.unique(t[:, 0] * 1_000_003 + t[:, 1], return_inverse=True)
    index = np.asarray(index).ravel()
    return index, int(index.max()) + 1


def tile_folds(xy, tile=TILE, k=5, seed=0):
    """Folds made of whole tiles, so that training and test positions are not neighbors."""
    index, n_tiles = tile_index(xy, tile)
    fold_of = np.empty(n_tiles, int)
    fold_of[np.random.default_rng(seed).permutation(n_tiles)] = np.arange(n_tiles) % k
    return fold_of[index]


def orthonormal_basis(X):
    """Orthonormal basis of the column space of X."""
    Q, R = np.linalg.qr(X)
    diagonal = np.abs(np.diag(R))
    return Q[:, diagonal > 1e-8 * max(1.0, diagonal.max())]


def estimate_shift(xy, components, Y, sigma):
    """Global shift of the MSI relative to the transcriptome.

    Maximizes the pooled R2 of the columns of Y regressed on the transcriptomic components smoothed at FINE and at sigma,
    first on a grid of +-2 sigma in steps of sigma / 2, then in steps of sigma / 8 around the best point.
    An MSI value reported at p belongs to the position p + shift of the transcriptome."""
    tree = cKDTree(xy)
    Yc = Y - Y.mean(0)
    total = max((Yc ** 2).sum(), 1e-12)

    def r2(dx, dy):
        at = xy + np.array([dx, dy])
        context = [kernel_matrix(xy, at, width, tree) @ components for width in (FINE, sigma)]
        Q = orthonormal_basis(np.hstack([np.ones((len(at), 1))] + context))
        return float(((Q.T @ Yc) ** 2).sum() / total)

    step = max(sigma / 2.0, 25.0)
    grid = np.arange(-2 * sigma, 2 * sigma + 1e-9, step)
    best, best_r2 = (0.0, 0.0), r2(0.0, 0.0)
    for fine in (False, True):
        offsets = (step / 4.0) * np.arange(-2, 3) if fine else grid
        center = best if fine else (0.0, 0.0)
        for dx in center[0] + offsets:
            for dy in center[1] + offsets:
                value = r2(dx, dy)
                if value > best_r2 + 1e-12:
                    best, best_r2 = (float(dx), float(dy)), value
    return np.asarray(best)
