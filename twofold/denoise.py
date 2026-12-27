"""Denoising of the transcriptome: cross-fitted directions, molecule splitting and the linear filter."""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA

from .preprocess import N_COMPONENTS, expression_matrix
from .spatial import row_mean

N_FOLDS = 5
N_SPLITS = 8


def random_folds(n, k=N_FOLDS, seed=0):
    """Random folds of equal size, independent of the positions."""
    return np.random.default_rng([int(seed), 1217]).permutation(int(n)) % int(k)


def _smooth_directions(X, mean_of_neighbors, n, seed):
    S = np.asarray(mean_of_neighbors @ X)
    n = int(min(n, S.shape[1], S.shape[0] - 1))
    return PCA(n_components=n, svd_solver="randomized", random_state=seed).fit(S).components_.T


def crossfit_directions(X_list, ring_list, folds_list, n=N_COMPONENTS, seed=0):
    """Principal directions of expression averaged over the first ring, shared by all sections.

    X_list: standardized expression of every section (spots x genes); ring_list: binary first-ring adjacency.
    The directions of a fold are computed without the spots of the fold, so the noise of a spot does not take part in
    choosing the directions it is projected on. They are rotated within their span to the directions of all spots.
    Returns {fold: genes x n}."""
    one = len(X_list) == 1
    X = np.asarray(X_list[0], np.float64) if one else np.vstack(X_list)
    A = sp.csr_matrix(ring_list[0] if one else sp.block_diag(ring_list, format="csr"), dtype=np.float64)
    folds = np.concatenate(folds_list)
    reference = _smooth_directions(X, row_mean(A), n, seed)
    out = {}
    for f in np.unique(folds):
        train = np.flatnonzero(folds != f)
        V = _smooth_directions(X[train], row_mean(A[train][:, train]), reference.shape[1], seed)
        r = min(V.shape[1], reference.shape[1])
        U, _, Wt = np.linalg.svd(V[:, :r].T @ reference[:, :r])
        out[int(f)] = V[:, :r] @ (U @ Wt)
    r = min(V.shape[1] for V in out.values())
    return {f: V[:, :r] for f, V in out.items()}


def project(X, folds, directions):
    """Scores of every spot on the directions that were computed without its fold."""
    scores = np.zeros((X.shape[0], next(iter(directions.values())).shape[1]))
    for f, V in directions.items():
        scores[folds == f] = X[folds == f] @ V
    return scores


def split_molecules(counts, genes, folds, directions, n_splits=N_SPLITS, seed=0):
    """Splits every count at random into two halves, A ~ Binomial(X, 1/2) and B = X - A, and projects both.
    The noise of the halves is independent. Returns a list of (scores A, scores B, log library A, log library B)."""
    C = sp.csr_matrix(counts, dtype=np.float64)
    molecules = np.rint(C.data).astype(np.int64)
    rng = np.random.default_rng([int(seed), 1010])
    out = []
    for _ in range(n_splits):
        a = rng.binomial(molecules, 0.5)
        scores, libraries = [], []
        for part in (a, molecules - a):
            H = sp.csr_matrix((part.astype(np.float64), C.indices, C.indptr), shape=C.shape)
            scores.append(project(expression_matrix(H, genes), folds, directions))
            libraries.append(np.log(np.maximum(np.asarray(H.sum(1)).ravel(), 1.0)))
        out.append((scores[0], scores[1], libraries[0], libraries[1]))
    return out


@dataclass
class LinearFilter:
    """Fitted filter of one section."""
    scores: np.ndarray          # spots x K, denoised scores
    folds: np.ndarray           # fold numbers in ascending order
    kappa: np.ndarray           # folds x K, weight of the own score
    beta: np.ndarray            # folds x (2K + 2) x K, weights of the shared regressors
    library_mean: float         # of the log library size of a half
    library_sd: float
    scale: float                # mean standard deviation of the scores of a half
    sd: np.ndarray              # K, standard deviation of the scores of a half
    agreement: np.ndarray       # K, agreement of the two halves (0 to 1)


def linear_filter(splits, first, second, folds, ridge=1e-6):
    """Predicts the scores b of one half from the other half:

        z_ij = kappa_j a_ij + (m1_i, m2_i, l_i, 1) beta_j

    a: own scores; m1, m2: their means over the first and second ring (all coordinates); l: standardized log library size.
    Both orders of the halves are used. The coefficients for a fold come from the spots outside the fold, and the denoised
    score is the mean prediction over all pairs. `first` and `second` average over the rings without the spot itself."""
    n, K = splits[0][0].shape
    fold_ids = np.unique(folds)
    scale = float(np.mean([a.std(0).mean() for a, _, _, _ in splits])) or 1.0
    libraries = np.concatenate([np.r_[la, lb] for _, _, la, lb in splits])
    library_mean, library_sd = float(libraries.mean()), float(libraries.std()) or 1.0
    pairs = []
    for qa, qb, la, lb in splits:
        for a, b, library in ((qa, qb, la), (qb, qa, lb)):
            l = (library - library_mean) / library_sd
            pairs.append((a, np.hstack([first @ a, second @ a, l[:, None], np.ones((n, 1))]), b))

    scores = np.zeros((n, K))
    kappa = np.zeros((len(fold_ids), K))
    beta = np.zeros((len(fold_ids), 2 * K + 2, K))
    for i, f in enumerate(fold_ids):
        test, train = folds == f, folds != f
        # the shared regressors H are eliminated first, then one coefficient per coordinate is left
        HtH = Hta = Htb = aa = ab = 0.0
        for a, H, b in pairs:
            HtH = HtH + H[train].T @ H[train]
            Htb = Htb + H[train].T @ b[train]
            Hta = Hta + H[train].T @ a[train]
            aa = aa + (a[train] ** 2).sum(0)
            ab = ab + (a[train] * b[train]).sum(0)
        p = HtH.shape[0]
        HtH = HtH + ridge * (np.trace(HtH) / p) * np.eye(p)
        Ga, Gb = np.linalg.solve(HtH, Hta), np.linalg.solve(HtH, Htb)
        kappa[i] = (ab - (Hta * Gb).sum(0)) / np.maximum(aa - (Hta * Ga).sum(0), 1e-300)
        beta[i] = Gb - Ga * kappa[i][None, :]
        scores[test] = np.mean([a[test] * kappa[i] + H[test] @ beta[i] for a, H, _ in pairs], 0)

    sd = np.mean([(a.std(0) + b.std(0)) / 2.0 for a, b, _, _ in splits], 0)
    covariance = np.mean([((a - a.mean(0)) * (b - b.mean(0))).mean(0) for a, b, _, _ in splits], 0)
    variance = np.mean([(a.var(0) + b.var(0)) / 2.0 for a, b, _, _ in splits], 0)
    return LinearFilter(scores=scores, folds=fold_ids, kappa=kappa, beta=beta, library_mean=library_mean, library_sd=library_sd,
                        scale=scale, sd=np.where(sd > 1e-12, sd, 1.0),
                        agreement=np.clip(covariance / np.maximum(variance, 1e-300), 0.0, 1.0))
