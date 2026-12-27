"""Normalization, selection of variable features and principal components."""
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA

N_VARIABLE = 2000     # most variable genes and MSI features
N_COMPONENTS = 30


def zscore(A):
    """Standardize the columns; constant columns become zero."""
    A = np.asarray(A, np.float64)
    mean, sd = A.mean(0), A.std(0)
    Z = (A - mean) / np.where(sd < 1e-12, 1.0, sd)
    Z[:, sd < 1e-12] = 0.0
    return Z


def log_normalize(counts):
    """Counts scaled to 10,000 per spot, log(1 + x)."""
    C = sp.csr_matrix(counts, dtype=np.float64)
    library = np.asarray(C.sum(1)).ravel()
    X = sp.csr_matrix(sp.diags(1e4 / np.maximum(library, 1.0)) @ C)
    X.data = np.log1p(X.data)
    return X


def _gene_variance(counts):
    X = log_normalize(counts)
    mean = np.asarray(X.mean(0)).ravel()
    return np.asarray(X.multiply(X).mean(0)).ravel() - mean ** 2


def variable_genes(counts_list, n=N_VARIABLE):
    """Indices of the genes with the highest variance within sections, averaged over sections by number of spots."""
    if len(counts_list) == 1:
        score = _gene_variance(counts_list[0])
    else:
        score = sum(_gene_variance(C) * C.shape[0] for C in counts_list) / sum(C.shape[0] for C in counts_list)
    return np.argsort(-score, kind="stable")[:n]


def expression_matrix(counts, genes):
    """Log-normalized expression of the given genes, standardized within the section."""
    return zscore(log_normalize(counts)[:, genes].toarray())


def principal_components(Z, n=N_COMPONENTS, seed=0):
    """Scores of the leading principal components of a standardized matrix."""
    n = int(min(n, Z.shape[1], Z.shape[0] - 1))
    return PCA(n_components=n, svd_solver="randomized", random_state=seed).fit_transform(Z)


def normalize_msi(msi):
    """Intensities divided by the total ion count, multiplied by its median over the section, log(1 + x)."""
    Y = np.clip(np.asarray(msi, np.float64), 0, None)
    tic = Y.sum(1, keepdims=True)
    median = float(np.median(tic[tic > 0])) if (tic > 0).any() else 1.0
    return np.log1p(Y / np.where(tic > 0, tic, 1.0) * median)


def most_variable(Y, n):
    """Indices of the columns with the highest variance."""
    return np.argsort(-Y.var(0), kind="stable")[:n]


def thin(counts, fraction, seed):
    """Binomial thinning: every counted molecule is kept with the given probability."""
    C = sp.csr_matrix(counts, dtype=np.float64).copy()
    C.data = np.random.default_rng(seed).binomial(np.rint(C.data).astype(np.int64), fraction).astype(np.float64)
    C.eliminate_zeros()
    return C
