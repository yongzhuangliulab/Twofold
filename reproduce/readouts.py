"""Readouts of a representation (spots x columns). All supervised readouts are cross-validated over square tiles of 500 um."""
import warnings

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.mixture import GaussianMixture

from twofold.preprocess import log_normalize, principal_components, variable_genes, zscore
from twofold.spatial import ring, row_mean, tile_folds

PENALTIES = (0.01, 0.1, 1.0, 10.0)          # inverse strength of the L2 penalty
RIDGE = np.logspace(-2, 4, 13)
MIN_SPOTS = 10                              # a region with fewer spots is left out of the decoding


def _standardize(train, test):
    mean, sd = train.mean(0), train.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (train - mean) / sd, (test - mean) / sd


# ---------------------------------------------------------------------------------------------- decoding
def _classify(X, y, train, test, penalty):
    if len(set(y[train])) < 2:
        return np.repeat(y[train][0], test.sum()).astype(object)
    a, b = _standardize(X[train], X[test])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LogisticRegression(C=penalty, max_iter=3000).fit(a, y[train]).predict(b).astype(object)


def _balanced_accuracy(y, predicted):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(balanced_accuracy_score(list(y), list(predicted)))


def decode(X, labels, xy):
    """Balanced accuracy of a logistic regression that predicts the annotated region. The penalty is chosen by an inner
    cross-validation over the training folds. NaN if there are fewer than two regions."""
    labels = np.asarray(labels, dtype=object)
    regions, size = np.unique(labels[labels != ""], return_counts=True)
    use = np.isin(labels, regions[size >= MIN_SPOTS])
    y = labels[use]
    if use.sum() < 50 or len(set(y)) < 2:
        return np.nan
    X, folds = np.asarray(X, float)[use], tile_folds(xy)[use]
    predicted = np.empty(len(y), dtype=object)
    for fold in np.unique(folds):
        train, inner = folds != fold, [f for f in np.unique(folds) if f != fold]
        best, best_score = PENALTIES[len(PENALTIES) // 2], -1.0
        if len(inner) >= 2:
            for penalty in PENALTIES:
                guess = np.empty(len(y), dtype=object)
                for f in inner:
                    guess[folds == f] = _classify(X, y, train & (folds != f), folds == f, penalty)
                score = _balanced_accuracy(y[train], guess[train])
                if score > best_score + 1e-12:
                    best, best_score = penalty, score
        predicted[~train] = _classify(X, y, train, ~train, best)
    return _balanced_accuracy(y, predicted)


# ---------------------------------------------------------------------------------------------- ridge regression
def crossfit_ridge(X, Y, folds):
    """Out-of-fold residuals of ridge regression and the pooled R2. The penalty is chosen by generalized cross-validation."""
    P = np.zeros_like(Y)
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        a, b = _standardize(X[train], X[test])
        mean = Y[train].mean(0)
        P[test] = RidgeCV(alphas=RIDGE).fit(a, Y[train] - mean).predict(b) + mean
    E = Y - P
    return E, float(1.0 - (E ** 2).sum() / max(((Y - Y.mean(0)) ** 2).sum(), 1e-12))


def removed_transcripts(counts, thinned):
    """Truth of the recovery: 30 principal components of the transcripts that thinning removed, after the linear effect of the
    log library size was taken out of every gene."""
    removed = (counts - thinned).tocsr()
    removed.eliminate_zeros()
    Z = zscore(log_normalize(removed)[:, variable_genes([removed])].toarray())
    size = np.log(np.maximum(np.asarray(removed.sum(1)).ravel(), 1.0))
    if size.std() > 1e-12:
        size = (size - size.mean()) / size.std()
        Z = Z - np.outer(size, (size @ Z) / len(size))
    return principal_components(Z)


def recover(X, truth, xy):
    """Pooled R2 with which ridge regression predicts the removed transcripts."""
    return crossfit_ridge(np.asarray(X, float), truth, tile_folds(xy))[1]


def share_predicted(components, smooth, features, section):
    """Share of the spatially structured variance of the MSI features (standardized, one per column) that the transcriptomic
    components predict. The structured variance is the variance times the squared correlation with the mean of the second ring."""
    residuals, _ = crossfit_ridge(np.hstack([components, smooth @ components]), features, tile_folds(section.xy))
    pairs = ring(section.xy, section.pitch, 2)
    average, inside = row_mean(pairs), np.asarray(pairs.sum(1)).ravel() > 0

    def structured(V):
        a, b = V[inside], (average @ V)[inside]
        a, b = a - a.mean(0), b - b.mean(0)
        r = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1e-300)
        return float((V.var(0) * np.clip(r, 0, None) ** 2).sum())

    return 1.0 - structured(residuals) / max(structured(features), 1e-12)


# ---------------------------------------------------------------------------------------------- clustering
def cluster(X, labels, seed):
    """Adjusted Rand index between clusters and annotated regions, averaged over k-means and a Gaussian mixture with tied
    covariance on the first 20 principal components. All spots are clustered; the annotated ones are scored."""
    X, labels = np.asarray(X, float), np.asarray(labels, dtype=object)
    known = labels != ""
    k = len(set(labels[known]))
    if k < 2:
        return np.nan
    Z = PCA(n_components=min(20, X.shape[1], len(X) - 1), random_state=0).fit_transform(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = [KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X),
                 GaussianMixture(n_components=k, covariance_type="tied", random_state=seed).fit(Z).predict(Z)]
    return float(np.mean([adjusted_rand_score(list(labels[known]), f[known]) for f in found]))
