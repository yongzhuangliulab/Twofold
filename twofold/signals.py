"""Test for MSI-specific signals: MSI features with spatial structure that the transcriptome does not explain."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import norm

from .gate import benjamini_hochberg
from .preprocess import expression_matrix, most_variable, normalize_msi, principal_components, thin, variable_genes, zscore
from .spatial import FINE, band, estimate_shift, kernel_matrix, morans_i, tile_folds, tile_index

DEPTHS = (1.0, 0.5, 0.25)               # fractions of the counts at which the effect size is measured
N_NOISE = {1.0: 200, 0.5: 50, 0.25: 50} # columns of Gaussian noise passed through the same steps
BANDS = ((1, 2), (2, 4), (4, 8))        # distance bands in units of D0
ALPHA_COMPONENT, MIN_COMPONENTS, STRONG = 1e-3, 5, 0.3
N_BOOTSTRAP = 200
CANDIDATE = 0.05                        # smallest effect size of a candidate


@dataclass
class SignalResult:
    """table     : one row per tested feature, sorted by effect size
         feature    name of the feature
         effect     effect size extrapolated to unlimited depth: spatially structured variance of the residual, as a share of
                    the variance of the feature
         se         its bootstrap standard error
         p, q       one-sided test of effect <= threshold, and the Benjamini-Hochberg q value
         called     q < 0.05
         candidate  not called, but autocorrelated and with an effect of at least 0.05
    residuals : spots x features (order of `features`); NaN for spots outside the tissue after the shift
    features  : names of the columns of `residuals`
    shift     : estimated shift between the modalities (dx, dy) in micrometres
    """
    table: pd.DataFrame
    residuals: np.ndarray
    features: list
    shift: np.ndarray


def _window_intensity(section, windows):
    """Log-normalized intensity summed over m/z windows, {name: (low, high)}."""
    mz = np.asarray(section.mz, dtype=float)
    Y = np.clip(section.msi, 0, None)
    tic = Y.sum(1)
    median = float(np.median(tic[tic > 0])) if (tic > 0).any() else 1.0
    out = []
    for name, (low, high) in windows.items():
        inside = (mz >= low) & (mz <= high)
        if not inside.any():
            raise ValueError("no MSI feature lies in the window %s" % name)
        out.append(np.log1p(Y[:, inside].sum(1) / np.where(tic > 0, tic, 1.0) * median))
    return np.column_stack(out)


def _structured_components(xy, Z, d0):
    """Transcriptomic components with spatial structure (Moran's I, P < 0.001) and those among them with I >= 0.3; at least the
    first five in both sets. The null distribution has the exact moments for independent normal values."""
    n = len(xy)
    W = band(xy, d0, 2 * d0)
    S0 = float(W.sum())
    first = np.arange(min(MIN_COMPONENTS, Z.shape[1]))
    if S0 <= 0 or n < 11:
        return first, first
    I = morans_i(zscore(Z), W)
    degree = np.asarray(W.sum(1)).ravel()
    trace = -S0 / n                                                                       # tr(MW), M the centering matrix
    trace2 = float(W.multiply(W).sum()) - 2.0 * float((degree ** 2).sum()) / n + (S0 / n) ** 2      # tr(MWMW)
    mean = (n / S0) * trace / (n - 1)
    variance = (n / S0) ** 2 * (2.0 * trace2 + trace ** 2) / ((n - 1) * (n + 1.0)) - mean ** 2
    p = norm.sf((I - mean) / np.sqrt(max(variance, 1e-300)))
    structured = np.union1d(first, np.flatnonzero(p < ALPHA_COMPONENT))
    strong = np.union1d(first, np.flatnonzero((p < ALPHA_COMPONENT) & (I >= STRONG)))
    return structured, strong


def _edge_distance(section):
    """Distance of every spot to the nearest spot at the edge of the tissue (a spot with missing neighbors)."""
    reach, full = (1.2, 6) if section.grid == "hex" else (1.5, 8)
    tree = cKDTree(section.xy)
    n_neighbors = np.array([len(x) - 1 for x in tree.query_ball_point(section.xy, r=reach * section.pitch)])
    edge = section.xy[n_neighbors < full]
    if not len(edge):
        return np.full(len(section.xy), 10.0 * section.pitch)
    return cKDTree(edge).query(section.xy, k=1)[0]


def _crossfit_residuals(X, Y, folds):
    """Residuals of least squares, with the coefficients for a fold from the positions outside the fold."""
    R = np.empty_like(Y)
    for f in np.unique(folds):
        test, train = folds == f, folds != f
        B, *_ = np.linalg.lstsq(X[train], Y[train], rcond=None)
        R[test] = Y[test] - X[test] @ B
    return R


def _cauchy_combination(P):
    """Combines the P values of the rows of P."""
    P = np.clip(P, 1e-300, 1.0)
    T = np.where(P < 1e-15, 1.0 / (P * np.pi), np.tan((0.5 - P) * np.pi)).mean(0)
    large = T > 1e15
    return np.clip(np.where(large, 1.0 / (np.where(large, T, 1.0) * np.pi), 0.5 - np.arctan(T) / np.pi), 1e-300, 1.0)


def _bootstrap_effect(R, W, noise_mean, tiles, draws):
    """Effect sizes in bootstrap samples of the tiles (draws: samples x tiles, how often a tile was drawn). The contributions of
    the tiles are drawn and the residuals held fixed."""
    n, Rc = len(R), R - R.mean(0)
    members = sp.csr_matrix((np.ones(n), (tiles, np.arange(n))), shape=(draws.shape[1], n))
    cross, square = draws @ np.asarray(members @ (Rc * (W @ Rc))), draws @ np.asarray(members @ (Rc * Rc))
    weights = draws @ np.asarray(members @ np.asarray(W.sum(1)).ravel()).ravel()
    size = draws @ np.asarray(members @ np.ones(n)).ravel()
    I = (size / np.maximum(weights, 1e-12))[:, None] * cross / np.maximum(square, 1e-12)
    return (square / np.maximum(size, 1.0)[:, None]) * (I - noise_mean)


def _extrapolate(v):
    """Least-squares line of the effect size (first axis: DEPTHS) in 1 / depth, evaluated at 1 / depth = 0."""
    x = 1.0 / np.array(DEPTHS)
    xc = (x - x.mean()).reshape((-1,) + (1,) * (v.ndim - 1))
    slope = (xc * (v - v.mean(0))).sum(0) / (xc ** 2).sum()
    return v.mean(0) - slope * x.mean()


def msi_specific_signals(section, sigma=130.0, windows=None, n_features=500, threshold=0.03, seed=0):
    """Tests the MSI features of a section for spatial structure that the transcriptome does not explain.

    Each feature is predicted from the transcriptome around its position and from spatial covariates, out of fold. The
    autocorrelation of the residual is measured between spots farther apart than the registration error, compared with
    Gaussian noise that passed through the same steps, and extrapolated to unlimited sequencing depth.

    sigma      : assumed registration error in micrometres; 200 is the more cautious choice
    windows    : {name: (low, high)}, m/z windows whose summed intensity is tested in addition; section.mz must be numeric.
                 A window that holds a single feature of those tested gives that feature its name and is not tested twice
    n_features : number of most variable MSI features to test
    threshold  : effect size that a called feature must exceed
    Returns a SignalResult."""
    xy, pitch = section.xy, section.pitch
    L = normalize_msi(section.msi)
    chosen = most_variable(L, n_features)
    Y, names = L[:, chosen], [str(x) for x in np.asarray(section.mz)[chosen]]
    if windows:
        total, added = _window_intensity(section, windows), []
        for j, name in enumerate(windows):
            same = np.flatnonzero(np.abs(Y - total[:, [j]]).max(0) <= 1e-9)
            if len(same):
                names[same[0]] = name
            else:
                added.append(j)
        Y, names = np.hstack([Y, total[:, added]]), names + [list(windows)[j] for j in added]
    Y = zscore(Y)
    total_ions = zscore(np.log1p(np.clip(section.msi, 0, None).sum(1))[:, None])

    genes = variable_genes([section.counts])
    components = {}
    for i, depth in enumerate(DEPTHS):
        C = section.counts if depth == 1.0 else thin(section.counts, depth, seed * 1000 + 16 + i)
        components[depth] = principal_components(expression_matrix(C, genes), seed=seed)
    d0 = max(1.5 * pitch, sigma)
    fine, wide = _structured_components(xy, components[1.0], d0)

    # positions of the MSI values in the transcriptome; values that fall outside the tissue are dropped
    shift = estimate_shift(xy, components[1.0], Y, sigma)
    tree = cKDTree(xy)
    keep = tree.query(xy + shift, k=1)[0] <= (0.6 if section.grid == "hex" else 0.75) * pitch
    at, reported = (xy + shift)[keep], xy[keep]
    Y = zscore(Y[keep])
    edge = _edge_distance(section)[keep]
    covariates = np.hstack([zscore(reported), edge[:, None] / 1000.0, np.exp(-edge / 100.0)[:, None],
                            np.exp(-edge / 300.0)[:, None], total_ions[keep]])
    to_fine, to_wide = kernel_matrix(xy, at, FINE, tree), kernel_matrix(xy, at, sigma, tree)
    folds = tile_folds(reported)
    bands = [band(reported, low * d0, high * d0) for low, high in BANDS]
    tiles, n_tiles = tile_index(reported)
    draws = np.random.default_rng([seed, 31337]).multinomial(n_tiles, np.full(n_tiles, 1.0 / n_tiles), size=N_BOOTSTRAP)

    effects, truncated, bootstrap = [], [], []
    for depth in DEPTHS:
        Z = components[depth]
        context = to_wide @ Z[:, wide]
        b = zscore(context[:, :6])
        products = np.column_stack([b[:, i] * b[:, j] for i in range(b.shape[1]) for j in range(i, b.shape[1])])
        X = np.hstack([np.ones((len(at), 1)), zscore(np.hstack([to_fine @ Z[:, fine], context, products, covariates]))])
        noise = np.random.default_rng([seed, 7919, int(round(depth * 1000))]).standard_normal((len(at), N_NOISE[depth]))
        R = _crossfit_residuals(X, np.hstack([Y, noise]), folds)
        R, R_noise = R[:, :Y.shape[1]], R[:, Y.shape[1]:]
        I, I_noise = morans_i(R, bands[0]), morans_i(R_noise, bands[0])
        noise_mean = float(I_noise.mean())
        effects.append(R.var(0) * (I - noise_mean))
        truncated.append(R.var(0) * np.clip(I - noise_mean, 0, None))
        bootstrap.append(_bootstrap_effect(R, bands[0], noise_mean, tiles, draws))
        if depth == 1.0:
            residuals = R
            P = []
            for W in bands:                                     # any autocorrelation of the residual, used for the candidates
                In = morans_i(R_noise, W)
                P.append(norm.sf((morans_i(R, W) - float(In.mean())) / max(float(In.std(ddof=1)), 1e-12)))
            q_any = benjamini_hochberg(_cauchy_combination(np.vstack(P)))

    effect = _extrapolate(np.vstack(effects))
    se = np.maximum(_extrapolate(np.stack(bootstrap)).std(0, ddof=1), 1e-9)
    p = norm.sf((effect - threshold) / se)
    q = benjamini_hochberg(p)
    called = q < 0.05
    candidate = ~called & (q_any < 0.05) & (_extrapolate(np.vstack(truncated)) >= CANDIDATE)
    table = pd.DataFrame(dict(feature=names, effect=effect, se=se, p=p, q=q, called=called, candidate=candidate))
    full = np.full((len(xy), Y.shape[1]), np.nan)
    full[keep] = residuals
    return SignalResult(table=table.sort_values("effect", ascending=False, kind="stable").reset_index(drop=True), residuals=full,
                        features=names, shift=shift)
