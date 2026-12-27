"""MSI side of the representation: the MSI components with spatial structure, carried to the spots."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .preprocess import N_VARIABLE, expression_matrix, most_variable, normalize_msi, principal_components, variable_genes, zscore
from .spatial import FINE, estimate_shift, kernel_matrix, morans_i

SIGMA = 130.0           # width of the wider kernel in the estimate of the shift
N_COPIES = 3            # permuted copies of the MSI components
Q_GATE = 0.05


def benjamini_hochberg(p):
    """Adjusted P values (q values) of the Benjamini-Hochberg procedure."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    out = np.empty(len(p))
    out[order] = np.clip(np.minimum.accumulate(q[::-1])[::-1], 0, 1)
    return out


@dataclass
class MSISide:
    values: np.ndarray        # spots x admitted components, smoothed and standardized
    admitted: np.ndarray      # one boolean per MSI component
    shift: np.ndarray         # shift between the modalities in micrometres

    def scaled(self, transcriptome):
        """The admitted components, each with 1 / (number of MSI components) of the total variance of the transcriptome side."""
        return self.values * np.sqrt(float(transcriptome.var(0).sum()) / max(len(self.admitted), 1))


def msi_side(section, smooth, second_ring, seed=0):
    """Principal components of the MSI that are autocorrelated in space.

    Moran's I of each component is taken over the second ring, because neighboring spots can share MSI pixels, and is
    compared with copies of the components whose positions were permuted. `smooth` averages over a spot and its first ring."""
    xy = section.xy
    L = normalize_msi(section.msi)
    genes = variable_genes([section.counts])
    components = principal_components(expression_matrix(section.counts, genes))
    shift = estimate_shift(xy, components, zscore(L[:, most_variable(L, 500)]), SIGMA)

    scores = principal_components(zscore(L[:, most_variable(L, N_VARIABLE)]))
    carry = kernel_matrix(xy, xy - shift, FINE)
    A = carry @ scores
    # the first draws belong to permutations of the transcriptome; they are kept so that the results equal those of the paper
    rng = np.random.default_rng([int(seed), 8191])
    permutations = [rng.permutation(len(xy)) for _ in range(2 * N_COPIES)][N_COPIES:]
    null = morans_i(np.hstack([carry @ scores[p] for p in permutations]), second_ring)
    z = (morans_i(A, second_ring) - float(np.mean(null))) / max(float(np.std(null)), 1e-12)
    smoothed = smooth @ A
    admitted = (benjamini_hochberg(norm.sf(z)) < Q_GATE) & (A.var(0) > 0) & (smoothed.var(0) > 0)
    return MSISide(values=zscore(smoothed[:, admitted]), admitted=admitted, shift=shift)
