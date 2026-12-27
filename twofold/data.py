"""Input: one tissue section with both modalities at the same spots."""
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import scipy.sparse as sp


@dataclass
class Section:
    """One tissue section.

    counts : spots x genes, raw transcript counts (non-negative integers), dense or sparse
    msi    : spots x m/z features, intensities that are not log-transformed
    xy     : spots x 2, positions in micrometres
    genes  : gene names; needed if sections with different gene lists are integrated together
    mz     : m/z values or names of the MSI features
    pitch  : distance between the centers of neighboring spots in micrometres (100 for Visium)
    grid   : "hex" (Visium, six neighbors) or "square" (binned pixels, eight neighbors)
    """

    counts: Any
    msi: Any
    xy: Any
    genes: Optional[Sequence[str]] = None
    mz: Optional[Sequence] = None
    pitch: float = 100.0
    grid: str = "hex"

    def __post_init__(self):
        self.counts = sp.csr_matrix(self.counts, dtype=np.float64)
        self.msi = np.asarray(self.msi.toarray() if sp.issparse(self.msi) else self.msi, dtype=np.float64)
        self.xy = np.asarray(self.xy, dtype=np.float64)
        self.pitch = float(self.pitch)
        n, n_genes = self.counts.shape
        if self.msi.ndim != 2 or self.msi.shape[0] != n or self.xy.shape != (n, 2):
            raise ValueError("counts, msi and xy must have one row per spot, and xy two columns")
        if not (np.isfinite(self.msi).all() and np.isfinite(self.xy).all()):
            raise ValueError("msi and xy must be finite")
        if (self.counts.data < 0).any() or np.abs(self.counts.data - np.rint(self.counts.data)).max(initial=0) > 1e-6:
            raise ValueError("counts must be raw counts: molecules are split at random between two halves")
        if self.grid not in ("hex", "square"):
            raise ValueError("grid must be 'hex' or 'square'")
        self.genes = np.arange(n_genes).astype(str) if self.genes is None else np.asarray(self.genes).astype(str)
        self.mz = np.arange(self.msi.shape[1]) if self.mz is None else np.asarray(self.mz)
        if len(self.genes) != n_genes or len(self.mz) != self.msi.shape[1]:
            raise ValueError("genes and mz must have one entry per column")


def shared_counts(sections, min_shared=100):
    """Count matrices restricted to the genes that all sections share, in the order of the first section."""
    first = sections[0].genes
    if all(np.array_equal(s.genes, first) for s in sections[1:]):
        return [s.counts for s in sections]
    common = set(first).intersection(*[set(s.genes) for s in sections[1:]])
    shared = [g for g in dict.fromkeys(first) if g in common]
    if len(shared) < min_shared:
        raise ValueError("the sections share only %d genes" % len(shared))
    out = []
    for s in sections:
        column = {}
        for j, g in enumerate(s.genes):
            column.setdefault(g, j)
        out.append(s.counts[:, [column[g] for g in shared]])
    return out
