"""Joint representation of transcriptome and MSI: Twofold (all sections of a tissue) and Twofold-S (one section)."""
from dataclasses import dataclass
from typing import List

import numpy as np

from .data import shared_counts
from .denoise import crossfit_directions, linear_filter, project, random_folds, split_molecules
from .gate import msi_side
from .preprocess import expression_matrix, variable_genes
from .spatial import NEIGHBORS, first_ring, ring, row_mean


@dataclass
class Representation:
    """Result for one section.

    embeddings : one matrix per training seed (spots x d): the transcriptome side, then the admitted MSI components
    n_transcriptome : number of columns of the transcriptome side
    admitted   : one boolean per MSI principal component, True if it passed the gate
    shift      : estimated shift between the modalities (dx, dy) in micrometres
    """
    embeddings: List[np.ndarray]
    n_transcriptome: int
    admitted: np.ndarray
    shift: np.ndarray

    @property
    def embedding(self):
        """Representation of the first training seed."""
        return self.embeddings[0]


class _Neighborhood:
    """Ring averages and cross-fitting folds of one section."""

    def __init__(self, section):
        xy, pitch = section.xy, section.pitch
        self.smooth, self.first = first_ring(xy, pitch, NEIGHBORS[section.grid])
        self.second_ring = ring(xy, pitch, 2)
        self.second = row_mean(self.second_ring)
        self.rings = [(self.first > 0).astype(np.float64), self.second_ring, ring(xy, pitch, 3)]
        self.folds = random_folds(len(xy))


def _rescale(z, reference):
    sd = z.std(0)
    return z * np.where(sd > 1e-9, reference.std(0) / np.maximum(sd, 1e-9), 1.0)


def _two_scales(z, reference, smooth):
    """The denoised scores and their one-hop mean, each coordinate with the standard deviation of the reference."""
    return np.hstack([_rescale(z, reference), _rescale(smooth @ z, reference)]) / np.sqrt(2.0)


def _denoise(counts, neighborhoods):
    """Directions shared by the given sections, and the linear filter of every section."""
    genes = variable_genes(counts)
    X = [expression_matrix(C, genes) for C in counts]
    directions = crossfit_directions(X, [h.rings[0] for h in neighborhoods], [h.folds for h in neighborhoods])
    references = [h.smooth @ project(x, h.folds, directions) for x, h in zip(X, neighborhoods)]
    filters = [linear_filter(split_molecules(C, genes, h.folds, directions), h.first, h.second, h.folds)
               for C, h in zip(counts, neighborhoods)]
    return genes, directions, references, filters


def _join(section, neighborhood, sides):
    msi = msi_side(section, neighborhood.smooth, neighborhood.second_ring)
    return Representation(embeddings=[np.hstack([T, msi.scaled(T)]) for T in sides], n_transcriptome=sides[0].shape[1],
                          admitted=msi.admitted, shift=msi.shift)


def integrate(sections, seeds=(0,), device="auto", training=None):
    """Twofold: joint representations of all sections of one tissue.

    sections : list of Section, from the same tissue and platform
    seeds    : training seeds of the residual network; one representation per seed (the paper averages readouts over 0, 1, 2)
    device   : "auto" (GPU if there is one), "cpu" or "cuda"
    training : network.Training with other settings than the defaults
    Returns a list with one Representation per section."""
    from .network import CountModel
    counts = shared_counts(sections)
    neighborhoods = [_Neighborhood(s) for s in sections]
    genes, directions, references, filters = _denoise(counts, neighborhoods)
    model = CountModel(counts, genes, [h.rings for h in neighborhoods], [h.folds for h in neighborhoods], directions, filters,
                       training, device)
    networks = [model.fit_network(seed) for seed in seeds]
    out = []
    for i, (section, h) in enumerate(zip(sections, neighborhoods)):
        z = filters[i].scores
        corrected = [z if net is None else z + model.correct(net, i, seed) for net, seed in zip(networks, seeds)]
        out.append(_join(section, h, [_two_scales(v, references[i], h.smooth) for v in corrected]))
    return out


def integrate_single(section):
    """Twofold-S: joint representation of one section. The directions come from the section itself and there is no network,
    so PyTorch and a GPU are not needed. Returns a Representation."""
    h = _Neighborhood(section)
    _, _, references, filters = _denoise([section.counts], [h])
    return _join(section, h, [_two_scales(filters[0].scores, references[0], h.smooth)])
