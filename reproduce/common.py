"""Folders, datasets, seeds and statistics that the scripts share.

All files are below one folder, given by the environment variable TWOFOLD_DATA (default: ./data):
    raw/         downloads
    sections/    input of the analyses, one file per section: <dataset>/<section>.h5ad, as written by save()
    embeddings/  representations, written by representations.py
    results/     tables, written by the analysis scripts
"""
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import twofold

DATA = Path(os.environ.get("TWOFOLD_DATA", "data"))
RAW, SECTIONS, EMBEDDINGS, RESULTS = DATA / "raw", DATA / "sections", DATA / "embeddings", DATA / "results"

# section -> individual. The random seeds refer to the order of the sections.
DATASETS = {
    "MB": {"V11L12-038_A1": "mPD3", "V11L12-038_B1": "mPD3", "V11L12-038_D1": "mPD3", "V11L12-109_A1": "mPD1", "V11L12-109_B1": "mPD3",
           "V11L12-109_C1": "mPD4", "V11T16-085_A1": "mPD1", "V11T16-085_B1": "mPD3", "V11T16-085_C1": "mPD4"},
    "ccRCC": {s: s for s in ("Y7_T", "R114_T", "S15_T", "X49_T", "Y27_T")},
    "PCa": {"%s_%s" % (p, tissue): p for p in ("PWB929", "PWB931", "PWB934", "PWB941", "PWB943", "PWB947", "PWB950", "PWB952")
            for tissue in ("normal", "cancer")},
    "LUNG": {"d21_bleo_1": "d21_b1", "d21_bleo_2": "d21_b2", "d21_bleo_3": "d21_b3", "d21_bleo_4b": "d21_b4", "d21_bleo_5b": "d21_b5",
             "d21_bleo_6b": "d21_b6"},
    "RAT": {"AZX": "AZX"},
}
ANNOTATED = ("MB", "ccRCC", "PCa", "LUNG")                          # datasets with annotated regions
WITHOUT_REGIONS = ("d21_bleo_4b", "d21_bleo_6b", "AZX")             # sections without annotated regions
DEVELOPMENT = {"mPD1", "Y7_T", "PWB929", "PWB931", "d21_b1", "d21_b2"}      # individuals used to develop the method
NOT_A_REGION = {"unlabelled", "unlabeled", "unknown", "nan", "na", "none"}


def annotated_sections(dataset):
    return [s for s in DATASETS[dataset] if s not in WITHOUT_REGIONS]


def is_evaluation(dataset, name):
    return DATASETS[dataset][name] not in DEVELOPMENT


@dataclass
class Sample:
    """One section with its annotation."""
    dataset: str
    name: str
    individual: str
    section: twofold.Section
    labels: np.ndarray          # annotated region of every spot, "" if there is none
    side: np.ndarray            # MB: "lesioned" or "intact" side of the brain; "" elsewhere


def section_file(dataset, name):
    return SECTIONS / dataset / (name + ".h5ad")


def save(dataset, name, spots, counts, genes, msi, mz, xy, labels, side=None):
    """Writes a section. counts: spots x genes; msi: spots x features, the mean of the registered pixels of every spot, without log
    transformation; xy: positions in micrometres; labels: annotated regions, "" if there is none."""
    import anndata as ad
    import scipy.sparse as sp
    obs = pd.DataFrame({"label": np.asarray(labels).astype(str), "side": "" if side is None else np.asarray(side).astype(str)},
                       index=np.asarray(spots).astype(str))
    table = ad.AnnData(sp.csr_matrix(counts, dtype=np.float32), obs=obs, var=pd.DataFrame(index=np.asarray(genes).astype(str)))
    table.obsm["spatial"], table.obsm["msi"] = np.asarray(xy, float), np.asarray(msi, np.float32)
    table.uns["mz"] = np.asarray(mz).astype(str)
    path = section_file(dataset, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write_h5ad(path, compression="gzip")
    print("%s %s: %d spots, %d genes, %d MSI features, %d regions" % (dataset, name, *table.shape, table.obsm["msi"].shape[1],
                                                                     len(set(labels) - {""})), flush=True)


def load(dataset, name):
    import anndata as ad
    t = ad.read_h5ad(section_file(dataset, name))
    section = twofold.Section(counts=t.X, msi=t.obsm["msi"], xy=t.obsm["spatial"], genes=np.asarray(t.var_names), mz=t.uns["mz"])
    labels = np.array(["" if x.strip().lower() in NOT_A_REGION else x for x in t.obs["label"].astype(str)], dtype=object)
    return Sample(dataset, name, DATASETS[dataset][name], section, labels, t.obs["side"].astype(str).values)


def mz_values(names):
    """m/z in the names of the MSI features, NaN if a name has none."""
    return pd.Series(np.asarray(names).astype(str)).str.extract(r"(\d+\.\d+)")[0].astype(float).values


# ---------------------------------------------------------------------------------------------- statistics
def by_individual(table, value, keys):
    """Mean over repeats or seeds, then over the sections of an individual. Returns one row per individual and `keys`."""
    keys = list(keys)
    sections = table.groupby(keys + ["individual", "section"], as_index=False)[value].mean()
    return sections.groupby(keys + ["individual"], as_index=False)[value].mean()


def bootstrap_interval(values, n=2000, seed=12345):
    """95% interval of the mean over individuals."""
    v = np.asarray(values, float)
    means = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def signed_rank_p(differences):
    """Two-sided Wilcoxon signed-rank test; exact for up to 25 individuals without ties."""
    return float(wilcoxon(np.asarray(differences, float), alternative="two-sided").pvalue)


def holm(p):
    """P values adjusted by the method of Holm."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1.0)
    return out
