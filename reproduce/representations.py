"""Twofold on real sections at five sequencing depths: decoding, recovery and clustering (Figures 3b and 4a, b; Tables S5 to S8, S10).

    python representations.py fit [--dataset MB] [--fraction 0.025]       one model per dataset and depth; a GPU is recommended
    python representations.py score --jobs 32
    python representations.py summary

Four representations are computed from the same thinned counts:
    PCs            30 principal components of the transcriptome, averaged over a spot and its first ring
    Concatenation  these components and the MSI components that passed the gate
    Twofold-S      the version for one section, without a network
    Twofold        trained on all sections of a tissue, three training seeds
`score` reads every folder in embeddings/, so another method can be scored in the same way. Its embedding of a section (spots in
the order of the prepared file) is stored as embeddings/<method>/<dataset>/<section>/<fraction>_seed<0, 1, 2>.npy; counts() gives
the thinned counts to run it on."""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as C
import readouts as R
import twofold
from twofold.preprocess import expression_matrix, principal_components, thin, variable_genes, zscore
from twofold.spatial import first_ring

FRACTIONS = (1.0, 0.1, 0.05, 0.025, 0.01)
SEEDS = (0, 1, 2)
OURS = ("PCs", "Concatenation", "Twofold-S", "Twofold")
OUT = C.RESULTS / "representations"


def counts(sample, fraction):
    """Counts of a section at one depth. The seeds are those of the paper."""
    if fraction == 1:
        return sample.section.counts
    dataset = ("PCa", "LUNG", "MB", "ccRCC").index(sample.dataset)
    depth = (0.1, 0.025, 0.05, 0.01).index(fraction)
    section = C.annotated_sections(sample.dataset).index(sample.name)
    return thin(sample.section.counts, fraction, 20261208 + 1_000_000 * dataset + 1000 * depth + section)


def embedding_file(method, dataset, name, fraction, seed):
    return C.EMBEDDINGS / method / dataset / name / ("%g_seed%d.npy" % (fraction, seed))


def fit(dataset, fraction, device):
    names = C.annotated_sections(dataset)
    if all(embedding_file("Twofold", dataset, n, fraction, k).exists() for n in names for k in SEEDS):
        return
    samples = [C.load(dataset, n) for n in names]
    sections = [twofold.Section(counts(s, fraction), s.section.msi, s.section.xy, s.section.genes, s.section.mz) for s in samples]
    pooled = twofold.integrate(sections, seeds=SEEDS, device=device)
    for name, section, result in zip(names, sections, pooled):
        smooth, _ = first_ring(section.xy, section.pitch)
        P = smooth @ principal_components(expression_matrix(section.counts, variable_genes([section.counts])))
        msi = zscore(result.embedding[:, result.n_transcriptome:])
        gated = np.hstack([P, msi * np.sqrt(P.var(0).sum() / len(result.admitted))])
        single = twofold.integrate_single(section).embedding
        for k, seed in enumerate(SEEDS):
            for method, X in zip(OURS, (P, gated, single, result.embeddings[k])):
                path = embedding_file(method, dataset, name, fraction, seed)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, X)
        print("%s %s, %g%% of the reads: %d of %d MSI components admitted" % (dataset, name, 100 * fraction, result.admitted.sum(),
                                                                            len(result.admitted)), flush=True)


def score(method, dataset, name, fraction):
    out = OUT / ("%s_%s_%s_%g.csv" % (method, dataset, name, fraction))
    if out.exists():
        return
    s = C.load(dataset, name)
    xy, rows, last = s.section.xy, [], None
    truth = R.removed_transcripts(s.section.counts, counts(s, fraction)) if fraction < 1 else None
    for seed in SEEDS:
        X = np.load(embedding_file(method, dataset, name, fraction, seed)).astype(np.float64)
        if last is None or not np.array_equal(X, last):             # the supervised readouts of equal embeddings are equal
            decoding, recovery, last = R.decode(X, s.labels, xy), np.nan if truth is None else R.recover(X, truth, xy), X
        rows.append(dict(method=method, dataset=dataset, section=name, individual=s.individual, fraction=fraction, seed=seed,
                         decoding=decoding, recovery=recovery, clustering=R.cluster(X, s.labels, seed)))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("%s, %s %s, %g%% of the reads: decoding %.3f" % (method, dataset, name, 100 * fraction, np.mean([r["decoding"] for r in rows])),
          flush=True)


def compare(table, value, method, other, fractions, reference=None):
    """Differences (one per evaluation individual) between two methods, paired by section and depth. With `reference`, the other
    method is taken at this depth."""
    v = table.groupby(["method", "individual", "section", "fraction"])[value].mean()
    a, b = v[method], v[other]
    a = a[a.index.get_level_values("fraction").isin(fractions)]
    if reference is None:
        d = a - b.reindex(a.index)
    else:
        d = a - b.xs(reference, level="fraction").reindex(a.index.droplevel("fraction")).values
    return d.dropna().groupby(["individual", "section"]).mean().groupby("individual").mean()


def summary():
    table = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*.csv"))], ignore_index=True)
    table = table[[C.is_evaluation(d, s) for d, s in zip(table.dataset, table.section)]]
    table.to_csv(C.RESULTS / "representations.csv", index=False)
    print("Means over the %d evaluation individuals" % table.individual.nunique())
    for value in ("decoding", "recovery", "clustering"):
        means = C.by_individual(table.dropna(subset=[value]), value, ["method", "fraction"])
        means = means.groupby(["method", "fraction"])[value].mean().unstack().iloc[:, ::-1]
        means["mean"] = means.mean(1)
        print("\n%s\n%s" % (value, means.round(3).to_string()))
        others = [m for m in table.method.unique() if m != "Twofold"]
        d = {m: compare(table, value, "Twofold", m, FRACTIONS) for m in others}
        p = {m: C.signed_rank_p(d[m]) for m in others}
        for m in others:
            print("    Twofold minus %-14s %+.3f, higher in %d of %d individuals, P = %.2g (not adjusted)" % (
                m, d[m].mean(), (d[m] > 0).sum(), len(d[m]), p[m]))
    print("\nDecoding with MSI and thinned reads minus decoding from the PCs of all reads")
    for fraction in FRACTIONS[1:]:
        d = compare(table, "decoding", "Twofold", "PCs", [fraction], reference=1.0)
        print("    %4g%% of the reads: %+.3f, higher in %d of %d individuals, P = %.2g" % (100 * fraction, d.mean(), (d > 0).sum(), len(d),
                                                                                         C.signed_rank_p(d)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["fit", "score", "summary"])
    parser.add_argument("--dataset", nargs="+", choices=C.ANNOTATED, default=C.ANNOTATED)
    parser.add_argument("--fraction", nargs="+", type=float, choices=FRACTIONS, default=FRACTIONS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--jobs", type=int, default=1)
    a = parser.parse_args()
    if a.step == "fit":
        for d in a.dataset:
            for f in a.fraction:
                fit(d, f, a.device)
    elif a.step == "score":
        methods = sorted(p.name for p in C.EMBEDDINGS.iterdir() if p.is_dir())
        settings = [(m, d, s, f) for m in methods for d in a.dataset for s in C.annotated_sections(d) for f in a.fraction
                    if all(embedding_file(m, d, s, f, k).exists() for k in SEEDS)]
        Parallel(n_jobs=a.jobs)(delayed(score)(*x) for x in settings)
    else:
        summary()
