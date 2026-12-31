"""Gain from MSI by sequencing depth, and share of the MSI that the transcriptome predicts (Figure 1b, c; Table S2).

    python gain.py run --jobs 32 [--dataset MB] [--fraction 1 0.025]
    python gain.py summary

Regions are decoded from the smoothed principal components of the transcriptome with and without those of the MSI. The gain is
corrected by the gain with MSI permuted across spots. The complete run has 649 settings of a section, a depth and a repeat."""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as C
import readouts as R
from twofold.preprocess import expression_matrix, most_variable, normalize_msi, principal_components, thin, variable_genes, zscore
from twofold.spatial import first_ring

FRACTIONS = (1.0, 0.5, 0.25, 0.1, 0.05, 0.025, 0.01)
N_REPEATS, N_PERMUTATIONS = 3, 5
OUT = C.RESULTS / "gain"


def components(counts):
    return principal_components(expression_matrix(counts, variable_genes([counts])))


def run(dataset, name, fraction, repeat):
    out = OUT / ("%s_%s_%g_%d.csv" % (dataset, name, fraction, repeat))
    if out.exists():
        return
    s = C.load(dataset, name)
    section, counts = s.section, s.section.counts
    if fraction < 1:
        seed = 20261207 + 1_000_000 * repeat + 1000 * FRACTIONS.index(fraction) + list(C.DATASETS[dataset]).index(name)
        counts = thin(counts, fraction, seed)
    smooth, _ = first_ring(section.xy, section.pitch)
    L = normalize_msi(section.msi)
    transcriptome, msi = components(counts), principal_components(zscore(L[:, most_variable(L, 2000)]))
    row = dict(dataset=dataset, section=name, individual=s.individual, fraction=fraction, repeat=repeat,
               median_umi=float(np.median(np.asarray(counts.sum(1)))))
    if dataset in C.ANNOTATED:
        T = smooth @ transcriptome
        permutations = [np.random.default_rng(20261206 + i).permutation(len(T)) for i in range(N_PERMUTATIONS)]
        alone, both = R.decode(T, s.labels, section.xy), R.decode(np.hstack([T, smooth @ msi]), s.labels, section.xy)
        permuted = [R.decode(np.hstack([T, smooth @ msi[p]]), s.labels, section.xy) for p in permutations]
        row.update(transcriptome=alone, both=both, permuted=np.mean(permuted), gain_uncorrected=both - alone,
                   gain=both - np.mean(permuted))
    if fraction == 1:
        row["share_predicted"] = R.share_predicted(transcriptome, smooth, zscore(L[:, most_variable(L, 500)]), section)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(out, index=False)
    print("%s %s, %g%% of the reads, repeat %d: gain %.3f" % (dataset, name, 100 * fraction, repeat, row.get("gain", np.nan)), flush=True)


def summary():
    table = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*.csv"))], ignore_index=True)
    table = table.reindex(columns=table.columns.union(["gain", "share_predicted"], sort=False))
    rows = []
    for (dataset, fraction), x in table[table.gain.notna()].groupby(["dataset", "fraction"]):
        row = dict(dataset=dataset, reads=fraction)
        for value in ("median_umi", "transcriptome", "both", "gain_uncorrected", "gain"):
            v = C.by_individual(x, value, ["dataset"])[value]
            row[value] = v.mean()
        row["individuals"], (row["gain_low"], row["gain_high"]) = len(v), C.bootstrap_interval(v)
        rows.append(row)
    if rows:
        gain = pd.DataFrame(rows).sort_values(["dataset", "reads"], ascending=[True, False])
        gain.to_csv(C.RESULTS / "gain.csv", index=False)
        print("Gain from MSI (mean over individuals, 95% interval)\n" + gain.round(3).to_string(index=False))
    share = C.by_individual(table.dropna(subset=["share_predicted"]), "share_predicted", ["dataset"])
    share = share.groupby("dataset").share_predicted.mean()
    share.to_csv(C.RESULTS / "share_predicted.csv")
    print("\nShare of the structured variance of the MSI that the transcriptome predicts\n" + share.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["run", "summary"])
    parser.add_argument("--dataset", nargs="+", choices=list(C.DATASETS), default=list(C.DATASETS))
    parser.add_argument("--fraction", nargs="+", type=float, choices=FRACTIONS, default=FRACTIONS)
    parser.add_argument("--jobs", type=int, default=1)
    a = parser.parse_args()
    if a.step == "run":
        settings = [(d, s, f, r) for d in a.dataset for s in C.DATASETS[d] for f in a.fraction for r in range(N_REPEATS if f < 1 else 1)
                    if d in C.ANNOTATED and s not in C.WITHOUT_REGIONS or f == 1]
        Parallel(n_jobs=a.jobs)(delayed(run)(*x) for x in settings)
    else:
        summary()
