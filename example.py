"""Twofold on simulated sections. Runs in about a minute on a laptop without a GPU.

    python example.py
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

import twofold
from twofold.network import Training
from twofold.spatial import tile_folds

N_REGIONS, N_GENES, N_FEATURES = 5, 1500, 80


def simulate(rng, expression, intensity, molecules):
    """A section with five tissue regions that both modalities report. Feature 0 also has a pattern of its own."""
    x, y = np.meshgrid(np.arange(32), np.arange(36))
    xy = np.c_[(x + 0.5 * (y % 2)).ravel(), y.ravel() * np.sqrt(3) / 2] * 100.0                  # Visium grid, micrometres
    centers = xy[rng.choice(len(xy), 3 * N_REGIONS, replace=False)]
    region = ((xy[:, None] - centers[None]) ** 2).sum(-1).argmin(1) % N_REGIONS
    counts = rng.poisson(molecules * expression[region] * rng.lognormal(0, 0.4, (len(xy), 1)))
    signal = intensity[region] + rng.normal(0, 1, (len(xy), N_FEATURES))
    signal[:, 0] += 2 * (np.sin(xy[:, 0] / 300) * np.sin(xy[:, 1] / 300) > 0)
    return region, twofold.Section(counts=counts, msi=np.exp(3 + signal), xy=xy, genes=["gene%d" % g for g in range(N_GENES)],
                                   mz=["feature%d" % m for m in range(N_FEATURES)])


def accuracy(representation, region, xy):
    """Share of spots whose region is predicted correctly by a model fitted on other tiles of the section."""
    folds, correct = tile_folds(xy), np.zeros(len(xy), bool)
    for f in np.unique(folds):
        model = LogisticRegression(max_iter=1000).fit(representation[folds != f], region[folds != f])
        correct[folds == f] = model.predict(representation[folds == f]) == region[folds == f]
    return correct.mean()


rng = np.random.default_rng(0)
expression = rng.gamma(0.5, 1, N_GENES) * rng.lognormal(0, 0.25, (N_REGIONS, N_GENES))
expression /= expression.sum(1, keepdims=True)
intensity = rng.normal(0, 0.25, (N_REGIONS, N_FEATURES))

print("Joint representation of two sections with 30 molecules per spot")
data = [simulate(rng, expression, intensity, molecules=30) for _ in range(2)]
short = Training(max_steps=300, decoder_max_steps=300)                      # for the example only; leave it out for real data
results = twofold.integrate([section for _, section in data], training=short)
for (region, section), result in zip(data, results):
    transcriptome = result.embedding[:, :result.n_transcriptome]
    print("  %d spots, %d of %d MSI components admitted; accuracy of the regions: transcriptome side %.2f, both modalities %.2f" % (
        len(region), result.admitted.sum(), len(result.admitted), accuracy(transcriptome, region, section.xy),
        accuracy(result.embedding, region, section.xy)))

print("Test for MSI-specific signals, 5,000 molecules per spot")
_, section = simulate(rng, expression, intensity, molecules=5000)
print(twofold.msi_specific_signals(section).table.head(3).to_string(index=False, float_format=lambda v: "%.2g" % v))
