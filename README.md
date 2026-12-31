# Twofold

Twofold integrates spatial transcriptomics with mass spectrometry imaging (MSI) of the same tissue. It has two parts:

- **A joint representation** for spatial regions and other downstream analyses. The transcriptome is denoised by a filter and a small network that learn from held-out molecules, and is joined with the MSI components that have spatial structure. It is meant for transcriptomes with few reads. **Twofold** is trained on all sections of a tissue; **Twofold-S** works on one section without a network.
- **A test for MSI-specific signals.** It finds MSI features whose spatial structure the transcriptome does not explain, and accounts for registration error and sequencing depth.

This is the code of the method in the paper *Twofold: Integrating Mass Spectrometry Imaging with Low-Depth Spatial Transcriptomics and Detecting Signals beyond the Transcriptome*.

## Installation

Python 3.9 or later. A GPU is optional and only used by Twofold.

```
git clone https://github.com/yongzhuangliulab/Twofold.git
cd Twofold
pip install .
python example.py
```

`example.py` runs both parts on simulated sections in about a minute.

## Input

The two modalities must be registered, with one MSI spectrum per spot. In the paper, a spot received the mean of the MSI pixels within 75 µm of its center.

```python
import twofold

section = twofold.Section(
    counts=counts,    # spots x genes, raw transcript counts
    msi=msi,          # spots x features, intensities without log transformation
    xy=xy,            # spots x 2, positions in micrometres
    genes=genes,      # gene names
    mz=mz,            # m/z values or names of the features
)
```

The defaults are for Visium. For binned pixels, set `grid="square"` and `pitch` to the pixel size in micrometres.

## Joint representation

```python
results = twofold.integrate(sections, seeds=(0, 1, 2))    # Twofold: list of sections from one tissue and platform
results[0].embeddings                                     # first section: one matrix (spots x d) per training seed

result = twofold.integrate_single(section)                # Twofold-S
result.embedding                                          # spots x d
```

The first `n_transcriptome` columns are the transcriptome side, and the others are the MSI components that passed the gate.

## Test for MSI-specific signals

```python
signals = twofold.msi_specific_signals(section, sigma=130)
signals.table        # effect size, standard error, q value and call of every feature, sorted by effect size
signals.residuals    # spots x features: the part of each feature that the transcriptome does not explain
```

`sigma` is the assumed registration error in micrometres. A larger value, such as 200, is more cautious. A known ion can be tested through its m/z window, for example `windows={"drug": (550.150, 550.165)}`.

## Scripts of the paper

The folder `reproduce/` holds the first scripts behind the results of the paper. The usage is at the top of each script.

| File | Content |
|---|---|
| `gain.py` | gain from MSI at seven sequencing depths, and share of the MSI that the transcriptome predicts |
| `representations.py` | Twofold, Twofold-S and two baselines at five sequencing depths: decoding, recovery and clustering |
| `readouts.py` | the readouts of a representation |
| `common.py` | datasets, file format of a section, statistics |

They also need `anndata`, and one file per section with the registered MSI; `save` in `common.py` writes this file. The scripts that prepare these files from the public data, the comparison methods, the evaluation of the test and the figures are being organized and will be added step by step.

## Files

| File | Content |
|---|---|
| `twofold/model.py` | Twofold and Twofold-S |
| `twofold/denoise.py` | shared directions, molecule splitting, linear filter |
| `twofold/network.py` | residual network and its training |
| `twofold/gate.py` | selection of the spatially structured MSI components |
| `twofold/signals.py` | test for MSI-specific signals |
| `twofold/data.py`, `preprocess.py`, `spatial.py` | input, normalization, neighborhoods and spatial statistics |

## License

MIT
