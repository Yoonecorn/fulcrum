# Fulcrum

[![PyPI](https://img.shields.io/pypi/v/fulcrum-sc.svg)](https://pypi.org/project/fulcrum-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/openevidence/fulcrum/blob/main/LICENSE)

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

Fulcrum finds which cell populations change in abundance and which change their gene expression across donors in single-cell studies, without requiring pre-defined clusters or dataset-specific tuning.

![Fulcrum overview: accuracy against existing methods, null calibration under unequal depth, optional cell-type labels, and million-cell memory scaling](https://raw.githubusercontent.com/openevidence/fulcrum/main/figures/fulcrum_overview.png)

*Overview figure. **A**, Mean AUPRC on 16 held-out cohorts (>1.5M cells, 160 planted studies) and false-alarm rate across 32 unchanged studies (reference blind benchmark measured on v0.21.0). **B**, False-alarm rates with 95% Wilson intervals (orange: above the nominal 5%) across donor shuffles, 3× read-depth gaps, simulated multi-group controls, and simulated expression controls in which the donors of one group vary far more than those of the other. Three of the 12 are clearly above 5%: abundance on the 80 held-out donor shuffles (8 false alarms; propeller had 4), and expression with unequally variable groups at 4 against 8 donors (11%) and 6 against 6 (16%; see Important Usage Notes). The four rows on held-out cohorts were measured on v0.21.0, the others on this release. **C**, Fulcrum, propeller, and edgeR given the same cell-type labels across 46 held-out public cohorts (4M cells, 273 studies), alongside label-free Fulcrum. **D**, Peak memory and run time on CPU with zero temporary disk files; only the lupus atlas is real data (in-memory 45.1 GiB reference measured on v0.19.0, where backed mode used 12.6 GiB with identical gene calls).*

## Why Fulcrum

- **Finds fine-grained changes without clusters.** Cluster-based pseudobulk methods miss rare subpopulations, continuous trajectories, and shifts inside a broad cell type. Fulcrum partitions cells across a multi-scale forest of randomized trees and tests every population at the donor level.
- **Resists compositional closure.** When one large cell type expands sharply, neighborhood tests often flag most unchanged cells as depleted. Fulcrum anchors its baseline with a two-walker spectral gauge so unchanged populations stay centered at zero, and warns whenever the reference baseline is ambiguous.
- **Separates abundance, sequencing depth, and gene expression.** When you pass raw counts, Fulcrum equalizes sequencing depth and donor cell counts across conditions before testing both abundance and per-population gene expression, keeping false alarms near 5% across unequal-depth controls.
- **Scales to millions of cells on ordinary hardware.** Backed HDF5 inputs, a compact sparse count representation, a matrix-free donor-space solver, and optional compiled loops run a 1.26-million-cell, 30,000-gene lupus atlas in 17.4 GiB of RAM (81 min on 16 virtual CPUs) and a 2,600-donor, 30,000-gene backed biobank in 2.7 GiB (5.6 min on 8) with zero temporary disk files. A test of abundance alone, from an embedding of a million cells in 50 dimensions, takes 2.0 GiB (1.6 min on 4).

## Installation

```bash
pip install fulcrum-sc
```

Everything runs on ordinary CPUs, and the compiled loops for alignment and expression always do. With PyTorch, an NVIDIA GPU can take over some other steps (`device="cuda"`). Results are the same. On an NVIDIA L4 beside eight CPU cores, run times were about the same too:

```bash
pip install "fulcrum-sc[gpu]"
```

## Quickstart

Fulcrum reads in-memory or backed `AnnData` objects (`.h5ad`), single or multi-file `.pbx` cell archives, and raw NumPy arrays.

```python
import anndata as ad
import fulcrum as fl

adata = ad.read_h5ad("cohort.h5ad", backed="r")  # or pass "cohort.pbx" directly

res = fl.fit(
    adata,
    design="~ condition + batch + age",
    sample_key="donor_id",
    contrast="condition",       # supports multi-group contrasts, splines, and paired designs
    block_key=None,             # set to patient_id for repeated biopsies or timepoints
    use_rep="X_pca",            # any cell embedding (X_meniscus, X_pca, X_scVI, etc.)
    layer="counts",             # raw integer counts enable depth equalization and expression testing
    label_key=None,             # optional column of trusted cell-type labels
    test_intrinsic=True,
    align="auto",
    device="auto",
)

print(f"Abundance hits: {res.da_sig.mean():.1%}")
print(res.leaf_table.head())
if res.state_sig is not None:
    print(f"Expression hits: {res.state_sig.mean():.1%}")
    print(res.gene_table(top_n=20))
```

For raw arrays without `AnnData`:

```python
res = fl.fit_arrays(
    Z=embedding,                # (N, K) array of cell coordinates
    sample_ids=donor_ids,       # (N,) donor label per cell
    sample_meta=donor_df,       # DataFrame indexed by donor ID
    design="~ condition + batch",
    contrast="condition",
)
```

## Headline Results

To check an installation yourself, clone this repository and run any of these; none needs more than `pip install fulcrum-sc`:

- `python3 benchmarks/reproduce_public.py`: planted changes, negative controls and exact reproducibility, on simulated cohorts (one to two minutes).
- `python3 benchmarks/reproduce.py --quick`: a second simulated suite with stricter controls (about a minute).
- `python3 benchmarks/reproduce.py --all --data-dir ./data`: also downloads two public cohorts, Wilk COVID-19 and the Perez lupus atlas (over an hour, about 18 GB of RAM).

The held-out comparisons in the table are not part of these scripts.

| Benchmark | Fulcrum | Reference / Comparator |
|---|---|---|
| Held-out abundance (16 cohorts, >1.5M cells) | **0.373** AUPRC, 0/32 unchanged nulls | propeller 0.279 AUPRC (2/32 unchanged; 4/80 vs 8/80 donor shuffles) |
| Unequal-depth controls (100 3× thinned splits, Wilk & Kong) | **6%** abundance, **1%** expression alarms | Nominal 5% error rate (3-arm held-out depth: 0/16 abundance, 1/16 expression) |
| Annotated cell types (46 public cohorts, 4M cells) | **0.649** AUPRC, **6%** false calls | propeller 0.614 AUPRC (32% false calls) |
| Multi-group expression (simulated 3–4 arm controls) | **5%** null alarms, **100%** planted recall | Exact multi-group quadratic contrast |
| Perez lupus atlas (1.26M cells, 274 donors, 30k genes) | **17.4 GiB** backed RAM, 0 temp files | 45.1 GiB in-memory on v0.19.0 (2.6× memory reduction) |
| Embedding only (1M simulated cells, 50 dimensions, 24 donors) | **2.0 GiB** RAM | 3.2 GiB on the release before this one |

The unequal-depth, lupus and embedding-only rows were measured on this release. The held-out, annotated and multi-group rows were measured on earlier releases and not repeated, and neither were panels A and C of the figure, the held-out rows of its panel B, and the in-memory reference in panel D.

## How It Works

Fulcrum runs a single statistical pipeline across binary, continuous, paired, and multi-group designs. When raw integer counts are supplied, it equalizes sequencing depth and donor cell counts across multiple stratified looks without copying the count matrix. It then grows a 32-tree multi-scale forest along top local covariance eigenvectors, aligns technical donor shifts in streaming blocks, and anchors the compositional baseline with two-walker heat-trace weights:

$$
\tilde{v}_m \propto \left(1 - e^{-N_{\text{eff}} \omega_m}\right) \frac{D_{\text{eff}}(m)}{D} \left(e^{-2 \tau_{\text{comp}} L}\right)_{mm}
$$

Donor-level abundance shifts are scored across all 32 trees using multi-scale empirical-Bayes moderation, evidence that weighs each population beside its closest relative, and a wild cluster bootstrap that accounts for shared donor noise, while intrinsic gene-expression shifts are calibrated by donor-label permutations with per-population gene attribution. See [docs/DEPTH_AND_EXPRESSION.md](https://github.com/openevidence/fulcrum/blob/main/docs/DEPTH_AND_EXPRESSION.md) for the mathematical details.

## Important Usage Notes

- **Pass raw counts when sequencing depth differs.** Log-normalized or scaled inputs cannot be depth-equalized from embeddings alone; pass raw integer counts via `layer=` (or include `log_depth` in `design`).
- **Use `labels=` / `label_key=` only with trusted annotations.** Supplying cell-type labels improves accuracy when the biological shift aligns with those boundaries. When labels are uncertain or noisy, use the default label-free setting (`label_key=None`).
- **Multi-file `.pbx` inputs with separate embeddings.** When passing a list of `.pbx` files with per-file `latent` embeddings, Fulcrum omits them by default with a warning and computes one shared embedding from counts, by [Meniscus](https://github.com/openevidence/meniscus) if version 0.23.0 or later is installed and by PCA if not (pass `allow_separate_latents=True` only when files already share an aligned embedding).
- **Groups whose donors vary unequally in expression.** If the donors of one group vary far more than those of the other, expression can be called without any change: in 16% of simulated studies with six against six donors, 11% with four against eight, and 5% with three against twelve, where 5% is the nominal rate. Few of the genes that do change are named in such studies. Groups that vary alike stay at 5%.
- **Neighboring populations.** When one population changes strongly, an unchanged one that overlaps it, even slightly, can be called with it. Check effect sizes before reading a border as a change.
- **Expression calls depend on the seed in large, mixed cohorts.** Between two seeds, up to 10% of cells in a COVID-19 blood cohort changed their expression call, or 16% with another embedding. In a three-group gut cohort it was 7%, but between 800 and 3,800 cells were called; with a different embedding, up to 46% changed in version 0.23.0. Run several seeds, keep what is called in most of them, and rely on the top genes more than on exact borders. Abundance calls vary less (3% of cells at most in these cohorts).
- **When most cells shift, the baseline can be wrong.** Proportions alone cannot tell a growing majority from a shrinking minority. In two of six planted studies in which more than half of the cells shifted, nearly all called cells were unchanged ones. Fulcrum warns via `result.alt_reference_lfc_shift` when no baseline holds a majority of the reference weight, but not in every such case.
- **Very small cohorts.** Designs with a single donor on one side abstain when they cannot support a valid test.

## Citation & Links

Full version history and historical release notes live in [CHANGELOG.md](https://github.com/openevidence/fulcrum/blob/main/CHANGELOG.md). For citation details see [CITATION.cff](https://github.com/openevidence/fulcrum/blob/main/CITATION.cff):

```bibtex
@software{tarashansky2026fulcrum,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {Fulcrum: Zero-Tuning Continuous Manifold Differential Abundance and Transcriptional State-Shift Inference},
  year    = {2026},
  url     = {https://github.com/openevidence/fulcrum},
  note    = {Corresponding author: OpenEvidence}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
