# Auto-OSL

Auto-OSL extends Optimal Sparse Lifting with regularized precision-weighted geometry for similarity retrieval. The study reports improved neighborhood recovery, with particularly large gains on several anisotropic, low-effective-rank datasets.

**Paper (unpublished):** [Auto-OSL: Precision-Induced Geometry for Sparse Representation Learning](https://www.acgardner.dev/assets/olspaper-BfVUuX4x.pdf)

## Headline Results

Selected results from Appendix D, Table 5:

| Dataset | Effective Rank ($R_{\mathrm{eff}}$) | Euclidean OSL P@100 | Auto-OSL P@100 | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Loukia | 1.13 | 0.1096 | **0.3036** | **2.77×** |
| Dioni | 1.16 | 0.1421 | **0.3270** | **2.30×** |
| Pavia University | 1.41 | 0.1341 | **0.4384** | **3.27×** |
| Houston 13 | 1.46 | 0.0664 | **0.4904** | **7.39×** |
| Pavia Center | 1.77 | 0.1325 | **0.2636** | **1.99×** |
| SIFT1M | 8.28 | 0.3579 | **0.4506** | **1.26×** |
| MNIST | 32.35 | 0.3332 | **0.6196** | **1.86×** |
| GloVe 300D | 184.46 | 0.1950 | **0.2319** | **1.19×** |


**P@100:** original-neighbor recovery after lifting. **Effective rank:** covariance's effective spectral dimensionality. **Improvement:** Auto-OSL / Euclidean OSL precision.

## Contributions

**Anna Gardner:** problem formulation; theory and proofs for the covariance-aware extension; figures; implementation and analysis of selected benchmark metrics.

**Zhe Wang:** baseline OSL methods and Frank-Wolfe solver; experimental harness and benchmark runner; data preparation; implementation of selected benchmark metrics.

## Motivation

OSL (Li et al., *Fast Similarity Search via Optimal Sparse Lifting*, 2018) learns similarity-preserving sparse binary codes and an operator for new inputs. Under anisotropy, Euclidean objectives can favor dominant variance directions over weaker, potentially informative structure. Hyperspectral imagery exemplifies this problem; length normalization does not remove it.

## Method

The [implementation](script_open/osl_repro/model.py) retains OSL's two stages:

1. Learn sparse codes $Y$ with $Y^T Y \approx X^T X$ through Frank–Wolfe-style updates and top-k binarization.
2. Learn a sparse operator $W$ using $\operatorname{tr}(R^T P R)$, where $R=WX-Y$ and $P=(C+\lambda I)^\dagger$ for centered target-code covariance $C$. A diagonal variant uses reciprocal regularized variances.

This Mahalanobis-style weighting is designed to reduce domination by high-variance directions; regularization limits amplification of low-variance directions. Encoding selects the largest `hash_length` entries of $Wx$ as binary activations.

## Experiments

The paper evaluates retrieval, label consistency, ranking, noise stability, and neighborhood structure preservation on hyperspectral imagery, MNIST, SIFT1M, and GloVe 300D.

The separate [repository benchmarks](results/final/final_results_report.md) compare Euclidean, diagonal-precision, and full-precision OSL; the runner adds random sparse and dense baselines. It measures neighbor overlap, same-label precision, and fit/encode/query times on centered, L2-normalized inputs.

## Repository

| Path | Contents |
| --- | --- |
| `script_open/run_dataset_benchmark.py` | Benchmark CLI |
| `script_open/osl_repro/` | Models, evaluation, and data loaders |
| `data/data_processed/` | Manifest and processed datasets |
| `results/final/` | Reports, configurations, and results |

## Usage

Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy h5py tifffile
```

Retrieve LFS datasets with `git lfs pull`. Supply a processed-data directory containing `manifest.json` with valid `output_path` entries. Each `.npz` needs `vectors`, `labels`, and `class_ids`.

From the repository root, run MNIST with the repository report's OSL settings:

```bash
python script_open/run_dataset_benchmark.py mnist \
  --data-dir /path/to/processed \
  --num-train 300 --num-eval 1000 --neighbor-k 100 \
  --output-dim 320 --hash-length 8 --row-active 8 \
  --y-iters 20 --w-iters 40 --covariance-reg 0.01 --seed 0
```

Output: `results/<dataset>_benchmark.json`. Use `--output` to change it; `--help` lists options. Per-dataset JSON files document configurations and data selections; the paper specifies the headline protocol.

## Citation

Zhe Wang and Anna Gardner. *Auto-OSL: Precision-Induced Geometry for Sparse Representation Learning.* April 2026. [Unpublished manuscript](https://www.acgardner.dev/assets/olspaper-BfVUuX4x.pdf).
