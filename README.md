# HTG-ADMM: Sparse Signal Recovery on Non-Spectral Self-Similar Measures

Official reproducible Python implementation and numerical benchmarks for the manuscript:
**"A Measure-Calibrated Hybrid Tree-Greedy and Augmented Lagrangian Framework for Sparse Signal Recovery on Non-Spectral Self-Similar Measures"**

## Overview
Self-similar fractal measures (such as the middle-third Cantor measure $\mu_{1/3,2}$, consecutive-digit measures $\mu_{1/6,4}$, and biased Cantor measures) fail to admit orthogonal exponential bases or Fourier frames. This repository implements **HTG-ADMM**, combining:
- **Exact Multiscale Leaf Operator Factorization** on $q$-adic symbolic trees $\Sigma_q^n$.
- **Curvature-Minimal Exact Log-Sum Proximal Splitting** in measure-calibrated coordinates.
- **Sibling-Grouped Leaf Support Pursuit** coupled with low-dimensional subspace nonconvex ADMM.

## Repository Contents
- `htg-admm.ipynb`: Reproducible Kaggle/Jupyter notebook generating all benchmark tables, ablation studies, and figures.
- `fractal_signal_recovery_upgraded.png`: Relative $L^2(\mu)$ error and CPU time on biased non-frame Cantor measures.
- `snr_and_largescale_benchmark.png`: Noise robustness (SNR sweep) and large-scale execution speedup ($N = 4096$).

## Requirements
- Python 3.8+ (`numpy`, `pandas`, `matplotlib`)
