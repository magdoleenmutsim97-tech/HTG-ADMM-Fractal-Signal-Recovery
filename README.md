# HTG-ADMM: Sparse Signal Recovery on Non-Spectral Self-Similar Measures

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24686225.svg)](https://doi.org/10.5281/zenodo.24686225)

Official reproducible Python implementation and numerical benchmarks for the manuscript:  
**"A Measure-Calibrated Hybrid Tree-Greedy and Augmented Lagrangian Framework for Sparse Signal Recovery on Non-Spectral Self-Similar Measures"**  
**Author:** Magdoleen Mutseam Mudawi (Department of Mathematics, Sudan International University)

## Overview
Self-similar fractal measures—such as the classical middle-third Cantor measure $\mu_{1/3,2}$, non-divisible consecutive-digit measures $\mu_{1/6,4}$, and biased Cantor measures—fail to admit orthogonal exponential bases or Fourier frames. This repository implements **HTG-ADMM**, a parameter-adaptive hybrid optimization framework combining:
- **Exact Multiscale Leaf Operator Factorization** ($\Phi = D_{\hat{\mu}}^{(n)} A W_p^{1/2}$) on symbolic $q$-adic trees $\Sigma_q^n$, explicitly isolating inverse-weight noise sensitivity ($p_\sigma^{-1/2}$) on low-mass fractal cells.
- **Curvature-Minimal Exact Log-Sum Proximal Splitting** ($\alpha_k = \kappa^2 \lambda_k / \beta$, $\kappa > 1$) in measure-calibrated coordinates $u = W_p^{1/2} x$, guaranteeing $\mu_z$-strong convexity and an exact closed-form proximal map with zero shape hyperparameter tuning.
- **Active Leaf Subspace Pursuit** with adaptive noise-floor support thresholding and optional post-thresholded Ordinary Least Squares (`use_ols`) refinement.

## Key Benchmark & Paired Ablation Highlights
- **Oracle-Fair Medium-Scale Benchmarks ($N \le 1024$):** Even when full-space convex $u$-space and $x$-space $\ell_1$ ADMM baselines are granted oracle grid-tuned regularization parameters $\lambda^*$, parameter-adaptive HTG-ADMM reduces relative $L^2(\mu)$ error by **40.5%–46.1%** on uniform non-spectral measures and by **42.9%–44.1%** on biased non-frame Cantor measures ($p = [0.3, 0.7]$).
- **Large-Scale Noisy Regime ($N = 4096, m = 420, s = 85, \text{SNR} = 22\text{ dB}$):** Over 15 independent timing runs, HTG-ADMM achieves **18.4% lower error** than Orthogonal Matching Pursuit (OMP) (`0.07281` vs. `0.08919`) with a **6.34× median speedup** (`0.1009 s` vs. `0.6395 s`), alongside **25.7% lower error** and a **16.09× median speedup** over oracle-tuned Iteratively Reweighted $\ell_1$ (IRL1), while adaptively estimating final support cardinality without enforcing hard $|F| = s$ (unlike exact-$s$ CoSaMP in calibrated $u$-space).
- **Controlled 30-Trial Paired Ablation ($95\%$ Student-$t$ CIs):** Confirms that exact nonconvex log-sum proximal splitting is the decisive accuracy driver ($\Delta\text{Err} = +0.84371$, $95\%$ CI $[+0.81125, +0.87617]$ when replaced by $\ell_1$), and clarifies when omitting unregularized OLS (`use_ols=False`) mitigates low-mass noise amplification under imperfect support ($\Delta\text{Err} = -0.00925$, $95\%$ CI $[-0.01190, -0.00660]$).

## Repository Contents
- `htg-admm.ipynb`: Unified reproducible Jupyter/Kaggle notebook generating all synchronized benchmark tables (`Table 1`–`Table 3`), oracle parameter sweeps, paired confidence intervals, and 300-DPI figures.
- `fractal_signal_recovery_upgraded.png`: Synchronized relative $L^2(\mu)$ error and 9-run median CPU time on biased non-frame Cantor measures ($\rho = 1/4, p = [0.3, 0.7]$).
- `snr_and_largescale_benchmark.png`: $10$–$35\text{ dB}$ SNR sweep ($N = 512$) and 15-run median runtime comparison at $N = 4096$ (including OMP, CoSaMP, IRL1, and Full $\ell_1$ ADMM).

## Citation & Archival DOI
Archived permanently on Zenodo: https://doi.org/10.5281/zenodo.24686225

## Requirements
- Python 3.8+ (`numpy`, `scipy`, `pandas`, `matplotlib`)
