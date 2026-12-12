"""
Reproducible Benchmark Suite for:
"A Measure-Calibrated Hybrid Tree-Greedy and Augmented Lagrangian Framework
for Sparse Signal Recovery on Non-Spectral Self-Similar Measures" (HTG-ADMM)

Author: Magdoleen Mutseam Mudawi
Affiliation: Department of Mathematics, Sudan International University
ORCID: https://orcid.org/0009-0002-7409-9835
Zenodo DOI: https://doi.org/10.5281/zenodo.24686225
"""

import time
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sp_stats

pd.set_option("display.width", 1000)
pd.set_option("display.max_columns", 10)


# =============================================================================
# 1. Self-Similar IFS & Calibrated Fractal Sensing System
# =============================================================================
class SelfSimilarIFS:
    def __init__(self, rho: float, digits: list, probs: list, depth: int):
        self.rho = rho
        self.digits = np.array(digits, dtype=float)
        self.probs = np.array(probs, dtype=float)
        self.q = len(digits)
        self.n = depth
        self.N = self.q ** self.n
        words = np.array(list(itertools.product(range(self.q), repeat=self.n)), dtype=int)
        powers = self.rho ** np.arange(1, self.n + 1)
        self.d_sigma = np.sum(self.digits[words] * powers[None, :], axis=1)
        self.p_sigma = np.prod(self.probs[words], axis=1)

    def mask_polynomial(self, zeta: np.ndarray) -> np.ndarray:
        phase = -2j * np.pi * self.rho * np.outer(zeta, self.digits)
        return np.exp(phase) @ self.probs

    def fourier_transform_mu(self, xi: np.ndarray, K_trunc: int = 35) -> np.ndarray:
        xi = np.atleast_1d(xi).astype(float)
        hat_mu = np.ones_like(xi, dtype=complex)
        for k in range(K_trunc):
            hat_mu *= self.mask_polynomial((self.rho ** k) * xi)
        return hat_mu

    def sample_admissible_frequencies(
        self, m: int, delta: float = 0.15, B0: float = 0.85
    ) -> np.ndarray:
        scale = (self.rho ** (-self.n)) * B0
        accepted = []
        while len(accepted) < m:
            cand = np.random.uniform(-scale, scale, size=m * 4)
            vals = self.fourier_transform_mu((self.rho ** self.n) * cand)
            accepted.extend(cand[np.abs(vals) ** 2 >= delta].tolist())
        return np.array(accepted[:m])

    def generate_sibling_grouped_signal(self, n_groups: int, sparsity: int) -> tuple:
        num_parents = self.N // self.q
        parent_probs = self.p_sigma.reshape(-1, self.q).sum(axis=1)
        parent_probs /= parent_probs.sum()
        chosen_parents = np.random.choice(num_parents, size=n_groups, replace=False, p=parent_probs)
        candidates = [p * self.q + j for p in chosen_parents for j in range(self.q)]
        support = np.sort(
            np.random.choice(candidates, size=min(sparsity, len(candidates)), replace=False)
        )
        x_true = np.zeros(self.N, dtype=complex)
        x_true[support] = np.random.uniform(1.0, 2.0, size=len(support)) * np.exp(
            1j * np.random.uniform(0, 2 * np.pi, size=len(support))
        )
        return x_true, support


def build_sensing_system(
    ifs: SelfSimilarIFS, freqs: np.ndarray, x_true: np.ndarray, snr_db: float = 30.0
):
    m = len(freqs)
    A = np.exp(-2j * np.pi * np.outer(freqs, ifs.d_sigma)) / np.sqrt(m)
    d_mu = ifs.fourier_transform_mu((ifs.rho ** ifs.n) * freqs)
    w_half = np.sqrt(ifs.p_sigma)
    clean_y = d_mu * (A @ (w_half * x_true))
    sig_power = np.linalg.norm(clean_y) ** 2 / m
    noise_std = np.sqrt(sig_power * (10 ** (-snr_db / 10.0)) / 2.0)
    y = clean_y + noise_std * (np.random.randn(m) + 1j * np.random.randn(m))
    return A, d_mu, w_half, y, y / d_mu


# =============================================================================
# 2. Proposed HTG-ADMM & Reference Baseline Solvers
# =============================================================================
def exact_logsum_prox(
    v: np.ndarray, lam_vec: np.ndarray, beta: float, alpha_vec: np.ndarray
) -> np.ndarray:
    q0 = np.abs(v)
    out = np.zeros_like(v, dtype=complex)
    mask = q0 > (lam_vec / beta)
    if np.any(mask):
        qm, am, lm = q0[mask], alpha_vec[mask], lam_vec[mask]
        disc = np.maximum(0.0, (qm + am) ** 2 - (4.0 * lm * am) / beta)
        r_star = 0.5 * ((qm - am) + np.sqrt(disc))
        out[mask] = (r_star / qm) * v[mask]
    return out


def complex_l1_prox(v: np.ndarray, tau: np.ndarray) -> np.ndarray:
    mag = np.abs(v)
    return np.maximum(0.0, 1.0 - tau / np.maximum(mag, 1e-15)) * v


def sibling_group_select(
    scores: np.ndarray, q: int, budget: int, omega: float = 0.45
) -> np.ndarray:
    if omega > 0.0:
        group_rms = np.linalg.norm(scores.reshape(-1, q), axis=1, keepdims=True) / np.sqrt(q)
        boosted = scores + omega * np.repeat(group_rms, q)
    else:
        boosted = scores
    return np.sort(np.argsort(boosted)[::-1][:budget])


def htg_admm_final(
    A,
    y_tilde,
    p_sigma,
    q,
    s_est,
    mode="u_calibrated_logsum",
    use_sibling=True,
    kappa=1.05,
    outer_iters=8,
    inner_iters=45,
    tol=1e-6,
    use_ols=True,
):
    t0 = time.perf_counter()
    N = A.shape[1]
    w_inv_half = 1.0 / np.sqrt(p_sigma)
    u = np.zeros(N, dtype=complex)
    support = np.array([], dtype=int)
    omega = 0.45 if use_sibling else 0.0
    noise_est = 0.0

    for k in range(outer_iters):
        res = y_tilde - (A[:, support] @ u[support] if len(support) > 0 else 0)
        if np.linalg.norm(res) <= tol:
            return w_inv_half * u, support.copy(), time.perf_counter() - t0
        corr = np.abs(A.conj().T @ res)
        noise_est = np.median(corr) / 0.83255
        lam_k = max(2.15 * noise_est, 1e-4)

        cand_supp = sibling_group_select(corr, q, budget=max(s_est // 2, 4), omega=omega)
        active_u = (
            support[np.abs(u[support]) > 1.8 * noise_est]
            if len(support) > 0
            else np.array([], dtype=int)
        )
        new_supp = np.unique(np.concatenate([active_u, cand_supp]))
        if len(new_supp) > int(1.35 * s_est):
            keep_score = np.abs(u[new_supp]) + corr[new_supp]
            new_supp = np.sort(new_supp[np.argsort(keep_score)[::-1][: int(1.2 * s_est)]])

        is_stable = np.array_equal(new_supp, support) and k >= 2
        support = new_supp
        S_len = len(support)

        A_S = A[:, support]
        Gram_S = A_S.conj().T @ A_S
        L_f = float(np.linalg.norm(Gram_S, ord=2))
        beta = max(3.0, 2.2 * L_f)

        if mode == "u_calibrated_logsum":
            lam_vec = np.full(S_len, lam_k)
            alpha_vec = (kappa ** 2) * lam_vec / beta
        elif mode == "x_uncalibrated_logsum":
            lam_vec = lam_k / np.sqrt(N * p_sigma[support])
            alpha_vec = (kappa ** 2) * lam_vec / beta
        else:
            lam_vec = np.full(S_len, lam_k)
            alpha_vec = None

        inv_M = np.linalg.inv(Gram_S + beta * np.eye(S_len))
        At_y = A_S.conj().T @ y_tilde

        u_S = u[support].copy()
        z_S = u_S.copy()
        gamma_S = -(Gram_S @ u_S - At_y)

        pri_res = np.inf
        for _ in range(inner_iters * 2 if is_stable else inner_iters):
            z_prev = z_S.copy()
            v_S = u_S + gamma_S / beta
            if mode in ("u_calibrated_logsum", "x_uncalibrated_logsum"):
                z_S = exact_logsum_prox(v_S, lam_vec, beta, alpha_vec)
            else:
                z_S = complex_l1_prox(v_S, lam_vec / beta)
            u_S = inv_M @ (At_y + beta * z_S - gamma_S)
            gamma_S = gamma_S + beta * (u_S - z_S)

            pri_res = np.linalg.norm(u_S - z_S)
            if pri_res < tol and beta * np.linalg.norm(z_S - z_prev) < tol:
                break

        u[:] = 0.0
        u[support] = z_S
        if is_stable and pri_res < tol:
            break

    final_supp = np.where(np.abs(u) > 2.15 * noise_est)[0]
    u_out = np.zeros_like(u)
    if use_ols and len(final_supp) > 0:
        u_out[final_supp], _, _, _ = np.linalg.lstsq(A[:, final_supp], y_tilde, rcond=None)
    else:
        u_out[final_supp] = u[final_supp]

    return w_inv_half * u_out, final_supp, time.perf_counter() - t0


def full_l1_admm(
    A, y_tilde, p_sigma, x_weighted=False, lam=1e-2, beta=1.5, max_iters=400, tol=1e-6
):
    t0 = time.perf_counter()
    m, N = A.shape
    w_inv_half = 1.0 / np.sqrt(p_sigma)
    At_y = A.conj().T @ y_tilde
    woodbury = np.linalg.inv(np.eye(m) + (1.0 / beta) * (A @ A.conj().T))
    u = np.zeros(N, dtype=complex)
    z = np.zeros(N, dtype=complex)
    gamma = np.zeros(N, dtype=complex)
    tau = (lam / beta) * (w_inv_half if x_weighted else np.ones(N))

    for _ in range(max_iters):
        z_prev = z.copy()
        rhs = At_y + beta * z - gamma
        u = (rhs / beta) - (1.0 / (beta ** 2)) * (A.conj().T @ (woodbury @ (A @ rhs)))
        z = complex_l1_prox(u + gamma / beta, tau)
        gamma = gamma + beta * (u - z)
        if np.linalg.norm(u - z) < tol and beta * np.linalg.norm(z - z_prev) < tol:
            break
    return w_inv_half * z, time.perf_counter() - t0


def oracle_tuned_full_l1_admm(A, y_tilde, p_sigma, x_true, x_weighted=False, beta=1.5):
    w_half = np.sqrt(p_sigma)
    At_y = np.abs(A.conj().T @ y_tilde)
    lam_max = float(np.max(w_half * At_y) if x_weighted else np.max(At_y))
    ratios = np.geomspace(2e-4, 0.25, 9)
    best_err = np.inf
    best_lam = ratios[0] * lam_max

    for r in ratios:
        xh, _ = full_l1_admm(
            A, y_tilde, p_sigma, x_weighted=x_weighted, lam=r * lam_max, beta=beta
        )
        err = float(np.linalg.norm(xh - x_true))
        if err < best_err:
            best_err = err
            best_lam = r * lam_max

    xh_opt, dt_single = full_l1_admm(
        A, y_tilde, p_sigma, x_weighted=x_weighted, lam=best_lam, beta=beta
    )
    return xh_opt, dt_single, best_lam


def reweighted_l1_admm(
    A, y_tilde, p_sigma, lam=1e-2, beta=1.5, rw_loops=4, inner_iters=100, eps_rw=0.05, tol=1e-6
):
    t0 = time.perf_counter()
    m, N = A.shape
    w_inv_half = 1.0 / np.sqrt(p_sigma)
    At_y = A.conj().T @ y_tilde
    woodbury = np.linalg.inv(np.eye(m) + (1.0 / beta) * (A @ A.conj().T))
    u = np.zeros(N, dtype=complex)
    z = np.zeros(N, dtype=complex)
    gamma = np.zeros(N, dtype=complex)
    weights = np.ones(N)

    for _ in range(rw_loops):
        tau = (lam / beta) * weights
        for _ in range(inner_iters):
            z_prev = z.copy()
            rhs = At_y + beta * z - gamma
            u = (rhs / beta) - (1.0 / (beta ** 2)) * (A.conj().T @ (woodbury @ (A @ rhs)))
            z = complex_l1_prox(u + gamma / beta, tau)
            gamma = gamma + beta * (u - z)
            if np.linalg.norm(u - z) < tol and beta * np.linalg.norm(z - z_prev) < tol:
                break
        weights = eps_rw / (np.abs(z) + eps_rw)
    return w_inv_half * z, time.perf_counter() - t0


def omp_recovery(A, y_tilde, p_sigma, s_est):
    t0 = time.perf_counter()
    N = A.shape[1]
    Phi = A * np.sqrt(p_sigma)[None, :]
    Phi_norm = Phi / np.linalg.norm(Phi, axis=0)[None, :]
    res = y_tilde.copy()
    support = []
    for _ in range(s_est):
        corr = np.abs(Phi_norm.conj().T @ res)
        corr[support] = -1.0
        support.append(int(np.argmax(corr)))
        x_S, _, _, _ = np.linalg.lstsq(Phi[:, support], y_tilde, rcond=None)
        res = y_tilde - Phi[:, support] @ x_S
    x_rec = np.zeros(N, dtype=complex)
    x_rec[support] = x_S
    return x_rec, time.perf_counter() - t0


def cosamp_recovery(A, y_tilde, p_sigma, s_est, max_iters=25, tol=1e-6):
    t0 = time.perf_counter()
    N = A.shape[1]
    w_inv_half = 1.0 / np.sqrt(p_sigma)
    u = np.zeros(N, dtype=complex)
    supp = np.array([], dtype=int)
    res = y_tilde.copy()

    for _ in range(max_iters):
        supp_prev = supp.copy()
        proxy = np.abs(A.conj().T @ res)
        omega_2s = np.argsort(proxy)[::-1][: min(2 * s_est, N)]
        merged = np.unique(np.concatenate([supp, omega_2s]))
        b_merged, _, _, _ = np.linalg.lstsq(A[:, merged], y_tilde, rcond=None)
        top_local = np.argsort(np.abs(b_merged))[::-1][:s_est]
        supp = np.sort(merged[top_local])
        u[:] = 0.0
        u_supp, _, _, _ = np.linalg.lstsq(A[:, supp], y_tilde, rcond=None)
        u[supp] = u_supp
        res = y_tilde - A[:, supp] @ u_supp
        if np.array_equal(supp, supp_prev) or np.linalg.norm(res) < tol:
            break
    return w_inv_half * u, time.perf_counter() - t0


# =============================================================================
# 3. Complete Benchmark Execution & 300-DPI Figure Generation
# =============================================================================
def run_all_benchmarks():
    _ = np.linalg.inv(np.eye(32))

    np.random.seed(42)
    experiments = [
        {"name": "Exp 1: mu_{1/3,2} (N=512)", "ifs": SelfSimilarIFS(1 / 3, [0, 2], [0.5, 0.5], 9), "m": 110, "g": 10, "s": 20, "snr": 30.0},
        {"name": "Exp 2: mu_{1/6,4} (N=1024)", "ifs": SelfSimilarIFS(1 / 6, [0, 1, 2, 3], [0.25] * 4, 5), "m": 180, "g": 7, "s": 28, "snr": 30.0},
        {"name": "Exp 3: Biased Cantor (N=256)", "ifs": SelfSimilarIFS(1 / 4, [0, 2], [0.3, 0.7], 8), "m": 115, "g": 9, "s": 18, "snr": 30.0},
    ]

    t1_rows = []
    for exp in experiments:
        ifs = exp["ifs"]
        x_tr, _ = ifs.generate_sibling_grouped_signal(exp["g"], exp["s"])
        freqs = ifs.sample_admissible_frequencies(exp["m"])
        A, _, _, _, y_tilde = build_sensing_system(ifs, freqs, x_tr, snr_db=exp["snr"])
        norm_x = np.linalg.norm(x_tr)

        _, _, lam_u_opt = oracle_tuned_full_l1_admm(A, y_tilde, ifs.p_sigma, x_tr, x_weighted=False)
        _, _, lam_x_opt = oracle_tuned_full_l1_admm(A, y_tilde, ifs.p_sigma, x_tr, x_weighted=True)

        t_htg_list, t_u_list, t_x_list, t_omp_list = [], [], [], []
        for _ in range(9):
            x_htg, _, dt_htg = htg_admm_final(A, y_tilde, ifs.p_sigma, ifs.q, exp["s"], use_ols=True)
            x_u, dt_u = full_l1_admm(A, y_tilde, ifs.p_sigma, x_weighted=False, lam=lam_u_opt)
            x_x, dt_x = full_l1_admm(A, y_tilde, ifs.p_sigma, x_weighted=True, lam=lam_x_opt)
            x_omp, dt_omp = omp_recovery(A, y_tilde, ifs.p_sigma, exp["s"])
            t_htg_list.append(dt_htg)
            t_u_list.append(dt_u)
            t_x_list.append(dt_x)
            t_omp_list.append(dt_omp)

        for name, xh, med_dt, l_val in [
            ("Proposed HTG-ADMM (Adaptive)", x_htg, np.median(t_htg_list), None),
            ("u-Space l1 ADMM (Oracle lam*)", x_u, np.median(t_u_list), lam_u_opt),
            ("x-Space l1 ADMM (Oracle lam*)", x_x, np.median(t_x_list), lam_x_opt),
            ("Greedy OMP (Exact s)", x_omp, np.median(t_omp_list), None),
        ]:
            t1_rows.append(
                {
                    "Regime": exp["name"],
                    "Algorithm": name,
                    "Oracle_lam*": "---" if l_val is None else f"{l_val:.5f}",
                    "Rel_L2_Error": round(float(np.linalg.norm(xh - x_tr) / norm_x), 5),
                    "Median_Time_s": round(float(med_dt), 4),
                }
            )

    df_t1 = pd.DataFrame(t1_rows)
    print("\n=== TABLE 1: Adaptive HTG-ADMM vs. Oracle-Tuned l1 Baselines ===")
    print(df_t1.to_string(index=False))

    exp3_df = df_t1[df_t1["Regime"] == experiments[2]["name"]].reset_index(drop=True)
    short_labels_1 = ["Proposed\nHTG-ADMM", "$u$-Space $\\ell_1$\n(Oracle $\\lambda^*$)", "$x$-Space $\\ell_1$\n(Oracle $\\lambda^*$)", "Greedy OMP\n(Exact $s$)"]
    fig1, ax1 = plt.subplots(1, 2, figsize=(11.5, 4.3))
    colors1 = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
    bars_e = ax1[0].bar(short_labels_1, exp3_df["Rel_L2_Error"], color=colors1, width=0.58)
    ax1[0].set_title("Relative $L^2(\\mu)$ Error (Biased Cantor $p=[0.3, 0.7]$)")
    ax1[0].set_ylim(0, max(exp3_df["Rel_L2_Error"]) * 1.18)
    ax1[0].grid(axis="y", linestyle="--", alpha=0.5)
    for b in bars_e:
        ax1[0].text(b.get_x() + b.get_width() / 2, b.get_height() + max(exp3_df["Rel_L2_Error"]) * 0.025, f"{b.get_height():.4f}", ha="center", fontsize=8.5)

    bars_t = ax1[1].bar(short_labels_1, exp3_df["Median_Time_s"], color=colors1, width=0.58)
    ax1[1].set_title("Median CPU Time over 9 Runs (Seconds)")
    ax1[1].set_ylim(0, max(exp3_df["Median_Time_s"]) * 1.18)
    ax1[1].grid(axis="y", linestyle="--", alpha=0.5)
    for b in bars_t:
        ax1[1].text(b.get_x() + b.get_width() / 2, b.get_height() + max(exp3_df["Median_Time_s"]) * 0.025, f"{b.get_height():.4f}s", ha="center", fontsize=8.5)

    fig1.tight_layout()
    fig1.savefig("fractal_signal_recovery_upgraded.png", dpi=300)
    plt.close(fig1)

    np.random.seed(123)
    ifs_lg = SelfSimilarIFS(1 / 3, [0, 2], [0.5, 0.5], 12)
    m_lg, g_lg, s_lg = 420, 43, 85
    x_lg, _ = ifs_lg.generate_sibling_grouped_signal(g_lg, s_lg)
    freqs_lg = ifs_lg.sample_admissible_frequencies(m_lg, delta=0.15, B0=0.85)
    A_lg, _, _, _, y_tilde_lg = build_sensing_system(ifs_lg, freqs_lg, x_lg, snr_db=22.0)
    norm_lg = np.linalg.norm(x_lg)

    _, _, lam_lg_opt = oracle_tuned_full_l1_admm(A_lg, y_tilde_lg, ifs_lg.p_sigma, x_lg, x_weighted=False)
    irl_best_err, lam_irl_opt = np.inf, lam_lg_opt
    lam_max_lg = float(np.max(np.abs(A_lg.conj().T @ y_tilde_lg)))
    for r in [0.005, 0.015, 0.04, 0.08, 0.15]:
        xh_try, _ = reweighted_l1_admm(A_lg, y_tilde_lg, ifs_lg.p_sigma, lam=r * lam_max_lg)
        if np.linalg.norm(xh_try - x_lg) < irl_best_err:
            irl_best_err = np.linalg.norm(xh_try - x_lg)
            lam_irl_opt = r * lam_max_lg

    times_lg = {k: [] for k in ["HTG", "HTG_no_sib", "OMP", "CoSaMP", "IRL1", "Full_l1"]}
    for _ in range(15):
        x_h_lg, _, dt = htg_admm_final(A_lg, y_tilde_lg, ifs_lg.p_sigma, ifs_lg.q, s_lg, use_sibling=True, use_ols=True)
        times_lg["HTG"].append(dt)
        x_h_nosib, _, dt = htg_admm_final(A_lg, y_tilde_lg, ifs_lg.p_sigma, ifs_lg.q, s_lg, use_sibling=False, use_ols=True)
        times_lg["HTG_no_sib"].append(dt)
        x_omp_lg, dt = omp_recovery(A_lg, y_tilde_lg, ifs_lg.p_sigma, s_lg)
        times_lg["OMP"].append(dt)
        x_cos_lg, dt = cosamp_recovery(A_lg, y_tilde_lg, ifs_lg.p_sigma, s_lg)
        times_lg["CoSaMP"].append(dt)
        x_irl_lg, dt = reweighted_l1_admm(A_lg, y_tilde_lg, ifs_lg.p_sigma, lam=lam_irl_opt)
        times_lg["IRL1"].append(dt)
        x_fad_lg, dt = full_l1_admm(A_lg, y_tilde_lg, ifs_lg.p_sigma, x_weighted=False, lam=lam_lg_opt)
        times_lg["Full_l1"].append(dt)

    df_t2 = pd.DataFrame(
        [
            {"Algorithm": "Proposed HTG-ADMM (Adaptive)", "N": 4096, "m": 420, "Rel_L2_Error": round(float(np.linalg.norm(x_h_lg - x_lg) / norm_lg), 5), "Median_Time_s": round(float(np.median(times_lg["HTG"])), 4), "IQR_Time_s": round(float(np.percentile(times_lg["HTG"], 75) - np.percentile(times_lg["HTG"], 25)), 4)},
            {"Algorithm": "HTG-ADMM (omega=0, no sibling)", "N": 4096, "m": 420, "Rel_L2_Error": round(float(np.linalg.norm(x_h_nosib - x_lg) / norm_lg), 5), "Median_Time_s": round(float(np.median(times_lg["HTG_no_sib"])), 4), "IQR_Time_s": round(float(np.percentile(times_lg["HTG_no_sib"], 75) - np.percentile(times_lg["HTG_no_sib"], 25)), 4)},
            {"Algorithm": "Greedy OMP (Exact s)", "N": 4096, "m": 420, "Rel_L2_Error": round(float(np.linalg.norm(x_omp_lg - x_lg) / norm_lg), 5), "Median_Time_s": round(float(np.median(times_lg["OMP"])), 4), "IQR_Time_s": round(float(np.percentile(times_lg["OMP"], 75) - np.percentile(times_lg["OMP"], 25)), 4)},
            {"Algorithm": "CoSaMP (u-space, Exact s)", "N": 4096, "m": 420, "Rel_L2_Error": round(float(np.linalg.norm(x_cos_lg - x_lg) / norm_lg), 5), "Median_Time_s": round(float(np.median(times_lg["CoSaMP"])), 4), "IQR_Time_s": round(float(np.percentile(times_lg["CoSaMP"], 75) - np.percentile(times_lg["CoSaMP"], 25)), 4)},
            {"Algorithm": "Reweighted l1 (IRL1, Oracle lam*)", "N": 4096, "m": 420, "Rel_L2_Error": round(float(np.linalg.norm(x_irl_lg - x_lg) / norm_lg), 5), "Median_Time_s": round(float(np.median(times_lg["IRL1"])), 4), "IQR_Time_s": round(float(np.percentile(times_lg["IRL1"], 75) - np.percentile(times_lg["IRL1"], 25)), 4)},
            {"Algorithm": "Full l1 ADMM (Oracle lam*)", "N": 4096, "m": 420, "Rel_L2_Error": round(float(np.linalg.norm(x_fad_lg - x_lg) / norm_lg), 5), "Median_Time_s": round(float(np.median(times_lg["Full_l1"])), 4), "IQR_Time_s": round(float(np.percentile(times_lg["Full_l1"], 75) - np.percentile(times_lg["Full_l1"], 25)), 4)},
        ]
    )
    print("\n=== TABLE 2: Large-Scale N=4096 Benchmark (15-Run Median Runtime) ===")
    print(df_t2.to_string(index=False))

    np.random.seed(777)
    ifs_snr = SelfSimilarIFS(1 / 4, [0, 2], [0.3, 0.7], 9)
    snr_levels = [10, 15, 20, 25, 30, 35]
    snr_curves = {k: [] for k in ["Proposed HTG-ADMM", "Greedy OMP", "u-Space l1 (Oracle)", "x-Space l1 (Oracle)"]}
    for snr in snr_levels:
        e_dict = {k: [] for k in snr_curves}
        for _ in range(8):
            xt, _ = ifs_snr.generate_sibling_grouped_signal(11, 22)
            fr = ifs_snr.sample_admissible_frequencies(95, delta=0.12, B0=0.95)
            As, _, _, _, yt = build_sensing_system(ifs_snr, fr, xt, snr_db=snr)
            nx = np.linalg.norm(xt)
            xu_opt, _, _ = oracle_tuned_full_l1_admm(As, yt, ifs_snr.p_sigma, xt, x_weighted=False)
            xx_opt, _, _ = oracle_tuned_full_l1_admm(As, yt, ifs_snr.p_sigma, xt, x_weighted=True)
            e_dict["Proposed HTG-ADMM"].append(np.linalg.norm(htg_admm_final(As, yt, ifs_snr.p_sigma, 2, 22)[0] - xt) / nx)
            e_dict["Greedy OMP"].append(np.linalg.norm(omp_recovery(As, yt, ifs_snr.p_sigma, 22)[0] - xt) / nx)
            e_dict["u-Space l1 (Oracle)"].append(np.linalg.norm(xu_opt - xt) / nx)
            e_dict["x-Space l1 (Oracle)"].append(np.linalg.norm(xx_opt - xt) / nx)
        for k in snr_curves:
            snr_curves[k].append(np.mean(e_dict[k]))

    plot_t2 = df_t2[df_t2["Algorithm"] != "HTG-ADMM (omega=0, no sibling)"].reset_index(drop=True)
    short_labels_2 = ["Proposed\nHTG-ADMM", "Greedy\nOMP", "CoSaMP\n($u$-space)", "IRL1\n(Oracle)", "Full $\\ell_1$\n(Oracle)"]
    fig2, ax2 = plt.subplots(1, 2, figsize=(12.6, 4.6))
    styles = {"Proposed HTG-ADMM": ("o-", "#1b9e77"), "Greedy OMP": ("s--", "#e7298a"), "u-Space l1 (Oracle)": ("^-.", "#d95f02"), "x-Space l1 (Oracle)": ("x:", "#7570b3")}
    for alg, (st, col) in styles.items():
        ax2[0].plot(snr_levels, snr_curves[alg], st, color=col, linewidth=2, label=alg)
    ax2[0].set_title("SNR Sweep ($10$--$35\\,\\mathrm{dB}$, Biased Cantor $N=512$)")
    ax2[0].set_xlabel("SNR (dB)")
    ax2[0].set_ylabel("Mean Relative $L^2(\\mu)$ Error")
    ax2[0].set_yscale("log")
    ax2[0].grid(True, which="both", linestyle="--", alpha=0.5)
    ax2[0].legend(fontsize=8.5)

    colors2 = ["#1b9e77", "#e7298a", "#66a61e", "#e6ab02", "#7570b3"]
    bars2 = ax2[1].bar(short_labels_2, plot_t2["Median_Time_s"], color=colors2, width=0.58)
    ax2[1].set_title("15-Run Median CPU Time ($N=4096, m=420, s=85$)")
    ax2[1].set_ylabel("Median Execution Time (Seconds)")
    ax2[1].set_ylim(0, max(plot_t2["Median_Time_s"]) * 1.18)
    ax2[1].grid(axis="y", linestyle="--", alpha=0.5)
    for b in bars2:
        ax2[1].text(b.get_x() + b.get_width() / 2, b.get_height() + max(plot_t2["Median_Time_s"]) * 0.025, f"{b.get_height():.4f}s", ha="center", fontsize=8.5)

    fig2.tight_layout()
    fig2.savefig("snr_and_largescale_benchmark.png", dpi=300)
    plt.close(fig2)

    ifs_abl = SelfSimilarIFS(1 / 4, [0, 2], [0.3, 0.7], 8)
    m_abl, g_abl, s_abl, snr_abl = 66, 8, 16, 26.0
    abl_variants = [
        ("Full HTG-ADMM (u-Calib. Log-Sum + Sibling + OLS)", "u_calibrated_logsum", True, True),
        ("HTG-ADMM Raw (u-Calib. Log-Sum + Sibling, No OLS)", "u_calibrated_logsum", True, False),
        ("w/o Sibling Boost (u-Calib. Log-Sum + omega=0 + OLS)", "u_calibrated_logsum", False, True),
        ("w/o Measure Calib. (x-Domain Log-Sum + Sibling + OLS)", "x_uncalibrated_logsum", True, True),
        ("w/o Log-Sum (u-Calib. l1 + Sibling + OLS)", "u_l1", True, True),
    ]
    stats = {v[0]: {"err": [], "f1": [], "time": []} for v in abl_variants}

    for seed in range(300, 330):
        np.random.seed(seed)
        x_tr, supp_tr = ifs_abl.generate_sibling_grouped_signal(g_abl, s_abl)
        freqs = ifs_abl.sample_admissible_frequencies(m_abl, delta=0.15, B0=0.9)
        A, _, _, _, y_tilde = build_sensing_system(ifs_abl, freqs, x_tr, snr_db=snr_abl)
        true_set = set(supp_tr.tolist())
        norm_x = np.linalg.norm(x_tr)

        for vname, mode, sib, ols in abl_variants:
            xh, sh, dt = htg_admm_final(
                A, y_tilde, ifs_abl.p_sigma, ifs_abl.q, s_abl, mode=mode, use_sibling=sib, use_ols=ols
            )
            rec_set = set(sh.tolist())
            tp = len(true_set & rec_set)
            f1 = (2 * tp / (len(true_set) + len(rec_set))) if (len(true_set) + len(rec_set)) > 0 else 0.0
            stats[vname]["err"].append(np.linalg.norm(xh - x_tr) / norm_x)
            stats[vname]["f1"].append(f1)
            stats[vname]["time"].append(dt)

    base_err = np.array(stats[abl_variants[0][0]]["err"])
    t_crit = sp_stats.t.ppf(0.975, df=29)
    t3_rows = []
    for idx, (vname, _, _, _) in enumerate(abl_variants):
        arr = np.array(stats[vname]["err"])
        diff = arr - base_err
        md = float(np.mean(diff))
        ci = float(t_crit * np.std(diff, ddof=1) / np.sqrt(len(diff)))
        ci_str = "---" if idx == 0 else f"[{md - ci:+.5f}, {md + ci:+.5f}]"
        t3_rows.append(
            {
                "Variant": vname,
                "Mean_Rel_Error": round(float(np.mean(arr)), 5),
                "Paired_95_CI": ci_str,
                "Support_F1": round(float(np.mean(stats[vname]["f1"])), 4),
                "Median_Time_s": round(float(np.median(stats[vname]["time"])), 4),
            }
        )

    print("\n=== TABLE 3: Paired 30-Trial Ablation Study ===")
    print(pd.DataFrame(t3_rows).to_string(index=False))
    print("\nSaved 300-DPI figures: fractal_signal_recovery_upgraded.png, snr_and_largescale_benchmark.png")


if __name__ == "__main__":
    run_all_benchmarks()
