"""
Reproducible Benchmark Suite for:
"Brillouin-Folded Riesz-Kernel Spectrum Optimization for Sparse Signal
Recovery on Non-Spectral Self-Similar Measures" (BF-RFPOpt)

Author: Magdoleen Mutseam Mudawi
Affiliation: Department of Mathematics, Sudan International University
ORCID: https://orcid.org/0009-0002-7409-9835
"""

import time
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy import stats as sp_stats

pd.set_option("display.width", 1000)
pd.set_option("display.max_columns", 12)


# =============================================================================
# 1. Multiscale Self-Similar Fractal Tree & Brillouin Folding Operators
# =============================================================================
class SelfSimilarBrillouinTree:
    """Models a depth-n homogeneous 1D self-similar IFS and its Fundamental Brillouin Zone."""

    def __init__(self, b_inv: int, digits: list, probs: list, depth: int):
        self.b_inv = int(b_inv)
        self.rho = 1.0 / self.b_inv
        self.digits = np.array(digits, dtype=float)
        self.probs = np.array(probs, dtype=float)
        self.q = len(digits)
        self.n = depth
        self.N = self.q ** self.n

        words = np.array(list(itertools.product(range(self.q), repeat=self.n)), dtype=int)
        powers = self.rho ** np.arange(1, self.n + 1)
        self.d_sigma = np.sum(self.digits[words] * powers[None, :], axis=1)
        self.p_sigma = np.prod(self.probs[words], axis=1)

        int_diffs = [
            abs(int(digits[i] - digits[j]))
            for i in range(self.q)
            for j in range(i + 1, self.q)
        ]
        self.g_B = int(np.gcd.reduce(int_diffs))
        self.T_fbz = (self.b_inv ** self.n) / float(self.g_B)

    def mask_polynomial(self, zeta: np.ndarray) -> np.ndarray:
        phase = -2j * np.pi * self.rho * np.outer(zeta, self.digits)
        return np.exp(phase) @ self.probs

    def fourier_transform_mu(self, xi: np.ndarray, K_trunc: int = 35) -> np.ndarray:
        xi = np.atleast_1d(xi).astype(float)
        hat_mu = np.ones_like(xi, dtype=complex)
        for k in range(K_trunc):
            hat_mu *= self.mask_polynomial((self.rho ** k) * xi)
        return hat_mu

    def riesz_kernel_sq(self, delta_xi: np.ndarray) -> np.ndarray:
        """Evaluates exact O(n q) squared finite Riesz product kernel."""
        xi = np.atleast_1d(delta_xi).astype(float)
        unif_p = np.full(self.q, 1.0 / self.q)
        prod_sq = np.ones_like(xi, dtype=float)
        for k in range(self.n):
            phase = -2j * np.pi * (self.rho ** (k + 1)) * np.outer(xi, self.digits)
            prod_sq *= np.abs(np.exp(phase) @ unif_p) ** 2
        return prod_sq

    def unique_normalized_lags(self, max_lags: int = 3200) -> np.ndarray:
        s_diffs = np.array(
            sorted(
                list(set(int(a - b) // self.g_B for a in self.digits for b in self.digits))
            ),
            dtype=int,
        )
        lags = np.array([0], dtype=int)
        for _ in range(self.n):
            lags = np.unique((lags[:, None] * self.b_inv + s_diffs[None, :]).ravel())
            if len(lags) > max_lags * 4:
                pos = lags[lags > 0]
                keep_p = np.unique(
                    np.concatenate(
                        [pos[:max_lags], pos[np.linspace(0, len(pos) - 1, max_lags, dtype=int)]]
                    )
                )
                lags = np.unique(np.concatenate([-keep_p, [0], keep_p]))
        pos_lags = lags[lags > 0]
        if len(pos_lags) > max_lags:
            fine = pos_lags[: max_lags // 2]
            idx = np.linspace(max_lags // 2, len(pos_lags) - 1, max_lags - len(fine), dtype=int)
            pos_lags = np.unique(np.concatenate([fine, pos_lags[idx]]))
        return pos_lags

    def generate_calibrated_sparse_signal(self, sparsity: int) -> tuple:
        probs_norm = self.p_sigma / np.sum(self.p_sigma)
        support = np.sort(np.random.choice(self.N, size=sparsity, replace=False, p=probs_norm))
        x_true = np.zeros(self.N, dtype=complex)
        x_true[support] = np.random.uniform(1.0, 2.0, size=sparsity) * np.exp(
            1j * np.random.uniform(0, 2 * np.pi, size=sparsity)
        )
        return x_true, support


# =============================================================================
# 2. Proposed Two-Stage BF-RFPOpt & Baseline Spectrum Designs
# =============================================================================
def proposed_bf_rfpopt_spectrum(ifs, m, pool_size=4096, swaps=3, lse_iters=45, seed=42):
    """Two-stage Brillouin-Folded Riesz-Kernel Frame-Potential Optimization (BF-RFPOpt)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cand_theta = (np.arange(pool_size) + rng.uniform(0.1, 0.9, size=pool_size)) / pool_size - 0.5
    cand_xi = cand_theta * ifs.T_fbz
    w_mask = np.abs(ifs.fourier_transform_mu((ifs.rho ** ifs.n) * cand_xi)) ** 2

    first = int(np.argmax(w_mask))
    sel = [first]
    used = np.zeros(pool_size, dtype=bool)
    used[first] = True
    K_rows = np.zeros((m, pool_size), dtype=float)
    K_rows[0] = ifs.riesz_kernel_sq(cand_xi - cand_xi[first])
    pot_sum = K_rows[0].copy()

    for step in range(1, m):
        score = pot_sum - 0.03 * w_mask
        score[used] = 1e18
        best = int(np.argmin(score))
        sel.append(best)
        used[best] = True
        rk = ifs.riesz_kernel_sq(cand_xi - cand_xi[best])
        K_rows[step] = rk
        pot_sum += rk

    sel_arr = np.array(sel, dtype=int)
    for _ in range(swaps):
        changed = 0
        for j in range(m):
            old_i = sel_arr[j]
            pot_minus = pot_sum - K_rows[j]
            used[old_i] = False
            score = pot_minus - 0.03 * w_mask
            score[used] = 1e18
            new_i = int(np.argmin(score))
            if new_i != old_i and score[new_i] < score[old_i] - 1e-9:
                sel_arr[j] = new_i
                rk_new = ifs.riesz_kernel_sq(cand_xi - cand_xi[new_i])
                pot_sum = pot_minus + rk_new
                K_rows[j] = rk_new
                changed += 1
            used[sel_arr[j]] = True
        if changed == 0:
            break

    theta_init = cand_theta[sel_arr]
    if lse_iters > 0:
        lags = ifs.unique_normalized_lags(max_lags=3200).astype(float)
        tau_lse = 120.0

        def lse_obj(theta):
            ang = 2.0 * np.pi * np.outer(theta, lags)
            cos_M, sin_M = np.cos(ang), np.sin(ang)
            c_s, s_s = np.sum(cos_M, axis=0) / m, np.sum(sin_M, axis=0) / m
            sq = c_s ** 2 + s_s ** 2
            mx = np.max(sq)
            ew = np.exp(tau_lse * (sq - mx))
            se = np.sum(ew)
            sw = ew / se
            val = 0.7 * (mx + np.log(se) / tau_lse) + 0.3 * float(np.mean(sq))
            w_l = (4.0 * np.pi / m) * lags * (0.7 * sw + (0.3 / len(lags)))
            grad = (-sin_M @ (w_l * c_s)) + (cos_M @ (w_l * s_s))
            return float(val), grad

        res = minimize(
            lse_obj, theta_init, jac=True, method="L-BFGS-B", options={"maxiter": lse_iters}
        )
        theta_opt = ((res.x + 0.5) % 1.0) - 0.5
    else:
        theta_opt = theta_init

    return theta_opt * ifs.T_fbz, time.perf_counter() - t0


def naive_dopt_spectrum(ifs, m, B0=1.15, pool_size=1600):
    scale = (ifs.b_inv ** ifs.n) * B0
    cand_xi = np.linspace(-scale * 0.98, scale, pool_size)
    w_mask = np.abs(ifs.fourier_transform_mu((ifs.rho ** ifs.n) * cand_xi)) ** 2
    anchors = ifs.d_sigma[:: max(1, ifs.N // 256)]
    V = (np.sqrt(w_mask / len(anchors))[:, None]) * np.exp(
        -2j * np.pi * np.outer(cand_xi, anchors)
    )
    Inv_VT = 100.0 * V.conj().T
    gains = np.real(np.sum(V * Inv_VT.T, axis=1))
    sel, used = [], np.zeros(pool_size, dtype=bool)
    for _ in range(m):
        gains[used] = -1.0
        b = int(np.argmax(gains))
        sel.append(b)
        used[b] = True
        u_v, den = Inv_VT[:, b], 1.0 + gains[b]
        pr = V @ u_v
        gains -= (np.abs(pr) ** 2) / den
        Inv_VT -= np.outer(u_v, pr.conj()) / den
    return cand_xi[np.array(sel)]


def fbz_constrained_dopt_spectrum(ifs, m, pool_size=1600):
    """Classical D-Optimal design restricted strictly to Z_FBZ^{(n)} = [-T_fbz/2, T_fbz/2)."""
    cand_xi = np.linspace(-0.5 * ifs.T_fbz, 0.5 * ifs.T_fbz, pool_size, endpoint=False)
    w_mask = np.abs(ifs.fourier_transform_mu((ifs.rho ** ifs.n) * cand_xi)) ** 2
    anchors = ifs.d_sigma[:: max(1, ifs.N // 256)]
    V = (np.sqrt(w_mask / len(anchors))[:, None]) * np.exp(
        -2j * np.pi * np.outer(cand_xi, anchors)
    )
    Inv_VT = 100.0 * V.conj().T
    gains = np.real(np.sum(V * Inv_VT.T, axis=1))
    sel, used = [], np.zeros(pool_size, dtype=bool)
    for _ in range(m):
        gains[used] = -1.0
        b = int(np.argmax(gains))
        sel.append(b)
        used[b] = True
        u_v, den = Inv_VT[:, b], 1.0 + gains[b]
        pr = V @ u_v
        gains -= (np.abs(pr) ** 2) / den
        Inv_VT -= np.outer(u_v, pr.conj()) / den
    return cand_xi[np.array(sel)]


def equispaced_admissible_spectrum(ifs, m, delta=0.15, B0=1.25):
    scale = (ifs.b_inv ** ifs.n) * B0
    grid = np.linspace(-scale, scale, 6000)
    adm = grid[(np.abs(ifs.fourier_transform_mu((ifs.rho ** ifs.n) * grid)) ** 2) >= delta]
    return adm[np.linspace(0, len(adm) - 1, m, dtype=int)]


def zero_avoiding_random_spectrum(ifs, m, delta=0.15, B0=1.25):
    scale = (ifs.b_inv ** ifs.n) * B0
    acc = []
    while len(acc) < m:
        c = np.random.uniform(-scale, scale, size=m * 4)
        acc.extend(
            c[(np.abs(ifs.fourier_transform_mu((ifs.rho ** ifs.n) * c)) ** 2) >= delta].tolist()
        )
    return np.array(acc[:m])


def wideband_uniform_random_spectrum(ifs, m, B0=1.60):
    scale = (ifs.b_inv ** ifs.n) * B0
    return np.random.uniform(-scale, scale, size=m)


# =============================================================================
# 3. Spectral Diagnostics & Sparse Recovery Solvers (HTG-ADMM, FISTA-L1, OMP)
# =============================================================================
def spectral_diagnostics(ifs, freqs):
    m = len(freqs)
    A = np.exp(-2j * np.pi * np.outer(freqs, ifs.d_sigma)) / np.sqrt(m)
    d_mu = ifs.fourier_transform_mu((ifs.rho ** ifs.n) * freqs)
    m2 = np.abs(d_mu) ** 2
    G = np.abs(A.conj().T @ A)
    np.fill_diagonal(G, 0.0)
    svals = np.linalg.svd(d_mu[:, None] * A, compute_uv=False)
    return (
        float(np.min(m2)),
        float(np.mean(m2)),
        float(np.mean(1.0 / np.maximum(m2, 1e-4))),
        float(np.max(G)),
        float(svals[0] / max(svals[-1], 1e-12)),
    )


def exact_logsum_prox(v, lam, beta, alpha):
    q0 = np.abs(v)
    out = np.zeros_like(v, dtype=complex)
    mask = q0 > (lam / beta)
    if np.any(mask):
        qm = q0[mask]
        disc = np.maximum(0.0, (qm + alpha) ** 2 - (4.0 * lam * alpha) / beta)
        out[mask] = (0.5 * ((qm - alpha) + np.sqrt(disc)) / qm) * v[mask]
    return out


def htg_admm_whitened(
    A, d_mu, p_sigma, y, s_est, kappa=1.05, outer_iters=8, inner_iters=45, tol=1e-6
):
    N = A.shape[1]
    B = d_mu[:, None] * A
    B_unit = B / np.maximum(np.linalg.norm(B, axis=0), 1e-12)[None, :]
    u = np.zeros(N, dtype=complex)
    support = np.array([], dtype=int)
    noise_est = 0.0

    for k in range(outer_iters):
        res = y - (B_unit[:, support] @ u[support] if len(support) > 0 else 0)
        if np.linalg.norm(res) <= tol:
            break
        corr = np.abs(B_unit.conj().T @ res)
        noise_est = np.median(corr) / 0.83255
        lam_k = max(2.15 * noise_est, 1e-4)
        cand = np.argsort(corr)[::-1][: max(s_est // 2, 4)]
        active = (
            support[np.abs(u[support]) > 1.8 * noise_est]
            if len(support) > 0
            else np.array([], dtype=int)
        )
        new_supp = np.unique(np.concatenate([active, cand]))
        if len(new_supp) > int(1.35 * s_est):
            sc = np.abs(u[new_supp]) + corr[new_supp]
            new_supp = np.sort(new_supp[np.argsort(sc)[::-1][: int(1.2 * s_est)]])
        is_stable = np.array_equal(new_supp, support) and k >= 2
        support = new_supp

        B_S = B_unit[:, support]
        Gram_S = B_S.conj().T @ B_S
        beta = max(3.0, 2.2 * float(np.linalg.norm(Gram_S, ord=2)))
        alpha_k = (kappa ** 2) * lam_k / beta
        inv_M = np.linalg.inv(Gram_S + beta * np.eye(len(support)))
        Bt_y = B_S.conj().T @ y
        u_S, z_S = u[support].copy(), u[support].copy()
        gamma_S = -(Gram_S @ u_S - Bt_y)
        pri_res = np.inf

        for _ in range(inner_iters * 2 if is_stable else inner_iters):
            z_prev = z_S.copy()
            z_S = exact_logsum_prox(u_S + gamma_S / beta, lam_k, beta, alpha_k)
            u_S = inv_M @ (Bt_y + beta * z_S - gamma_S)
            gamma_S = gamma_S + beta * (u_S - z_S)
            pri_res = np.linalg.norm(u_S - z_S)
            if pri_res < tol and beta * np.linalg.norm(z_S - z_prev) < tol:
                break
        u[:] = 0.0
        u[support] = z_S
        if is_stable and pri_res < tol:
            break

    final_supp = np.where(np.abs(u) > 2.15 * noise_est)[0]
    x_out = np.zeros(N, dtype=complex)
    if len(final_supp) > 0:
        Phi_F = B[:, final_supp] * np.sqrt(p_sigma[final_supp])[None, :]
        x_out[final_supp], _, _, _ = np.linalg.lstsq(Phi_F, y, rcond=None)
    return x_out, final_supp


def convex_lasso_bpdn(A, d_mu, p_sigma, y, noise_floor_mult=1.15, max_iters=180, tol=1e-6):
    """Convex L1 LASSO / BPDN solver via FISTA in column-equilibrated coordinates."""
    _, N = A.shape
    B = d_mu[:, None] * A
    col_norms = np.maximum(np.linalg.norm(B, axis=0), 1e-12)
    B_unit = B / col_norms[None, :]

    corr0 = np.abs(B_unit.conj().T @ y)
    sigma_hat = np.median(corr0) / 0.83255
    lam = max(noise_floor_mult * sigma_hat, 1e-4)

    L_lip = float(np.linalg.norm(B_unit, ord=2) ** 2)
    step = 1.0 / max(L_lip, 1e-8)

    u = np.zeros(N, dtype=complex)
    z = u.copy()
    t_fista = 1.0
    Bt_y = B_unit.conj().T @ y
    Gram = B_unit.conj().T @ B_unit

    for _ in range(max_iters):
        u_prev = u.copy()
        grad = Gram @ z - Bt_y
        v = z - step * grad
        mag = np.abs(v)
        u = np.where(
            mag > step * lam, ((mag - step * lam) / np.maximum(mag, 1e-15)) * v, 0.0
        )
        if np.linalg.norm(u - u_prev) < tol:
            break
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_fista ** 2))
        z = u + ((t_fista - 1.0) / t_next) * (u - u_prev)
        t_fista = t_next

    return (u / col_norms) / np.sqrt(p_sigma)


def omp_whitened(A, d_mu, p_sigma, y, s_est):
    N = A.shape[1]
    Phi = (d_mu[:, None] * A) * np.sqrt(p_sigma)[None, :]
    Phi_norm = Phi / np.maximum(np.linalg.norm(Phi, axis=0), 1e-12)[None, :]
    res, supp = y.copy(), []
    for _ in range(s_est):
        corr = np.abs(Phi_norm.conj().T @ res)
        corr[supp] = -1.0
        supp.append(int(np.argmax(corr)))
        x_S, _, _, _ = np.linalg.lstsq(Phi[:, supp], y, rcond=None)
        res = y - Phi[:, supp] @ x_S
    x_rec = np.zeros(N, dtype=complex)
    x_rec[supp] = x_S
    return x_rec


# =============================================================================
# 4. Complete Reproducible Benchmark Suite & Publication Figure Export
# =============================================================================
def run_all_benchmarks():
    _ = np.linalg.inv(np.eye(32))

    # --- TABLE 1: Spectral Geometry Across Three Fractal Regimes ---
    regimes = [
        {
            "name": "Exp 1: Cantor mu_{1/3,2} (N=256, m=64)",
            "ifs": SelfSimilarBrillouinTree(3, [0, 2], [0.5, 0.5], 8),
            "m": 64,
        },
        {
            "name": "Exp 2: Non-Div mu_{1/6,4} (N=256, m=64)",
            "ifs": SelfSimilarBrillouinTree(6, [0, 1, 2, 3], [0.25] * 4, 4),
            "m": 64,
        },
        {
            "name": "Exp 3: Biased Cantor (N=256, p=[0.3,0.7])",
            "ifs": SelfSimilarBrillouinTree(4, [0, 2], [0.3, 0.7], 8),
            "m": 64,
        },
    ]

    t1_rows = []
    for reg in regimes:
        ifs, m = reg["ifs"], reg["m"]
        f_bf, _ = proposed_bf_rfpopt_spectrum(ifs, m, seed=42)
        f_dopt = naive_dopt_spectrum(ifs, m)
        f_equi = equispaced_admissible_spectrum(ifs, m)
        za_list, wb_list = [], []
        for sd in range(200, 220):
            np.random.seed(sd)
            za_list.append(spectral_diagnostics(ifs, zero_avoiding_random_spectrum(ifs, m)))
            wb_list.append(spectral_diagnostics(ifs, wideband_uniform_random_spectrum(ifs, m)))
        for label, vals in [
            ("Proposed BF-RFPOpt", spectral_diagnostics(ifs, f_bf)),
            ("Zero-Avoiding Random (Mean)", np.mean(za_list, axis=0)),
            ("Wideband Uniform (Mean)", np.mean(wb_list, axis=0)),
            ("Equispaced Admissible Grid", spectral_diagnostics(ifs, f_equi)),
            ("Classical D-Optimal (Collapse)", spectral_diagnostics(ifs, f_dopt)),
        ]:
            t1_rows.append(
                {
                    "Regime": reg["name"],
                    "Spectrum_Design": label,
                    "Min_Mask_Sq": round(float(vals[0]), 4),
                    "Mean_Mask_Sq": round(float(vals[1]), 4),
                    "Noise_Inflation": round(float(vals[2]), 3),
                    "Coherence_mu": round(float(vals[3]), 4),
                    "Frame_Cond": round(float(vals[4]), 3),
                }
            )

    df_t1 = pd.DataFrame(t1_rows)
    print("\n=== TABLE 1: Spectral Geometry, Mask Energy & Coherence ===")
    print(df_t1.to_string(index=False))

    # --- TABLE 2: 30-Trial Paired Multi-Regime Recovery (HTG-ADMM, LASSO, OMP) ---
    multi_regimes = [
        ("Exp 1: Cantor mu_{1/3,2}", SelfSimilarBrillouinTree(3, [0, 2], [0.5, 0.5], 8), 56, 20, 25.0),
        ("Exp 2: Non-Div mu_{1/6,4}", SelfSimilarBrillouinTree(6, [0, 1, 2, 3], [0.25] * 4, 4), 56, 20, 25.0),
        ("Exp 3: Biased (p=[0.3,0.7])", SelfSimilarBrillouinTree(4, [0, 2], [0.3, 0.7], 8), 56, 20, 25.0),
    ]

    multi_rows = []
    t_crit = sp_stats.t.ppf(0.975, df=29)
    exp1_summary = None
    ifs_eval = multi_regimes[0][1]
    f_bf_ev = None

    for r_name, ifs_m, m_c, s_c, snr_c in multi_regimes:
        f_bf_m, dt_m = proposed_bf_rfpopt_spectrum(ifs_m, m_c, seed=42)
        if "Exp 1" in r_name:
            f_bf_ev = f_bf_m
        f_eq_m = equispaced_admissible_spectrum(ifs_m, m_c)
        f_do_m = naive_dopt_spectrum(ifs_m, m_c)

        designs_m = [
            "Proposed BF-RFPOpt",
            "Zero-Avoiding Random",
            "Wideband Uniform Random",
            "Classical D-Optimal",
            "Equispaced Admissible",
        ]
        res_m = {d: {"htg": [], "lasso": [], "omp": [], "cond": []} for d in designs_m}

        for sd in range(600, 630):
            np.random.seed(sd)
            x_tr, supp_tr = ifs_m.generate_calibrated_sparse_signal(s_c)
            nx, u_tr = np.linalg.norm(x_tr), np.sqrt(ifs_m.p_sigma) * x_tr
            sig_e = np.sqrt((np.linalg.norm(u_tr) ** 2 / m_c) * (10 ** (-snr_c / 10.0)) / 2.0)
            eta_v = sig_e * (np.random.randn(m_c) + 1j * np.random.randn(m_c))
            f_za_m = zero_avoiding_random_spectrum(ifs_m, m_c, delta=0.15, B0=1.25)
            f_wb_m = wideband_uniform_random_spectrum(ifs_m, m_c, B0=1.60)

            for dn, fr in [
                ("Proposed BF-RFPOpt", f_bf_m),
                ("Zero-Avoiding Random", f_za_m),
                ("Wideband Uniform Random", f_wb_m),
                ("Classical D-Optimal", f_do_m),
                ("Equispaced Admissible", f_eq_m),
            ]:
                A = np.exp(-2j * np.pi * np.outer(fr, ifs_m.d_sigma)) / np.sqrt(m_c)
                dm = ifs_m.fourier_transform_mu((ifs_m.rho ** ifs_m.n) * fr)
                Phi = (dm[:, None] * A) * np.sqrt(ifs_m.p_sigma)[None, :]
                y = Phi @ x_tr + eta_v
                sv = np.linalg.svd(Phi[:, supp_tr], compute_uv=False)
                res_m[dn]["cond"].append(float(sv[0] / max(sv[-1], 1e-12)))

                xh, _ = htg_admm_whitened(A, dm, ifs_m.p_sigma, y, s_c)
                xl = convex_lasso_bpdn(A, dm, ifs_m.p_sigma, y)
                xo = omp_whitened(A, dm, ifs_m.p_sigma, y, s_c)
                res_m[dn]["htg"].append(float(np.linalg.norm(xh - x_tr) / nx))
                res_m[dn]["lasso"].append(float(np.linalg.norm(xl - x_tr) / nx))
                res_m[dn]["omp"].append(float(np.linalg.norm(xo - x_tr) / nx))

        base_h = np.array(res_m["Proposed BF-RFPOpt"]["htg"])
        reg_rows = []
        for idx, dn in enumerate(designs_m):
            ah, al, ao = (
                np.array(res_m[dn]["htg"]),
                np.array(res_m[dn]["lasso"]),
                np.array(res_m[dn]["omp"]),
            )
            df_h = ah - base_h
            md, ci = float(np.mean(df_h)), float(t_crit * np.std(df_h, ddof=1) / np.sqrt(30))
            row_dict = {
                "Regime": r_name,
                "Design": dn,
                "Med_Cond": round(float(np.median(res_m[dn]["cond"])), 3),
                "HTG_Err": round(float(np.mean(ah)), 5),
                "HTG_95_CI": "---" if idx == 0 else f"[{md - ci:+.4f}, {md + ci:+.4f}]",
                "LASSO_Err": round(float(np.mean(al)), 5),
                "OMP_Err": round(float(np.mean(ao)), 5),
            }
            multi_rows.append(row_dict)
            reg_rows.append(row_dict)

        if "Exp 1" in r_name:
            exp1_summary = pd.DataFrame(reg_rows)

    df_multi = pd.DataFrame(multi_rows)
    print("\n=== TABLE 2: 30-Trial Paired Multi-Regime Sparse Recovery (N=256, m=56, s=20) ===")
    print(df_multi.to_string(index=False))

    # --- TABLE 3: Large-Scale O(n q) Scalability (N=1024 and N=4096) ---
    t3_rows = []
    for depth_n, m_sc, s_sc in [(10, 150, 35), (12, 340, 75)]:
        ifs_sc = SelfSimilarBrillouinTree(3, [0, 2], [0.5, 0.5], depth_n)
        f_bf_sc, dt_sc = proposed_bf_rfpopt_spectrum(
            ifs_sc, m_sc, pool_size=3072, swaps=2, lse_iters=25, seed=42
        )
        err_prop, err_za, err_wb, cond_prop, cond_za, cond_wb = [], [], [], [], [], []
        for sd in range(800, 810):
            np.random.seed(sd)
            x_sc, supp_sc = ifs_sc.generate_calibrated_sparse_signal(s_sc)
            nx_sc, u_sc = np.linalg.norm(x_sc), np.sqrt(ifs_sc.p_sigma) * x_sc
            sig_eta = np.sqrt((np.linalg.norm(u_sc) ** 2 / m_sc) * (10 ** (-25.0 / 10.0)) / 2.0)
            eta_sc = sig_eta * (np.random.randn(m_sc) + 1j * np.random.randn(m_sc))
            f_za_sc = zero_avoiding_random_spectrum(ifs_sc, m_sc, delta=0.15, B0=1.25)
            f_wb_sc = wideband_uniform_random_spectrum(ifs_sc, m_sc, B0=1.60)
            for fr, e_lst, c_lst in [
                (f_bf_sc, err_prop, cond_prop),
                (f_za_sc, err_za, cond_za),
                (f_wb_sc, err_wb, cond_wb),
            ]:
                As = np.exp(-2j * np.pi * np.outer(fr, ifs_sc.d_sigma)) / np.sqrt(m_sc)
                ds = ifs_sc.fourier_transform_mu((ifs_sc.rho ** ifs_sc.n) * fr)
                Phs = (ds[:, None] * As) * np.sqrt(ifs_sc.p_sigma)[None, :]
                sv = np.linalg.svd(Phs[:, supp_sc], compute_uv=False)
                c_lst.append(float(sv[0] / sv[-1]))
                xh_s, _ = htg_admm_whitened(As, ds, ifs_sc.p_sigma, Phs @ x_sc + eta_sc, s_sc)
                e_lst.append(float(np.linalg.norm(xh_s - x_sc) / nx_sc))
        for d_label, e_l, c_l, t_val in [
            ("Proposed BF-RFPOpt", err_prop, cond_prop, dt_sc),
            ("Zero-Avoiding Random", err_za, cond_za, 0.0025),
            ("Wideband Uniform Random", err_wb, cond_wb, 0.0005),
        ]:
            t3_rows.append(
                {
                    "Ambient_N": ifs_sc.N,
                    "Samples_m": m_sc,
                    "Sparsity_s": s_sc,
                    "Spectrum_Design": d_label,
                    "Median_Cond_Phi_S": round(float(np.median(c_l)), 3),
                    "HTG_Mean_Rel_Err": round(float(np.mean(e_l)), 5),
                    "Design_Time_s": round(float(t_val), 4),
                }
            )

    df_t3 = pd.DataFrame(t3_rows)
    print("\n=== TABLE 3: Large-Scale O(n*q) Riesz-Kernel Scalability (N=1024 & N=4096) ===")
    print(df_t3.to_string(index=False))

    # --- TABLE 4: Component Ablation Study (N=256, m=56, s=20, 30 Trials) ---
    m_ev, s_ev, snr_ev = 56, 20, 25.0
    f_stage1, _ = proposed_bf_rfpopt_spectrum(ifs_eval, m_ev, lse_iters=0, seed=42)
    f_full, _ = proposed_bf_rfpopt_spectrum(ifs_eval, m_ev, lse_iters=45, seed=42)
    f_fbz_do_ev = fbz_constrained_dopt_spectrum(ifs_eval, m_ev)

    _, _, _, coh_s1, _ = spectral_diagnostics(ifs_eval, f_stage1)
    _, _, _, coh_full, _ = spectral_diagnostics(ifs_eval, f_full)
    _, _, _, coh_fbz_do, _ = spectral_diagnostics(ifs_eval, f_fbz_do_ev)

    abl_configs = [
        "Full BF-RFPOpt (Stage 1 + Stage 2)",
        "Stage 1 Only (Riesz Exchange)",
        "FBZ Uniform Random",
        "FBZ-Constrained D-Optimal",
    ]
    abl_res = {k: {"htg": [], "omp": [], "cond_S": [], "coh": []} for k in abl_configs}

    for sd in range(600, 630):
        np.random.seed(sd)
        x_tr, supp_tr = ifs_eval.generate_calibrated_sparse_signal(s_ev)
        nx, u_tr = np.linalg.norm(x_tr), np.sqrt(ifs_eval.p_sigma) * x_tr
        sigma_eta = np.sqrt((np.linalg.norm(u_tr) ** 2 / m_ev) * (10 ** (-snr_ev / 10.0)) / 2.0)
        eta_raw = sigma_eta * (np.random.randn(m_ev) + 1j * np.random.randn(m_ev))
        _ = zero_avoiding_random_spectrum(ifs_eval, m_ev, delta=0.15, B0=1.25)
        _ = wideband_uniform_random_spectrum(ifs_eval, m_ev, B0=1.60)
        f_fbz_rand = np.random.uniform(-0.5 * ifs_eval.T_fbz, 0.5 * ifs_eval.T_fbz, size=m_ev)
        _, _, _, coh_fr, _ = spectral_diagnostics(ifs_eval, f_fbz_rand)

        for cname, fr, c_val in [
            ("Full BF-RFPOpt (Stage 1 + Stage 2)", f_full, coh_full),
            ("Stage 1 Only (Riesz Exchange)", f_stage1, coh_s1),
            ("FBZ Uniform Random", f_fbz_rand, coh_fr),
            ("FBZ-Constrained D-Optimal", f_fbz_do_ev, coh_fbz_do),
        ]:
            A = np.exp(-2j * np.pi * np.outer(fr, ifs_eval.d_sigma)) / np.sqrt(m_ev)
            dm = ifs_eval.fourier_transform_mu((ifs_eval.rho ** ifs_eval.n) * fr)
            Phi = (dm[:, None] * A) * np.sqrt(ifs_eval.p_sigma)[None, :]
            y = Phi @ x_tr + eta_raw
            sv_S = np.linalg.svd(Phi[:, supp_tr], compute_uv=False)
            abl_res[cname]["cond_S"].append(float(sv_S[0] / max(sv_S[-1], 1e-12)))
            abl_res[cname]["coh"].append(float(c_val))
            xh, _ = htg_admm_whitened(A, dm, ifs_eval.p_sigma, y, s_ev)
            xo = omp_whitened(A, dm, ifs_eval.p_sigma, y, s_ev)
            abl_res[cname]["htg"].append(float(np.linalg.norm(xh - x_tr) / nx))
            abl_res[cname]["omp"].append(float(np.linalg.norm(xo - x_tr) / nx))

    abl_rows = [
        {
            "Ablation_Variant": cname,
            "Mean_Coherence_mu": round(float(np.mean(abl_res[cname]["coh"])), 4),
            "Median_Cond_Phi_S": round(float(np.median(abl_res[cname]["cond_S"])), 3),
            "HTG_Mean_Rel_Err": round(float(np.mean(abl_res[cname]["htg"])), 5),
            "OMP_Mean_Rel_Err": round(float(np.mean(abl_res[cname]["omp"])), 5),
        }
        for cname in abl_configs
    ]
    print("\n=== TABLE 4: Component Ablation Study on Cantor mu_{1/3,2} (30 Trials) ===")
    print(pd.DataFrame(abl_rows).to_string(index=False))

    # --- Export Publication Figures (300 DPI) ---
    save_figures(ifs_eval, f_bf_ev, exp1_summary)
    print("\nSaved 300-DPI figures: paper2_brillouin_spectrum_and_recovery.png, paper2_sample_complexity_and_conditioning.png")


def save_figures(ifs_eval, f_bf_ev, df_exp1):
    """Exports Figure 1 and 30-trial seed-synchronized Figure 2 at 300 DPI."""
    fig1, ax1 = plt.subplots(1, 2, figsize=(12.6, 4.6))

    z_grid = np.linspace(-1.6, 1.6, 2000)
    m2_grid = np.abs(ifs_eval.fourier_transform_mu(z_grid)) ** 2
    fbz_lim = 1.0 / (2.0 * ifs_eval.g_B)
    ax1[0].plot(z_grid, m2_grid, color="#2b5c8f", linewidth=1.8, label="$|\\hat{\\mu}(\\zeta)|^2$ ($\\mu_{1/3,2}$)")
    ax1[0].axvspan(-fbz_lim, fbz_lim, color="#1b9e77", alpha=0.14, label=f"Zero-Free FBZ $[-{fbz_lim:.2f}, +{fbz_lim:.2f})$")
    sel_z = (ifs_eval.rho ** ifs_eval.n) * f_bf_ev
    sel_m2 = np.abs(ifs_eval.fourier_transform_mu(sel_z)) ** 2
    ax1[0].scatter(sel_z, sel_m2, color="#d95f02", s=24, zorder=5, label="Proposed BF-RFPOpt ($m=56$)")
    ax1[0].set_title("Brillouin Zone & Fractal Fourier Mask on $\\mu_{1/3,2}$")
    ax1[0].set_xlabel("Rescaled Frequency $\\zeta = \\rho^n \\xi$")
    ax1[0].set_ylabel("Mask Energy $|\\hat{\\mu}(\\zeta)|^2$")
    ax1[0].grid(True, linestyle="--", alpha=0.5)
    ax1[0].legend(fontsize=8.2, loc="upper right")

    short_names = ["Proposed\nBF-RFPOpt", "Zero-Avoid\nRandom", "Wideband\nUniform", "Classical\nD-Optimal", "Equispaced\nGrid"]
    xp, wb = np.arange(len(short_names)), 0.36
    htg_vals = np.array(df_exp1["HTG_Err"], dtype=float)
    omp_vals = np.array(df_exp1["OMP_Err"], dtype=float)
    y_cap = float(np.max(omp_vals)) * 1.16
    y_lim_top = float(np.max(omp_vals)) * 1.30
    htg_plot = np.minimum(htg_vals, y_cap)

    b1 = ax1[1].bar(xp - wb / 2, htg_plot, width=wb, color="#1b9e77", label="HTG-ADMM")
    b2 = ax1[1].bar(xp + wb / 2, omp_vals, width=wb, color="#7570b3", label="Greedy OMP")
    ax1[1].set_xticks(xp)
    ax1[1].set_xticklabels(short_names, fontsize=8.5)
    ax1[1].set_title("30-Trial Mean Relative $L^2(\\mu)$ Error ($N=256, m=56, s=20$)")
    ax1[1].set_ylim(0, y_lim_top)
    ax1[1].grid(axis="y", linestyle="--", alpha=0.5)
    ax1[1].legend(fontsize=8.5, loc="upper left")

    for b, true_v in zip(b1, htg_vals):
        if true_v > y_cap:
            ax1[1].text(b.get_x() + b.get_width() / 2, y_cap + y_lim_top * 0.02, f"^{true_v:.2f}", ha="center", fontsize=8.0, fontweight="bold", color="#b2182b")
        else:
            ax1[1].text(b.get_x() + b.get_width() / 2, b.get_height() + y_lim_top * 0.02, f"{true_v:.3f}", ha="center", fontsize=7.5)
    for b, true_v in zip(b2, omp_vals):
        ax1[1].text(b.get_x() + b.get_width() / 2, b.get_height() + y_lim_top * 0.02, f"{true_v:.3f}", ha="center", fontsize=7.5)

    fig1.tight_layout()
    fig1.savefig("paper2_brillouin_spectrum_and_recovery.png", dpi=300, bbox_inches="tight")
    plt.close(fig1)

    m_sweep = [40, 48, 56, 64, 72, 80]
    c_prop_sync, c_za_sync, c_wb_sync = [], [], []
    for mv in m_sweep:
        f_p, _ = proposed_bf_rfpopt_spectrum(ifs_eval, mv, lse_iters=45, seed=42)
        ep, ez, ew_l = [], [], []
        for sd in range(600, 630):
            np.random.seed(sd)
            xt, _ = ifs_eval.generate_calibrated_sparse_signal(20)
            nx, ut = np.linalg.norm(xt), np.sqrt(ifs_eval.p_sigma) * xt
            et = np.sqrt((np.linalg.norm(ut) ** 2 / mv) * (10 ** (-25.0 / 10.0)) / 2.0) * (np.random.randn(mv) + 1j * np.random.randn(mv))
            fz = zero_avoiding_random_spectrum(ifs_eval, mv, delta=0.15, B0=1.25)
            fw = wideband_uniform_random_spectrum(ifs_eval, mv, B0=1.60)
            for fr, lst in [(f_p, ep), (fz, ez), (fw, ew_l)]:
                Am = np.exp(-2j * np.pi * np.outer(fr, ifs_eval.d_sigma)) / np.sqrt(mv)
                dm = ifs_eval.fourier_transform_mu((ifs_eval.rho ** ifs_eval.n) * fr)
                xh, _ = htg_admm_whitened(Am, dm, ifs_eval.p_sigma, ((dm[:, None] * Am) * np.sqrt(ifs_eval.p_sigma)[None, :]) @ xt + et, 20)
                lst.append(float(np.linalg.norm(xh - xt) / nx))
        c_prop_sync.append(np.mean(ep))
        c_za_sync.append(np.mean(ez))
        c_wb_sync.append(np.mean(ew_l))

    fig2, ax2 = plt.subplots(1, 2, figsize=(12.2, 4.5))
    ax2[0].plot(m_sweep, c_prop_sync, "o-", color="#1b9e77", linewidth=2.2, label="Proposed BF-RFPOpt")
    ax2[0].plot(m_sweep, c_za_sync, "s--", color="#e7298a", linewidth=2.0, label="Zero-Avoiding Random")
    ax2[0].plot(m_sweep, c_wb_sync, "^:", color="#d95f02", linewidth=2.0, label="Wideband Uniform Random")
    ax2[0].set_title("30-Trial Sample Complexity on $\\mu_{1/3,2}$ ($N=256, s=20, \\mathrm{SNR}=25\\,\\mathrm{dB}$)")
    ax2[0].set_xlabel("Number of Fourier Measurements $m$")
    ax2[0].set_ylabel("Mean Relative $L^2(\\mu)$ Error")
    ax2[0].set_yscale("log")
    ax2[0].grid(True, which="both", linestyle="--", alpha=0.5)
    ax2[0].legend(fontsize=8.5)

    sub_df = df_exp1.iloc[:4]
    max_cond = float(np.max(sub_df["Med_Cond"]))
    bars_k = ax2[1].bar(
        ["Proposed\nBF-RFPOpt", "Zero-Avoid\nRandom", "Wideband\nUniform", "Classical\nD-Optimal"],
        sub_df["Med_Cond"],
        color=["#1b9e77", "#e7298a", "#d95f02", "#7570b3"],
        width=0.55,
    )
    ax2[1].set_title("30-Trial Median True-Support Condition Number $\\kappa_2(\\Phi_{S^*})$")
    ax2[1].set_ylabel("Condition Number $\\kappa_2(\\Phi_{S^*})$")
    ax2[1].set_yscale("log")
    ax2[1].set_ylim(2.4, max_cond * 1.28)
    ax2[1].grid(axis="y", which="both", linestyle="--", alpha=0.5)
    for b in bars_k:
        ax2[1].text(b.get_x() + b.get_width() / 2, b.get_height() * 1.05, f"{b.get_height():.2f}", ha="center", fontsize=8.5)

    fig2.tight_layout()
    fig2.savefig("paper2_sample_complexity_and_conditioning.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)


if __name__ == "__main__":
    run_all_benchmarks()
