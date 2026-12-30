"""Conventional and nonlinear dependence baselines: REML LMM, rank-quantile module score,
pseudobulk Welch t, Spearman |rho|, distance correlation (dCor), and RBF-kernel HSIC."""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata, spearmanr, t as student_t, ttest_ind


def rank_quantile_score(mat: np.ndarray) -> np.ndarray:
    """Empirical normal-quantile rank-quantile module score (averaged across module genes if 2D).

    Note: this is a lightweight per-gene ECDF normal-quantile module score, NOT full
    kernel-density GSVA (Hänzelmann et al., 2013).
    """
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        r = rankdata(arr, method="average")
        u = np.clip((r - 0.5) / len(arr), 1e-6, 1.0 - 1e-6)
        return norm.ppf(u)
    n_cells, n_genes = arr.shape
    z_mat = np.empty_like(arr, dtype=np.float64)
    for j in range(n_genes):
        r = rankdata(arr[:, j], method="average")
        u = np.clip((r - 0.5) / n_cells, 1e-6, 1.0 - 1e-6)
        z_mat[:, j] = norm.ppf(u)
    return z_mat.mean(axis=1)


def gsva_rank_score(mat: np.ndarray) -> np.ndarray:
    """Backward-compatible alias for :func:`rank_quantile_score`."""
    return rank_quantile_score(mat)


def spearman_abs(x: np.ndarray, y: np.ndarray) -> float:
    """Absolute Spearman rank correlation |rho_S| (monotonic dependence)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    r = float(spearmanr(x, y).statistic)
    return abs(r) if np.isfinite(r) else 0.0


def _deterministic_cap(x: np.ndarray, y: np.ndarray, max_cells: int = 800, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    n = len(x)
    if max_cells <= 0 or n <= max_cells:
        return x, y
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=max_cells, replace=False))
    return x[idx], y[idx]


def distance_correlation(x: np.ndarray, y: np.ndarray, max_cells: int = 800, seed: int = 42) -> float:
    """Empirical distance correlation dCor(x, y) in [0, 1] (Székely et al., 2007)."""
    xa, ya = _deterministic_cap(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), max_cells, seed)
    n = len(xa)
    if n < 4 or float(np.std(xa)) < 1e-12 or float(np.std(ya)) < 1e-12:
        return 0.0
    A = np.abs(xa[:, None] - xa[None, :])
    B = np.abs(ya[:, None] - ya[None, :])
    Ac = A - A.mean(axis=0, keepdims=True) - A.mean(axis=1, keepdims=True) + A.mean()
    Bc = B - B.mean(axis=0, keepdims=True) - B.mean(axis=1, keepdims=True) + B.mean()
    dcov2 = float(np.mean(Ac * Bc))
    dvarx = float(np.mean(Ac * Ac))
    dvary = float(np.mean(Bc * Bc))
    denom = float(np.sqrt(max(dvarx * dvary, 0.0)))
    if denom < 1e-18:
        return 0.0
    return float(np.sqrt(max(dcov2, 0.0) / denom))


def hsic_rbf(
    x: np.ndarray,
    y: np.ndarray,
    sigma_x: float | None = None,
    sigma_y: float | None = None,
    max_cells: int = 800,
    seed: int = 42,
) -> float:
    """Biased empirical RBF-kernel HSIC(x, y) with optional pooled median-heuristic bandwidths (Gretton et al., 2005)."""
    xa, ya = _deterministic_cap(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), max_cells, seed)
    n = len(xa)
    if n < 4 or float(np.std(xa)) < 1e-12 or float(np.std(ya)) < 1e-12:
        return 0.0
    Dx2 = (xa[:, None] - xa[None, :]) ** 2
    Dy2 = (ya[:, None] - ya[None, :]) ** 2
    if sigma_x is None or sigma_x <= 0:
        tri = Dx2[np.triu_indices(n, k=1)]
        med = float(np.median(tri[tri > 0])) if np.any(tri > 0) else 1.0
        sigma_x = float(np.sqrt(max(med, 1e-12)))
    if sigma_y is None or sigma_y <= 0:
        tri = Dy2[np.triu_indices(n, k=1)]
        med = float(np.median(tri[tri > 0])) if np.any(tri > 0) else 1.0
        sigma_y = float(np.sqrt(max(med, 1e-12)))
    K = np.exp(-Dx2 / (2.0 * sigma_x ** 2))
    L = np.exp(-Dy2 / (2.0 * sigma_y ** 2))
    Kc = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
    Lc = L - L.mean(axis=0, keepdims=True) - L.mean(axis=1, keepdims=True) + L.mean()
    return float(max(0.0, np.sum(Kc * Lc) / (n * n)))


def fit_reml_lmm(
    y: np.ndarray,
    X: np.ndarray,
    groups: np.ndarray,
    cond_col_idx: int = 1,
) -> Tuple[float, float, float]:
    """Exact pure-SciPy Woodbury REML random-intercept linear mixed-effects model: y = X beta + b_g + eps.

    Returns (beta_cond, se_cond, two_sided_p_value) with df = n_groups - 2.
    """
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    _, g_inv = np.unique(groups, return_inverse=True)
    n_g = int(g_inv.max()) + 1
    order = np.argsort(g_inv, kind="mergesort")
    g_sorted = g_inv[order]
    y_s = y[order]
    X_s = X[order]
    splits = np.flatnonzero(np.diff(g_sorted)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [n]))
    counts = (ends - starts).astype(np.float64)

    XtX_full = X_s.T @ X_s
    Xty_full = X_s.T @ y_s
    yty_full = float(y_s @ y_s)
    Xg_sum = np.add.reduceat(X_s, starts, axis=0)
    yg_sum = np.add.reduceat(y_s, starts)

    def _eval(lam: float) -> Tuple[float, float, np.ndarray, np.ndarray]:
        w = lam / (1.0 + counts * lam)
        XtVinvX = XtX_full - (Xg_sum.T * w) @ Xg_sum
        XtVinvy = Xty_full - (Xg_sum.T * w) @ yg_sum
        sign, logdet_XtVX = np.linalg.slogdet(XtVinvX)
        if sign <= 0 or not np.isfinite(logdet_XtVX):
            return 1e30, 1e30, np.zeros(p), np.eye(p)
        try:
            beta = np.linalg.solve(XtVinvX, XtVinvy)
        except np.linalg.LinAlgError:
            return 1e30, 1e30, np.zeros(p), np.eye(p)
        yVinvy = yty_full - float(np.sum(w * (yg_sum ** 2)))
        q_val = max(yVinvy - float(beta @ XtVinvy), 1e-18)
        logdet_V = float(np.sum(np.log1p(counts * lam)))
        return float(logdet_V + logdet_XtVX + (n - p) * np.log(q_val)), float(q_val), beta, XtVinvX

    nll0, _, _, _ = _eval(0.0)
    res = minimize_scalar(lambda l: _eval(l)[0], bounds=(0.0, 1000.0), method="bounded")
    lam_hat = float(res.x) if float(res.fun) <= nll0 else 0.0
    _, q_val, beta, XtVinvX = _eval(lam_hat)
    sigma2 = q_val / max(n - p, 1)
    cov_beta = sigma2 * np.linalg.pinv(XtVinvX)
    b_c = float(beta[cond_col_idx])
    se_c = float(np.sqrt(max(cov_beta[cond_col_idx, cond_col_idx], 1e-18)))
    p_val = float(2.0 * student_t.sf(abs(b_c / se_c), df=max(n_g - 2, 1)))
    return b_c, se_c, p_val


def pseudobulk_welch_test(
    values: np.ndarray,
    donor_ids: np.ndarray,
    conditions: np.ndarray,
    reference_condition: str,
    compare_condition: str,
) -> Tuple[float, float]:
    """Aggregate cell values to donor means and run Welch two-sample t-test (diff, p_value)."""
    import pandas as pd

    tmp = pd.DataFrame({"donor_id": donor_ids, "condition": conditions, "val": values})
    pb = tmp.groupby(["donor_id", "condition"], as_index=False)["val"].mean()
    ref = pb.loc[pb["condition"] == reference_condition, "val"].to_numpy(dtype=np.float64)
    cmp_v = pb.loc[pb["condition"] == compare_condition, "val"].to_numpy(dtype=np.float64)
    if len(ref) < 2 or len(cmp_v) < 2:
        return float("nan"), float("nan")
    diff = float(np.mean(cmp_v) - np.mean(ref))
    pval = float(ttest_ind(cmp_v, ref, equal_var=False).pvalue)
    return diff, pval
