"""Conventional baseline comparators: exact pure-SciPy REML LMM, GSVA-style scoring, and pseudobulk Welch t."""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm, rankdata, t as student_t, ttest_ind


def gsva_rank_score(mat: np.ndarray) -> np.ndarray:
    """GSVA-style ECDF normal-quantile enrichment score (averaged across module genes if 2D)."""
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
