"""Dual-fidelity estimators, deterministic KSG jitter, jackknife CIs, and exact donor permutations."""
from __future__ import annotations

import hashlib
import itertools
import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma
from scipy.stats import t as student_t


def gaussian_mi_and_2wd(
    x: np.ndarray,
    y: np.ndarray,
    eps: float = 1e-6,
    min_var: float = 1e-10,
) -> Tuple[float, float, float]:
    """Return (INF_gauss, WD2_gauss, GMF_gauss)."""
    if len(x) < 2:
        return 0.0, 0.0, 1.0 / eps
    mx, my = float(np.mean(x)), float(np.mean(y))
    sx, sy = float(np.std(x, ddof=1)), float(np.std(y, ddof=1))
    if sx < min_var or sy < min_var or not math.isfinite(sx) or not math.isfinite(sy):
        mi = 0.0
    else:
        rho = float(np.corrcoef(x, y)[0, 1])
        if not math.isfinite(rho):
            mi = 0.0
        else:
            rho_c = max(min(rho, 1.0 - eps), -1.0 + eps)
            mi = max(0.0, -0.5 * math.log(max(1.0 - rho_c * rho_c, eps)))
    wd2 = math.sqrt((mx - my) ** 2 + (sx - sy) ** 2)
    return mi, wd2, 1.0 / (wd2 + eps)


def empirical_2wd_1d(x: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> Tuple[float, float]:
    """Return (WD2_emp, GMF_emp) using matched 1D empirical order statistics."""
    if len(x) == 0:
        return 0.0, 1.0 / eps
    xs = np.sort(x)
    ys = np.sort(y)
    wd2 = float(np.sqrt(np.mean((xs - ys) ** 2)))
    return wd2, 1.0 / (wd2 + eps)


def _seeded_rng(seed: int, offset: int, *keys: str) -> np.random.Generator:
    token = f"{seed}:{offset}:{'|'.join(str(k) for k in keys)}".encode("utf-8")
    sub_seed = int.from_bytes(hashlib.sha256(token).digest()[:8], "little", signed=False)
    return np.random.default_rng(sub_seed)


def prejitter_xy(
    x: np.ndarray,
    y: np.ndarray,
    jitter: float = 1e-10,
    seed: int = 42,
    offset: int = 0,
    *keys: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply fixed, condition-independent deterministic SHA-256 jitter per (donor_id, pathway)."""
    if jitter <= 0.0 or len(x) == 0:
        return np.asarray(x, dtype=np.float64).copy(), np.asarray(y, dtype=np.float64).copy()
    rng = _seeded_rng(seed, offset, *keys)
    return (
        np.asarray(x, dtype=np.float64) + rng.normal(0.0, jitter, size=len(x)),
        np.asarray(y, dtype=np.float64) + rng.normal(0.0, jitter, size=len(y)),
    )


def ksg_mi_1d_prejittered(
    xj: np.ndarray,
    yj: np.ndarray,
    k: int = 5,
    min_var: float = 1e-10,
    max_cells: int = 2000,
    seed_token: str = "",
) -> float:
    """KSG Estimator 1 (Chebyshev norm) on already fixed-jittered coordinates."""
    n = len(xj)
    if n <= k + 1:
        return 0.0
    if float(np.std(xj)) < min_var or float(np.std(yj)) < min_var:
        return 0.0
    if max_cells > 0 and n > max_cells:
        sub_seed = int.from_bytes(hashlib.sha256(seed_token.encode("utf-8")).digest()[:8], "little")
        idx = np.sort(np.random.default_rng(sub_seed).choice(n, size=max_cells, replace=False))
        xj = xj[idx]
        yj = yj[idx]
        n = max_cells
    pts = np.column_stack([xj, yj])
    tree_xy = cKDTree(pts)
    dists, _ = tree_xy.query(pts, k=k + 1, p=np.inf)
    eps_k = np.nextafter(dists[:, k], 0.0)
    tree_x = cKDTree(xj[:, None])
    tree_y = cKDTree(yj[:, None])
    nx = np.asarray(tree_x.query_ball_point(xj[:, None], eps_k, p=np.inf, return_length=True), dtype=np.float64) - 1.0
    ny = np.asarray(tree_y.query_ball_point(yj[:, None], eps_k, p=np.inf, return_length=True), dtype=np.float64) - 1.0
    mi = float(digamma(k) + digamma(n) - np.mean(digamma(nx + 1.0) + digamma(ny + 1.0)))
    return max(0.0, mi) if math.isfinite(mi) else 0.0


def donor_cluster_bootstrap_ci(
    donor_map_raw: Dict[str, Tuple[np.ndarray, np.ndarray]],
    donors: List[str],
    n_boot: int = 1000,
    seed: int = 42,
    eps: float = 1e-6,
    min_var: float = 1e-10,
) -> Dict[str, Tuple[float, float]]:
    """95% donor-cluster bootstrap CIs for INF_gauss, WD2_gauss, GMF_gauss, WD2_emp, GMF_emp."""
    rng = np.random.default_rng(seed)
    n_d = len(donors)
    vals: Dict[str, List[float]] = {k: [] for k in ("INF_gauss", "WD2_gauss", "GMF_gauss", "WD2_emp", "GMF_emp")}
    for _ in range(n_boot):
        pick = [donors[i] for i in rng.integers(0, n_d, size=n_d)]
        xb = np.concatenate([donor_map_raw[d][0] for d in pick])
        yb = np.concatenate([donor_map_raw[d][1] for d in pick])
        ig, wg, gg = gaussian_mi_and_2wd(xb, yb, eps, min_var)
        we, ge = empirical_2wd_1d(xb, yb, eps)
        vals["INF_gauss"].append(ig)
        vals["WD2_gauss"].append(wg)
        vals["GMF_gauss"].append(gg)
        vals["WD2_emp"].append(we)
        vals["GMF_emp"].append(ge)
    return {k: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) for k, v in vals.items()}


def delete1_jackknife_ksg_ci(
    donor_map_ksg: Dict[str, Tuple[np.ndarray, np.ndarray]],
    donors: List[str],
    ksg_k: int = 5,
    min_var: float = 1e-10,
    max_cells: int = 2000,
    token_prefix: str = "",
) -> Tuple[float, float]:
    """Delete-1 Donor Jackknife 95% CI with Student-t critical value (avoids duplicate-cell k-NN bias)."""
    n_d = len(donors)
    if n_d < 3:
        xa = np.concatenate([donor_map_ksg[d][0] for d in donors])
        ya = np.concatenate([donor_map_ksg[d][1] for d in donors])
        pt = ksg_mi_1d_prejittered(xa, ya, ksg_k, min_var, max_cells, f"{token_prefix}:full")
        return pt, pt
    jk = []
    for i in range(n_d):
        keep = [d for j, d in enumerate(donors) if j != i]
        xj = np.concatenate([donor_map_ksg[d][0] for d in keep])
        yj = np.concatenate([donor_map_ksg[d][1] for d in keep])
        jk.append(ksg_mi_1d_prejittered(xj, yj, ksg_k, min_var, max_cells, f"{token_prefix}:jk:{i}"))
    jk_arr = np.asarray(jk, dtype=np.float64)
    jk_mean = float(np.mean(jk_arr))
    se = math.sqrt(((n_d - 1.0) / n_d) * float(np.sum((jk_arr - jk_mean) ** 2)))
    t_crit = float(student_t.ppf(0.975, df=n_d - 1))
    return max(0.0, jk_mean - t_crit * se), max(0.0, jk_mean + t_crit * se)


def donor_permutation_test(
    donor_map_raw: Dict[str, Tuple[np.ndarray, np.ndarray]],
    donor_map_ksg: Dict[str, Tuple[np.ndarray, np.ndarray]],
    donors_ref: List[str],
    donors_cmp: List[str],
    obs_deltas: Dict[str, float],
    n_perm: int = 1000,
    exact_max_comb: int = 1000,
    seed: int = 42,
    eps: float = 1e-6,
    min_var: float = 1e-10,
    ksg_k: int = 5,
    ksg_max_cells: int = 2000,
    token_prefix: str = "",
) -> Tuple[Dict[str, float], int, str]:
    """Two-sided donor-label permutation test with automatic exact enumeration when C(N, n_1) <= exact_max_comb."""
    all_donors = donors_ref + donors_cmp
    n_tot = len(all_donors)
    n_cmp = len(donors_cmp)
    n_comb = math.comb(n_tot, n_cmp)
    tol = 1e-12
    exceed = {k: 0 for k in obs_deltas}

    def _eval_split(p_cmp_d: List[str], p_ref_d: List[str], p_idx: int) -> None:
        xc = np.concatenate([donor_map_raw[d][0] for d in p_cmp_d])
        yc = np.concatenate([donor_map_raw[d][1] for d in p_cmp_d])
        xr = np.concatenate([donor_map_raw[d][0] for d in p_ref_d])
        yr = np.concatenate([donor_map_raw[d][1] for d in p_ref_d])
        xjc = np.concatenate([donor_map_ksg[d][0] for d in p_cmp_d])
        yjc = np.concatenate([donor_map_ksg[d][1] for d in p_cmp_d])
        xjr = np.concatenate([donor_map_ksg[d][0] for d in p_ref_d])
        yjr = np.concatenate([donor_map_ksg[d][1] for d in p_ref_d])

        if "INF_gauss" in exceed:
            mc, _, _ = gaussian_mi_and_2wd(xc, yc, eps, min_var)
            mr, _, _ = gaussian_mi_and_2wd(xr, yr, eps, min_var)
            if abs(mc - mr) + tol >= abs(obs_deltas["INF_gauss"]):
                exceed["INF_gauss"] += 1
        if "INF_ksg" in exceed:
            kc = ksg_mi_1d_prejittered(xjc, yjc, ksg_k, min_var, ksg_max_cells, f"{token_prefix}:c:{p_idx}")
            kr = ksg_mi_1d_prejittered(xjr, yjr, ksg_k, min_var, ksg_max_cells, f"{token_prefix}:r:{p_idx}")
            if abs(kc - kr) + tol >= abs(obs_deltas["INF_ksg"]):
                exceed["INF_ksg"] += 1
        if "WD2_emp" in exceed or "GMF_emp" in exceed:
            wc, gc = empirical_2wd_1d(xc, yc, eps)
            wr, gr = empirical_2wd_1d(xr, yr, eps)
            if "WD2_emp" in exceed and abs(wc - wr) + tol >= abs(obs_deltas["WD2_emp"]):
                exceed["WD2_emp"] += 1
            if "GMF_emp" in exceed and abs(gc - gr) + tol >= abs(obs_deltas["GMF_emp"]):
                exceed["GMF_emp"] += 1

    if n_comb <= exact_max_comb:
        idx_all = list(range(n_tot))
        for p_idx, cmp_idx in enumerate(itertools.combinations(idx_all, n_cmp)):
            cset = set(cmp_idx)
            _eval_split([all_donors[i] for i in cmp_idx], [all_donors[i] for i in idx_all if i not in cset], p_idx)
        return {k: exceed[k] / float(n_comb) for k in obs_deltas}, n_comb, "exact"

    rng = np.random.default_rng(seed)
    for p_idx in range(n_perm):
        perm = rng.permutation(n_tot)
        _eval_split([all_donors[i] for i in perm[:n_cmp]], [all_donors[i] for i in perm[n_cmp:]], p_idx)
    return {k: (exceed[k] + 1.0) / float(n_perm + 1) for k in obs_deltas}, n_perm, "monte_carlo"


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg false discovery rate adjustment."""
    pv = np.asarray(p_values, dtype=np.float64)
    m = len(pv)
    if m == 0:
        return pv.copy()
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1, dtype=np.float64)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out
