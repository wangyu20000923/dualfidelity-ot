"""Statistical guardrails for steady-state multi-subject dual-fidelity inference."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def validate_zero_overlap(modules: Dict[str, Tuple[Sequence[str], Sequence[str]]]) -> None:
    """Assert strict zero overlap between upstream (input_x) and downstream (output_y) gene sets."""
    if not modules:
        raise ValueError("Gene modules dictionary must not be empty.")
    for name, (x_genes, y_genes) in modules.items():
        xs = [str(g).strip().upper() for g in x_genes]
        ys = [str(g).strip().upper() for g in y_genes]
        if not xs or not ys:
            raise ValueError(f"Empty gene set detected in module '{name}'.")
        overlap = sorted(set(xs) & set(ys))
        if overlap:
            raise ValueError(f"Zero-overlap violation in module '{name}': {overlap}")


def check_stop_go_gates(
    df: pd.DataFrame,
    conditions: Sequence[str],
    min_donors_per_group: int = 3,
    min_cells_per_donor: int = 30,
    min_cells_per_group: int = 100,
    max_missing_fraction: float = 0.01,
) -> Dict[str, object]:
    """Evaluate preset Stop/Go QC gates without relaxing thresholds post hoc."""
    failures: List[str] = []
    cond_stats: Dict[str, Dict[str, object]] = {}

    if df.empty:
        return {"decision": "STOP", "failures": ["Input dataframe is empty."], "conditions": {}}

    vals = df[["input_x", "output_y"]].to_numpy(dtype=np.float64)
    missing_frac = float(1.0 - np.isfinite(vals).mean())
    if missing_frac > max_missing_fraction:
        failures.append(f"non_finite_fraction={missing_frac:.4f} > {max_missing_fraction}")

    first_pw = str(df["pathway"].iloc[0])
    for cond in conditions:
        sub = df.loc[(df["condition"] == cond) & (df["pathway"] == first_pw)]
        dcounts = sub.groupby("donor_id")["input_x"].count()
        kept_donors = dcounts[dcounts >= min_cells_per_donor]
        n_donors_ge = int(len(kept_donors))
        n_cells_ge = int(kept_donors.sum())
        cond_stats[cond] = {
            "n_donors_total": int(len(dcounts)),
            "n_donors_ge_min_cells": n_donors_ge,
            "n_cells_ge_min_cells": n_cells_ge,
        }
        if n_donors_ge < min_donors_per_group:
            failures.append(f"{cond}: n_donors_ge{min_cells_per_donor}={n_donors_ge} < {min_donors_per_group}")
        if n_cells_ge < min_cells_per_group:
            failures.append(f"{cond}: n_cells_ge{min_cells_per_donor}={n_cells_ge} < {min_cells_per_group}")

    return {
        "decision": "GO" if not failures else "STOP",
        "missing_fraction": round(missing_frac, 6),
        "failures": failures,
        "conditions": cond_stats,
    }


def residualize_pooled_ols(
    x: np.ndarray,
    y: np.ndarray,
    depth_covariates: np.ndarray | None = None,
    cell_types: Sequence[str] | None = None,
    assert_orth_tol: float = 1e-9,
    poly_degree: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mean-preserving pooled OLS residualization across all conditions combined.

    Preserves ONLY the pooled grand mean (NOT raw condition-group mean differences when
    disease status correlates with library depth). Set ``poly_degree=2`` to include
    centered quadratic and pairwise interaction depth terms.
    """
    if poly_degree not in (1, 2):
        raise ValueError(f"poly_degree must be 1 or 2, got {poly_degree}")
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    cols: List[np.ndarray] = [np.ones(n, dtype=np.float64)]

    depth_cols: List[np.ndarray] = []
    if depth_covariates is not None:
        dc = np.asarray(depth_covariates, dtype=np.float64)
        if dc.ndim == 1:
            dc = dc[:, None]
        centered = []
        for j in range(dc.shape[1]):
            col = dc[:, j] - float(np.mean(dc[:, j]))
            if float(np.std(col)) > 1e-12:
                cols.append(col)
                depth_cols.append(col)
                centered.append(col)
        if poly_degree == 2 and centered:
            for j in range(len(centered)):
                sq = centered[j] ** 2
                sq = sq - float(np.mean(sq))
                if float(np.std(sq)) > 1e-12:
                    cols.append(sq)
                for k in range(j + 1, len(centered)):
                    inter = centered[j] * centered[k]
                    inter = inter - float(np.mean(inter))
                    if float(np.std(inter)) > 1e-12:
                        cols.append(inter)

    if cell_types is not None and len(set(cell_types)) > 1:
        dummies = pd.get_dummies(pd.Series(list(cell_types)), drop_first=True, dtype=float).to_numpy()
        dummies = dummies - dummies.mean(axis=0, keepdims=True)
        for j in range(dummies.shape[1]):
            if float(np.std(dummies[:, j])) > 1e-12:
                cols.append(dummies[:, j])

    if len(cols) == 1:
        return x.copy(), y.copy()

    D = np.column_stack(cols)
    bx, *_ = np.linalg.lstsq(D, x, rcond=None)
    by, *_ = np.linalg.lstsq(D, y, rcond=None)
    x_adj = x - (D @ bx - float(np.mean(x)))
    y_adj = y - (D @ by - float(np.mean(y)))

    for col in depth_cols:
        for arr in (x_adj, y_adj):
            if float(np.std(arr)) > 1e-12:
                r = float(np.corrcoef(arr, col)[0, 1])
                if math.isfinite(r) and abs(r) >= assert_orth_tol:
                    raise AssertionError(f"Post-OLS depth residualization orthogonality failed: |r|={abs(r):.3e}")
    return x_adj, y_adj


def subsample_equal_cells_per_donor(
    df: pd.DataFrame,
    cells_per_donor: int,
    seed: int = 42,
    donor_col: str = "donor_id",
) -> pd.DataFrame:
    """Deterministically downsample every eligible donor to exact ``cells_per_donor`` cells."""
    rng = np.random.default_rng(seed)
    parts: List[pd.DataFrame] = []
    for d_id in sorted(df[donor_col].astype(str).unique()):
        sub = df.loc[df[donor_col].astype(str) == d_id]
        if len(sub) < cells_per_donor:
            continue
        if len(sub) == cells_per_donor:
            parts.append(sub)
        else:
            idx = rng.choice(len(sub), size=cells_per_donor, replace=False)
            parts.append(sub.iloc[np.sort(idx)])
    return pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].copy()


def normalize_joint_pooled(
    x: np.ndarray,
    y: np.ndarray,
    method: str = "joint_pooled_minmax",
    clip_quantiles: Tuple[float, float] = (0.01, 0.99),
    min_var: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale input x and output y on ONE shared ruler across concat(x, y) to preserve WD2/GMF shifts."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    joint = np.concatenate([x, y])
    if method == "joint_pooled_minmax":
        lo = float(np.quantile(joint, clip_quantiles[0]))
        hi = float(np.quantile(joint, clip_quantiles[1]))
        span = max(hi - lo, min_var)
        return (np.clip(x, lo, hi) - lo) / span, (np.clip(y, lo, hi) - lo) / span
    if method == "joint_pooled_zscore":
        mu = float(np.mean(joint))
        sd = max(float(np.std(joint, ddof=1)), min_var)
        return (x - mu) / sd, (y - mu) / sd
    raise ValueError(f"Unsupported normalization method: {method}")


def recommend_sample_size(effect_type: str = "nonlinear_mi", n_per_group: int = 10) -> Dict[str, object]:
    """Return empirical sample-size guidance derived from GSE136831-grounded semi-synthetic benchmarks."""
    table = {
        "nonlinear_mi": {"min_recommended": 15, "target_80pct": 20, "note": "Moderate-strong ΔINF_ksg ≈ 0.07 nats reaches ~53% (N=15) to ~75% (N=20) power."},
        "geometric_wd2": {"min_recommended": 15, "target_80pct": 20, "note": "Moderate ΔWD2_emp ≈ 0.07 reaches ~68% (N=15) to ~89% (N=20) power."},
        "mean_invariant_coupling": {"min_recommended": 15, "target_80pct": 20, "note": "State-switched coupling (w=0.80) reaches ~79% (N=15) to ~90% (N=20) power vs ≤5% for mean baselines."},
    }
    if effect_type not in table:
        raise ValueError(f"Unknown effect_type '{effect_type}'. Choose from {sorted(table)}.")
    rec = dict(table[effect_type])
    rec["n_per_group"] = int(n_per_group)
    rec["status"] = "POWERED" if n_per_group >= rec["target_80pct"] else ("BORDERLINE" if n_per_group >= rec["min_recommended"] else "UNDERPOWERED")
    return rec
