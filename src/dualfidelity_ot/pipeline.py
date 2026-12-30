"""High-level multi-stratum cohort audit pipeline combining all six statistical guardrails."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from .baselines import fit_reml_lmm, gsva_rank_score, pseudobulk_welch_test
from .estimators import (
    bh_fdr,
    delete1_jackknife_ksg_ci,
    donor_cluster_bootstrap_ci,
    donor_permutation_test,
    empirical_2wd_1d,
    gaussian_mi_and_2wd,
    ksg_mi_1d_prejittered,
    prejitter_xy,
)
from .guardrails import check_stop_go_gates, normalize_joint_pooled, residualize_pooled_ols


def _safe_r(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    return r if np.isfinite(r) else 0.0


def run_cohort_audit(
    df: pd.DataFrame,
    strata_spec: Dict[str, dict],
    reference_condition: str,
    compare_condition: str,
    pathways: Sequence[str],
    n_perm: int = 1000,
    n_boot: int = 1000,
    exact_max_comb: int = 1000,
    ksg_k: int = 5,
    ksg_jitter: float = 1e-10,
    ksg_max_cells: int = 2000,
    norm_method: str = "joint_pooled_minmax",
    seed: int = 42,
    min_donors_gate: int = 3,
    min_cells_per_group_gate: int = 100,
) -> Dict[str, object]:
    """Run complete guardrail-hardened dual-fidelity audit across strata and pathways."""
    required = {"condition", "donor_id", "cell_type", "pathway", "input_x", "output_y"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    sub_all = df.loc[df["condition"].isin([reference_condition, compare_condition])].copy()
    qc_report = check_stop_go_gates(
        sub_all,
        conditions=[reference_condition, compare_condition],
        min_donors_per_group=min_donors_gate,
        min_cells_per_donor=30,
        min_cells_per_group=min_cells_per_group_gate,
    )

    audit_rows: List[dict] = []
    metric_rows: List[dict] = []
    comp_rows: List[dict] = []
    base_rows: List[dict] = []
    eps = 1e-6
    min_var = 1e-10

    for s_idx, (s_name, spec) in enumerate(strata_spec.items()):
        cts = set(spec["cell_types"])
        min_c = int(spec.get("min_cells_per_donor", 30))
        res_depth = bool(spec.get("residualize_depth", True))
        res_ct = bool(spec.get("residualize_celltype", False))
        s_df = sub_all.loc[sub_all["cell_type"].isin(cts)].copy()

        for p_idx, pw in enumerate(pathways):
            dpw = s_df.loc[s_df["pathway"] == pw].copy()
            dcounts = dpw.groupby("donor_id")["input_x"].count()
            keep_d = set(dcounts[dcounts >= min_c].index)
            dpw = dpw.loc[dpw["donor_id"].isin(keep_d)].copy()
            d_ref = sorted(dpw.loc[dpw["condition"] == reference_condition, "donor_id"].unique().tolist())
            d_cmp = sorted(dpw.loc[dpw["condition"] == compare_condition, "donor_id"].unique().tolist())
            if len(d_ref) < 2 or len(d_cmp) < 2:
                continue

            x_raw = dpw["input_x"].to_numpy(dtype=np.float64)
            y_raw = dpw["output_y"].to_numpy(dtype=np.float64)
            has_depth = "log_nUMI" in dpw.columns and "log_nGene" in dpw.columns
            depth_mat = dpw[["log_nUMI", "log_nGene"]].to_numpy(dtype=np.float64) if (res_depth and has_depth) else None
            ct_vec = dpw["cell_type"].astype(str).tolist() if res_ct else None
            r_raw = _safe_r(x_raw, y_raw)
            r_x_umi_raw = _safe_r(x_raw, dpw["log_nUMI"].to_numpy(dtype=np.float64)) if has_depth else float("nan")
            r_y_umi_raw = _safe_r(y_raw, dpw["log_nUMI"].to_numpy(dtype=np.float64)) if has_depth else float("nan")

            x_adj, y_adj = residualize_pooled_ols(x_raw, y_raw, depth_mat, ct_vec)
            r_adj = _safe_r(x_adj, y_adj)
            r_x_umi_adj = _safe_r(x_adj, dpw["log_nUMI"].to_numpy(dtype=np.float64)) if has_depth else float("nan")
            r_y_umi_adj = _safe_r(y_adj, dpw["log_nUMI"].to_numpy(dtype=np.float64)) if has_depth else float("nan")
            pct_drop = round(100.0 * (1.0 - abs(r_adj) / max(abs(r_raw), 1e-8)), 1) if res_depth else 0.0
            audit_rows.append({
                "stratum": s_name, "pathway": pw, "n_cells": int(len(dpw)),
                "n_donors_ref": len(d_ref), "n_donors_cmp": len(d_cmp),
                "r_xy_raw": round(r_raw, 5), "r_xy_adj": round(r_adj, 5), "pct_r_reduction": pct_drop,
                "r_x_nUMI_raw": round(r_x_umi_raw, 5), "r_x_nUMI_adj": round(r_x_umi_adj, 8),
                "r_y_nUMI_raw": round(r_y_umi_raw, 5), "r_y_nUMI_adj": round(r_y_umi_adj, 8),
            })

            xn, yn = normalize_joint_pooled(x_adj, y_adj, method=norm_method, min_var=min_var)
            dpw["xn"] = xn
            dpw["yn"] = yn
            dmap_raw, dmap_ksg = {}, {}
            for d_id, gdf in dpw.groupby("donor_id"):
                xv = gdf["xn"].to_numpy(dtype=np.float64)
                yv = gdf["yn"].to_numpy(dtype=np.float64)
                dmap_raw[str(d_id)] = (xv, yv)
                dmap_ksg[str(d_id)] = prejitter_xy(xv, yv, ksg_jitter, seed, 0, s_name, pw, d_id)

            pts = {}
            for cond_lbl, dlist in ((reference_condition, d_ref), (compare_condition, d_cmp)):
                xc = np.concatenate([dmap_raw[d][0] for d in dlist])
                yc = np.concatenate([dmap_raw[d][1] for d in dlist])
                xjc = np.concatenate([dmap_ksg[d][0] for d in dlist])
                yjc = np.concatenate([dmap_ksg[d][1] for d in dlist])
                ig, wg, gg = gaussian_mi_and_2wd(xc, yc, eps, min_var)
                we, ge = empirical_2wd_1d(xc, yc, eps)
                ik = ksg_mi_1d_prejittered(xjc, yjc, ksg_k, min_var, ksg_max_cells, f"{s_name}:{pw}:{cond_lbl}")
                ci_b = donor_cluster_bootstrap_ci(dmap_raw, dlist, n_boot=n_boot, seed=seed + s_idx * 100 + p_idx, eps=eps, min_var=min_var)
                ci_k = delete1_jackknife_ksg_ci(dmap_ksg, dlist, ksg_k, min_var, ksg_max_cells, f"{s_name}:{pw}:{cond_lbl}")
                pts[cond_lbl] = {"INF_gauss": ig, "INF_ksg": ik, "WD2_emp": we, "GMF_emp": ge}
                metric_rows.append({
                    "stratum": s_name, "pathway": pw, "condition": cond_lbl,
                    "n_donors": len(dlist), "n_cells": int(len(xc)),
                    "INF_gauss": round(ig, 5), "INF_gauss_ci_low": round(ci_b["INF_gauss"][0], 5), "INF_gauss_ci_high": round(ci_b["INF_gauss"][1], 5),
                    "GMF_gauss": round(gg, 5), "GMF_gauss_ci_low": round(ci_b["GMF_gauss"][0], 5), "GMF_gauss_ci_high": round(ci_b["GMF_gauss"][1], 5),
                    "INF_ksg": round(ik, 5), "INF_ksg_ci_low": round(ci_k[0], 5), "INF_ksg_ci_high": round(ci_k[1], 5),
                    "WD2_emp": round(we, 5), "WD2_emp_ci_low": round(ci_b["WD2_emp"][0], 5), "WD2_emp_ci_high": round(ci_b["WD2_emp"][1], 5),
                    "GMF_emp": round(ge, 5), "GMF_emp_ci_low": round(ci_b["GMF_emp"][0], 5), "GMF_emp_ci_high": round(ci_b["GMF_emp"][1], 5),
                })

            obs_d = {m: pts[compare_condition][m] - pts[reference_condition][m] for m in ("INF_gauss", "INF_ksg", "WD2_emp", "GMF_emp")}
            pvals, n_eff, pmode = donor_permutation_test(
                dmap_raw, dmap_ksg, d_ref, d_cmp, obs_d,
                n_perm=n_perm, exact_max_comb=exact_max_comb, seed=seed + 700 + s_idx * 31 + p_idx,
                eps=eps, min_var=min_var, ksg_k=ksg_k, ksg_max_cells=ksg_max_cells, token_prefix=f"{s_name}:{pw}",
            )
            for met, dv in obs_d.items():
                comp_rows.append({
                    "stratum": s_name, "pathway": pw, "metric": met,
                    "n_donors_ref": len(d_ref), "n_donors_cmp": len(d_cmp),
                    "n_permutations": int(n_eff), "permutation_mode": pmode,
                    "delta": round(dv, 5), "p_perm": round(pvals[met], 6),
                })

            # Conventional baselines (pseudobulk mean, GSVA-style rank-quantile, REML LMM)
            d_ids = dpw["donor_id"].to_numpy()
            c_arr = dpw["condition"].to_numpy()
            gsva_y = gsva_rank_score(y_raw)
            d_x, p_x = pseudobulk_welch_test(x_adj, d_ids, c_arr, reference_condition, compare_condition)
            d_y, p_y = pseudobulk_welch_test(y_adj, d_ids, c_arr, reference_condition, compare_condition)
            d_yx, p_yx = pseudobulk_welch_test(y_adj - x_adj, d_ids, c_arr, reference_condition, compare_condition)
            g_adj, _ = residualize_pooled_ols(gsva_y, y_raw, depth_mat, ct_vec)
            d_g, p_g = pseudobulk_welch_test(g_adj, d_ids, c_arr, reference_condition, compare_condition)

            cond_num = (c_arr == compare_condition).astype(np.float64)
            cov_cols = [np.ones(len(dpw)), cond_num]
            if depth_mat is not None:
                cov_cols.append(depth_mat[:, 0] - depth_mat[:, 0].mean())
                cov_cols.append(depth_mat[:, 1] - depth_mat[:, 1].mean())
            if res_ct and dpw["cell_type"].nunique() > 1:
                dum = pd.get_dummies(dpw["cell_type"], drop_first=True, dtype=float).to_numpy()
                cov_cols.append(dum - dum.mean(axis=0, keepdims=True))
            X_lmm = np.column_stack(cov_cols)
            b_ly, _, p_ly = fit_reml_lmm(y_raw, X_lmm, d_ids, cond_col_idx=1)
            b_lg, _, p_lg = fit_reml_lmm(gsva_y, X_lmm, d_ids, cond_col_idx=1)
            for bname, eff, pv in (
                ("PB_mean_X", d_x, p_x), ("PB_mean_Y", d_y, p_y), ("PB_diff_YX", d_yx, p_yx),
                ("PB_GSVA_Y", d_g, p_g), ("LMM_mean_Y", b_ly, p_ly), ("LMM_GSVA_Y", b_lg, p_lg),
            ):
                base_rows.append({"stratum": s_name, "pathway": pw, "method": bname, "effect": round(eff, 5), "p_value": round(pv, 6)})

    df_comp = pd.DataFrame(comp_rows)
    if not df_comp.empty:
        df_comp["fdr_q_stratum"] = 1.0
        for _, idx in df_comp.groupby("stratum").groups.items():
            df_comp.loc[idx, "fdr_q_stratum"] = np.round(bh_fdr(df_comp.loc[idx, "p_perm"].to_numpy()), 6)
        df_comp["fdr_q_global"] = np.round(bh_fdr(df_comp["p_perm"].to_numpy()), 6)

    return {
        "qc_report": qc_report,
        "depth_audit": pd.DataFrame(audit_rows),
        "metrics": pd.DataFrame(metric_rows),
        "comparisons": df_comp,
        "baselines": pd.DataFrame(base_rows),
    }
