#!/usr/bin/env python3
"""Applied cross-disease case study: Powered human IPF vs Control airway epithelium (GSE136831).

Demonstrates end-to-end deployment of the public `dualfidelity_ot` toolkit on an independent
disease population completely excluded from all COPD analyses:
  - Control: 16 donors (1,462 airway epithelial cells >=30 cells/donor; 1,585 raw)
  - IPF:     32 donors (12,283 airway epithelial cells >=30 cells/donor; 12,283 raw)
Total: 48 donors, 13,745 post-QC airway epithelial cells (satisfying the N>=15-20/group target!).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
import pathlib
import subprocess
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from dualfidelity_ot import (
    bh_fdr,
    check_stop_go_gates,
    delete1_jackknife_ksg_ci,
    donor_cluster_bootstrap_ci,
    donor_permutation_test,
    empirical_2wd_1d,
    fit_reml_lmm,
    gaussian_mi_and_2wd,
    gsva_rank_score,
    ksg_mi_1d_prejittered,
    normalize_joint_pooled,
    prejitter_xy,
    pseudobulk_welch_test,
    recommend_sample_size,
    residualize_pooled_ols,
    validate_zero_overlap,
)

PACK_ROOT = pathlib.Path(__file__).resolve().parents[2]


def save_4fmt(fig: plt.Figure, out_stem: pathlib.Path) -> Dict[str, int]:
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["svg.fonttype"] = "none"
    sizes: Dict[str, int] = {}
    for ext, kw in [
        (".pdf", {"format": "pdf"}),
        (".svg", {"format": "svg"}),
        (".png", {"format": "png", "dpi": 300}),
        (".tiff", {"format": "tiff", "dpi": 300, "pil_kwargs": {"compression": "tiff_lzw"}}),
    ]:
        p = out_stem.with_suffix(ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white", **kw)
        sizes[ext.lstrip(".")] = int(p.stat().st_size)
    plt.close(fig)
    return sizes


def stream_gse136831_ipf(cfg: dict) -> pd.DataFrame:
    """Stream exact real Control vs IPF airway epithelial cells from GSE136831 raw MTX."""
    raw_dir = PACK_ROOT / "data/raw/copd_ot/GSE136831"
    meta_fp = raw_dir / cfg["datasets"]["GSE136831"]["files"]["metadata"]
    genes_fp = raw_dir / cfg["datasets"]["GSE136831"]["files"]["gene_ids"]
    barcodes_fp = raw_dir / cfg["datasets"]["GSE136831"]["files"]["barcodes"]
    mtx_fp = raw_dir / cfg["datasets"]["GSE136831"]["files"]["matrix"]

    allowed_cts = {c.lower() for c in cfg["datasets"]["GSE136831"]["airway_cell_types"]}
    meta = pd.read_csv(meta_fp, sep="\t", low_memory=False)
    meta_sub = meta.loc[
        (meta["CellType_Category"] == "Epithelial")
        & (meta["Disease_Identity"].isin(["Control", "IPF"]))
        & (meta["Manuscript_Identity"].astype(str).str.lower().isin(allowed_cts))
    ].copy()
    meta_sub["condition"] = np.where(meta_sub["Disease_Identity"] == "IPF", "IPF", "Healthy_Control")
    meta_sub["donor_id"] = "GSE136831_" + meta_sub["Subject_Identity"].astype(str)
    meta_sub["cell_type"] = meta_sub["Manuscript_Identity"].astype(str)
    meta_sub["log_nUMI"] = np.log1p(meta_sub["nUMI"].to_numpy(dtype=np.float64))
    meta_sub["log_nGene"] = np.log1p(meta_sub["nGene"].to_numpy(dtype=np.float64))

    # Build barcode -> compact column index
    bc_to_new: Dict[str, int] = {}
    with gzip.open(barcodes_fp, "rt", encoding="utf-8") as fb:
        all_bcs = [line.strip() for line in fb if line.strip()]
    bc_set = set(meta_sub["CellBarcode_Identity"].astype(str).tolist())
    meta_idx = meta_sub.set_index("CellBarcode_Identity")
    kept_bcs = [bc for bc in all_bcs if bc in bc_set]
    meta_sub = meta_idx.loc[kept_bcs].reset_index()
    old_col_to_new: Dict[int, int] = {}
    cur = 0
    for old_idx, bc in enumerate(all_bcs, start=1):
        if bc in bc_set:
            old_col_to_new[old_idx] = cur
            bc_to_new[bc] = cur
            cur += 1
    n_cells = cur

    # Load gene modules (strict zero overlap verified by dualfidelity_ot)
    modules: Dict[str, Tuple[List[str], List[str]]] = {}
    for pw in cfg["signaling"]["pathways"]:
        xg = [str(g).strip().upper() for g in cfg["signaling"]["gene_modules"][pw]["input_x_genes"]]
        yg = [str(g).strip().upper() for g in cfg["signaling"]["gene_modules"][pw]["output_y_genes"]]
        modules[pw] = (xg, yg)
    validate_zero_overlap(modules)

    target_genes = sorted({g for pair in modules.values() for lst in pair for g in lst})
    target_set = set(target_genes)
    # Parse GeneIDs (1-indexed rows matching MTX)
    gene_to_new: Dict[str, int] = {}
    row_remap: Dict[int, int] = {}
    with gzip.open(genes_fp, "rt", encoding="utf-8") as fg:
        first = fg.readline().strip()
        # Handle optional header row
        has_hdr = ("HGNC" in first.upper() or "GENE" in first.upper() or "SYMBOL" in first.upper())
        row_num = 0
        if not has_hdr and first:
            row_num = 1
            sym = first.split("\t")[0].strip().upper()
            if sym in target_set and sym not in gene_to_new:
                nr = len(gene_to_new)
                gene_to_new[sym] = nr
                row_remap[row_num] = nr
        for line in fg:
            row_num += 1
            parts = [pt.strip().strip('"') for pt in line.strip().split("\t")]
            sym = (parts[1] if len(parts) > 1 and parts[0].startswith("ENSG") else parts[0]).strip().upper()
            if sym in target_set and sym not in gene_to_new:
                nr = len(gene_to_new)
                gene_to_new[sym] = nr
                row_remap[row_num] = nr
    assert len(gene_to_new) >= 55, f"Expected >=55 matched target genes, got {len(gene_to_new)}"

    print(f"[IPF] Streaming MTX for {n_cells} cells x {len(gene_to_new)}/{len(target_genes)} target genes...", flush=True)
    counts_sub = np.zeros((len(gene_to_new), n_cells), dtype=np.float32)
    col_totals = np.zeros(n_cells, dtype=np.float64)
    proc = subprocess.Popen(["gzip", "-dc", str(mtx_fp)], stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    assert proc.stdout is not None
    # Skip MatrixMarket header & dimension line
    for line in proc.stdout:
        if not line.startswith("%"):
            break
    for line in proc.stdout:
        parts = line.split()
        if len(parts) < 3:
            continue
        c = int(parts[1])
        nc = old_col_to_new.get(c)
        if nc is None:
            continue
        v = float(parts[2])
        col_totals[nc] += v
        nr = row_remap.get(int(parts[0]))
        if nr is not None:
            counts_sub[nr, nc] += v
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"gzip -dc failed with code {rc}")
    col_totals[col_totals <= 0] = 1.0
    dense_log = np.log1p(counts_sub * (1e4 / col_totals[None, :])).astype(np.float64)

    frames = []
    for pw, (xg, yg) in modules.items():
        xi = [gene_to_new[g] for g in xg if g in gene_to_new]
        yi = [gene_to_new[g] for g in yg if g in gene_to_new]
        frames.append(pd.DataFrame({
            "cohort": "GSE136831_IPF",
            "condition": meta_sub["condition"].to_numpy(),
            "donor_id": meta_sub["donor_id"].to_numpy(),
            "cell_type": meta_sub["cell_type"].to_numpy(),
            "pathway": pw,
            "input_x": dense_log[xi, :].mean(axis=0),
            "output_y": dense_log[yi, :].mean(axis=0),
            "log_nUMI": meta_sub["log_nUMI"].to_numpy(dtype=np.float64),
            "log_nGene": meta_sub["log_nGene"].to_numpy(dtype=np.float64),
        }))
    return pd.concat(frames, ignore_index=True)


def _worker_stratum_pw(args: tuple) -> dict:
    s_name, spec, pw, dpw, n_perm, n_boot, seed = args
    min_c = int(spec["min_cells_per_donor"])
    res_depth = bool(spec["residualize_depth"])
    res_ct = bool(spec["residualize_celltype"])
    dcounts = dpw.groupby("donor_id")["input_x"].count()
    keep_d = set(dcounts[dcounts >= min_c].index)
    dpw = dpw.loc[dpw["donor_id"].isin(keep_d)].copy()
    d_ref = sorted(dpw.loc[dpw["condition"] == "Healthy_Control", "donor_id"].unique().tolist())
    d_cmp = sorted(dpw.loc[dpw["condition"] == "IPF", "donor_id"].unique().tolist())

    x_raw = dpw["input_x"].to_numpy(dtype=np.float64)
    y_raw = dpw["output_y"].to_numpy(dtype=np.float64)
    depth_mat = dpw[["log_nUMI", "log_nGene"]].to_numpy(dtype=np.float64) if res_depth else None
    ct_vec = dpw["cell_type"].astype(str).tolist() if res_ct else None
    r_raw = float(np.corrcoef(x_raw, y_raw)[0, 1]) if np.std(x_raw) > 1e-12 and np.std(y_raw) > 1e-12 else 0.0
    x_adj, y_adj = residualize_pooled_ols(x_raw, y_raw, depth_mat, ct_vec)
    r_adj = float(np.corrcoef(x_adj, y_adj)[0, 1]) if np.std(x_adj) > 1e-12 and np.std(y_adj) > 1e-12 else 0.0
    pct_drop = round(100.0 * (1.0 - abs(r_adj) / max(abs(r_raw), 1e-8)), 1) if res_depth else 0.0

    audit_row = {
        "stratum": s_name, "pathway": pw, "n_cells": int(len(dpw)),
        "n_donors_ctrl": len(d_ref), "n_donors_ipf": len(d_cmp),
        "r_xy_raw": round(r_raw, 5), "r_xy_adj": round(r_adj, 5), "pct_r_reduction": pct_drop,
        "r_x_nUMI_raw": round(float(np.corrcoef(x_raw, dpw["log_nUMI"])[0, 1]), 5),
        "r_x_nUMI_adj": round(float(np.corrcoef(x_adj, dpw["log_nUMI"])[0, 1]), 8),
        "r_y_nUMI_raw": round(float(np.corrcoef(y_raw, dpw["log_nUMI"])[0, 1]), 5),
        "r_y_nUMI_adj": round(float(np.corrcoef(y_adj, dpw["log_nUMI"])[0, 1]), 8),
    }

    xn, yn = normalize_joint_pooled(x_adj, y_adj, method="joint_pooled_minmax")
    dpw["xn"] = xn
    dpw["yn"] = yn
    dmap_raw, dmap_ksg = {}, {}
    for d_id, gdf in dpw.groupby("donor_id"):
        xv = gdf["xn"].to_numpy(dtype=np.float64)
        yv = gdf["yn"].to_numpy(dtype=np.float64)
        dmap_raw[str(d_id)] = (xv, yv)
        dmap_ksg[str(d_id)] = prejitter_xy(xv, yv, 1e-10, seed, 0, "ipf", s_name, pw, d_id)

    pts = {}
    metric_rows = []
    for cond_lbl, dlist in (("Healthy_Control", d_ref), ("IPF", d_cmp)):
        xc = np.concatenate([dmap_raw[d][0] for d in dlist])
        yc = np.concatenate([dmap_raw[d][1] for d in dlist])
        xjc = np.concatenate([dmap_ksg[d][0] for d in dlist])
        yjc = np.concatenate([dmap_ksg[d][1] for d in dlist])
        ig, _, gg = gaussian_mi_and_2wd(xc, yc, 1e-6, 1e-10)
        we, ge = empirical_2wd_1d(xc, yc, 1e-6)
        ik = ksg_mi_1d_prejittered(xjc, yjc, 5, 1e-10, 2000, f"ipf:{s_name}:{pw}:{cond_lbl}")
        ci_b = donor_cluster_bootstrap_ci(dmap_raw, dlist, n_boot=n_boot, seed=seed, eps=1e-6, min_var=1e-10)
        ci_k = delete1_jackknife_ksg_ci(dmap_ksg, dlist, 5, 1e-10, 2000, f"ipf:{s_name}:{pw}:{cond_lbl}")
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

    obs_d = {m: pts["IPF"][m] - pts["Healthy_Control"][m] for m in ("INF_gauss", "INF_ksg", "WD2_emp", "GMF_emp")}
    pvals, n_eff, pmode = donor_permutation_test(
        dmap_raw, dmap_ksg, d_ref, d_cmp, obs_d,
        n_perm=n_perm, exact_max_comb=1000, seed=seed + 700,
        eps=1e-6, min_var=1e-10, ksg_k=5, ksg_max_cells=2000, token_prefix=f"ipf:{s_name}:{pw}",
    )
    comp_rows = [
        {
            "stratum": s_name, "pathway": pw, "metric": met,
            "n_donors_ctrl": len(d_ref), "n_donors_ipf": len(d_cmp),
            "n_permutations": int(n_eff), "permutation_mode": pmode,
            "delta": round(dv, 5), "p_perm": round(pvals[met], 6),
        }
        for met, dv in obs_d.items()
    ]

    # Conventional baselines on All_Airway_DepthCellTypeResid & Club_DepthResid
    base_rows = []
    if s_name in ("All_Airway_DepthCellTypeResid", "Club_DepthResid"):
        d_ids = dpw["donor_id"].to_numpy()
        c_arr = dpw["condition"].to_numpy()
        gsva_y = gsva_rank_score(y_raw)
        g_adj, _ = residualize_pooled_ols(gsva_y, y_raw, depth_mat, ct_vec)
        d_x, p_x = pseudobulk_welch_test(x_adj, d_ids, c_arr, "Healthy_Control", "IPF")
        d_y, p_y = pseudobulk_welch_test(y_adj, d_ids, c_arr, "Healthy_Control", "IPF")
        d_yx, p_yx = pseudobulk_welch_test(y_adj - x_adj, d_ids, c_arr, "Healthy_Control", "IPF")
        d_g, p_g = pseudobulk_welch_test(g_adj, d_ids, c_arr, "Healthy_Control", "IPF")
        cov_cols = [np.ones(len(dpw)), (c_arr == "IPF").astype(np.float64)]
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
            base_rows.append({"stratum": s_name, "pathway": pw, "method": bname, "n_ctrl": len(d_ref), "n_ipf": len(d_cmp), "effect": round(eff, 5), "p_value": round(pv, 6)})

    return {"audit": audit_row, "metrics": metric_rows, "comps": comp_rows, "bases": base_rows}


def plot_fig7(df_audit: pd.DataFrame, df_met: pd.DataFrame, df_comp: pd.DataFrame) -> Dict[str, int]:
    """Clean 3-panel publication Fig 7 with below-axis legends (zero occlusion)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.55), dpi=300)
    plt.subplots_adjust(wspace=0.31, bottom=0.30, top=0.89)

    pws = ["NFkB_TNF", "IFN_Gamma", "TGFb_EMT", "Negative_Control_Housekeeping"]
    pw_nice = {"NFkB_TNF": "NFκB/TNF", "IFN_Gamma": "IFN-γ", "TGFb_EMT": "TGF-β/EMT", "Negative_Control_Housekeeping": "Housekeeping"}
    pw_short = {"NFkB_TNF": "TNF", "IFN_Gamma": "IFN-γ", "TGFb_EMT": "TGF-β", "Negative_Control_Housekeeping": "HK"}

    # Panel A: Depth + Cell-Type OLS Attenuation (All_Airway_DepthCellTypeResid)
    ax = axes[0]
    a_sub = df_audit[df_audit["stratum"] == "All_Airway_DepthCellTypeResid"].set_index("pathway")
    xpos = np.arange(len(pws))
    w = 0.30
    r_raw = [abs(a_sub.loc[p, "r_xy_raw"]) for p in pws]
    r_adj = [abs(a_sub.loc[p, "r_xy_adj"]) for p in pws]
    ax.bar(xpos - 0.19, r_raw, w, color="#9ECAE1", edgecolor="#333333", lw=0.4, label="Raw (unadjusted)")
    ax.bar(xpos + 0.19, r_adj, w, color="#08519C", edgecolor="#333333", lw=0.4, label="Depth + CT OLS")
    for i, p in enumerate(pws):
        pct = float(a_sub.loc[p, "pct_r_reduction"])
        ax.text(xpos[i] + 0.21, r_adj[i] + 0.015, f"−{pct:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#08306B")
    ax.set_xticks(xpos)
    ax.set_xticklabels([pw_nice[p] for p in pws], fontsize=8.4)
    ax.set_ylim(0, max(r_raw) * 1.24)
    ax.set_ylabel("|Pearson r(x, y)|", fontsize=9.8)
    ax.set_title("A. IPF Depth + CT OLS Attenuation (13,745 cells)", fontsize=9.9, fontweight="bold", pad=8)
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    # Panel B: Heatmap of IPF - Control ΔINF_ksg across 7 strata x 4 pathways
    ax = axes[1]
    strata_order = [
        "All_Airway_Raw", "All_Airway_DepthResid", "All_Airway_DepthCellTypeResid",
        "Ciliated_DepthResid", "Secretory_DepthResid", "Club_DepthResid", "Basal_DepthResid",
    ]
    st_lbls = ["Raw", "Depth", "All+CT", "Ciliated", "Secretory", "Club", "Basal"]
    sub_c = df_comp[df_comp["metric"] == "INF_ksg"]
    mat = np.full((len(strata_order), len(pws)), np.nan)
    ann = [["" for _ in pws] for _ in strata_order]
    for i, st in enumerate(strata_order):
        for j, pw in enumerate(pws):
            rr = sub_c[(sub_c["stratum"] == st) & (sub_c["pathway"] == pw)]
            if rr.empty:
                continue
            d = float(rr["delta"].iloc[0])
            p = float(rr["p_perm"].iloc[0])
            qs = float(rr["fdr_q_stratum"].iloc[0])
            qg = float(rr["fdr_q_global"].iloc[0])
            mat[i, j] = d
            badge = "***" if qg < 0.05 else ("**" if qs < 0.05 else ("*" if p < 0.05 else ""))
            ann[i][j] = f"{d:+.3f}{badge}"
    vmax = max(0.08, float(np.nanmax(np.abs(mat))))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(len(strata_order)):
        for j in range(len(pws)):
            if ann[i][j]:
                col = "white" if abs(mat[i, j]) > 0.42 * vmax else "#111111"
                ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=6.8, color=col, fontweight="bold" if "*" in ann[i][j] else "normal")
    ax.set_xticks(range(len(pws)))
    ax.set_xticklabels([pw_short[p] for p in pws], fontsize=8.4)
    ax.set_yticks(range(len(strata_order)))
    ax.set_yticklabels(st_lbls, fontsize=8.1)
    ax.set_title("B. IPF − Control ΔINF_ksg (* p, ** q_str, *** q_glb)", fontsize=9.8, fontweight="bold", pad=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=7.5)

    # Panel C: All_Airway_DepthCellTypeResid INF_ksg vs GMF_emp phase space (Control n=16 vs IPF n=32)
    ax = axes[2]
    m_sub = df_met[df_met["stratum"] == "All_Airway_DepthCellTypeResid"]
    ccols = {"Healthy_Control": "#1b9e77", "IPF": "#d95f02"}
    pmark = {"NFkB_TNF": "o", "IFN_Gamma": "s", "TGFb_EMT": "^", "Negative_Control_Housekeeping": "D"}
    for _, row in m_sub.iterrows():
        c, p = str(row["condition"]), str(row["pathway"])
        xv, yv = float(row["INF_ksg"]), float(row["GMF_emp"])
        ax.errorbar(
            xv, yv,
            xerr=[[max(0.0, xv - float(row["INF_ksg_ci_low"]))], [max(0.0, float(row["INF_ksg_ci_high"]) - xv)]],
            yerr=[[max(0.0, yv - float(row["GMF_emp_ci_low"]))], [max(0.0, float(row["GMF_emp_ci_high"]) - yv)]],
            fmt=pmark[p], color=ccols[c], ecolor=ccols[c], elinewidth=0.95, capsize=2.2, alpha=0.90, markersize=6.8, zorder=3,
        )
    ax.set_xlim(-0.045, max(0.32, float(m_sub["INF_ksg_ci_high"].max()) + 0.025))
    # Connect Control -> IPF dashed trajectory arrows for clarity
    for p in pws:
        rc0 = m_sub[(m_sub["pathway"] == p) & (m_sub["condition"] == "Healthy_Control")].iloc[0]
        rc1 = m_sub[(m_sub["pathway"] == p) & (m_sub["condition"] == "IPF")].iloc[0]
        ax.annotate("", xy=(float(rc1["INF_ksg"]), float(rc1["GMF_emp"])), xytext=(float(rc0["INF_ksg"]), float(rc0["GMF_emp"])),
                    arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.8, ls="--", shrinkA=5, shrinkB=5), zorder=2)
    ax.set_xlabel("KSG Informational Fidelity (INF_ksg, nats)", fontsize=9.6)
    ax.set_ylabel("Empirical Geometric Fidelity (GMF_emp)", fontsize=9.6)
    ax.set_title("C. All+CT Dual-Fidelity Space (16 Ctrl vs 32 IPF)", fontsize=9.8, fontweight="bold", pad=8)
    ax.grid(True, ls="--", alpha=0.35)
    hs = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1b9e77", markersize=6.8, label="Control (n=16)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d95f02", markersize=6.8, label="IPF (n=32)"),
    ] + [plt.Line2D([0], [0], marker=pmark[p], color="#444444", ls="None", markersize=6.0, label=pw_nice[p]) for p in pws]
    ax.legend(handles=hs, fontsize=7.0, frameon=True, facecolor="white", framealpha=0.95, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, columnspacing=0.8, handletextpad=0.35)

    for idx_ax, ax in enumerate(axes):
        if idx_ax != 1:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8.4)

    return save_4fmt(fig, PACK_ROOT / "publication/figures/Fig7_IPF_Toolkit_Case_Study")


def main() -> None:
    out_dir = PACK_ROOT / "results/IPF_toolkit_case_study"
    out_dir.mkdir(parents=True, exist_ok=True)
    if "--replot-only" in sys.argv:
        df_a = pd.read_csv(out_dir / "ipf_depth_audit.csv")
        df_m = pd.read_csv(out_dir / "ipf_dual_fidelity_metrics.csv")
        df_c = pd.read_csv(out_dir / "ipf_group_comparisons.csv")
        print(json.dumps({"fig7_sizes": plot_fig7(df_a, df_m, df_c)}, indent=2))
        return

    cfg = yaml.safe_load((PACK_ROOT / "config.yaml").read_text(encoding="utf-8"))
    df = stream_gse136831_ipf(cfg)
    qc = check_stop_go_gates(df, ["Healthy_Control", "IPF"], min_donors_per_group=8, min_cells_per_donor=30, min_cells_per_group=100)
    qc["sample_size_guidance"] = recommend_sample_size("nonlinear_mi", min(qc["conditions"]["Healthy_Control"]["n_donors_ge_min_cells"], qc["conditions"]["IPF"]["n_donors_ge_min_cells"]))
    print(f"[IPF QC] decision={qc['decision']} | Ctrl={qc['conditions']['Healthy_Control']} | IPF={qc['conditions']['IPF']}", flush=True)
    (out_dir / "ipf_qc_report.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")

    strata = {
        "All_Airway_Raw": {"cell_types": cfg["datasets"]["GSE136831"]["airway_cell_types"], "min_cells_per_donor": 30, "residualize_depth": False, "residualize_celltype": False},
        "All_Airway_DepthResid": {"cell_types": cfg["datasets"]["GSE136831"]["airway_cell_types"], "min_cells_per_donor": 30, "residualize_depth": True, "residualize_celltype": False},
        "All_Airway_DepthCellTypeResid": {"cell_types": cfg["datasets"]["GSE136831"]["airway_cell_types"], "min_cells_per_donor": 30, "residualize_depth": True, "residualize_celltype": True},
        "Ciliated_DepthResid": {"cell_types": ["Ciliated"], "min_cells_per_donor": 15, "residualize_depth": True, "residualize_celltype": False},
        "Secretory_DepthResid": {"cell_types": ["Club", "Goblet"], "min_cells_per_donor": 10, "residualize_depth": True, "residualize_celltype": False},
        "Club_DepthResid": {"cell_types": ["Club"], "min_cells_per_donor": 10, "residualize_depth": True, "residualize_celltype": False},
        "Basal_DepthResid": {"cell_types": ["Basal"], "min_cells_per_donor": 10, "residualize_depth": True, "residualize_celltype": False},
    }
    pws = list(cfg["signaling"]["pathways"])
    jobs = []
    for s_i, (s_name, spec) in enumerate(strata.items()):
        cts = set(spec["cell_types"])
        for p_i, pw in enumerate(pws):
            dpw = df.loc[(df["cell_type"].isin(cts)) & (df["pathway"] == pw)].copy()
            jobs.append((s_name, spec, pw, dpw, 1000, 1000, 2026 + s_i * 100 + p_i))

    max_workers = min(8, os.cpu_count() or 4)
    print(f"[IPF] Running {len(jobs)} stratum-pathway jobs across {max_workers} cores...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        results = list(ex.map(_worker_stratum_pw, jobs))

    df_audit = pd.DataFrame([r["audit"] for r in results])
    df_met = pd.DataFrame([row for r in results for row in r["metrics"]])
    df_comp = pd.DataFrame([row for r in results for row in r["comps"]])
    df_base = pd.DataFrame([row for r in results for row in r["bases"]])

    df_comp["fdr_q_stratum"] = 1.0
    for _, idx in df_comp.groupby("stratum").groups.items():
        df_comp.loc[idx, "fdr_q_stratum"] = np.round(bh_fdr(df_comp.loc[idx, "p_perm"].to_numpy()), 6)
    df_comp["fdr_q_global"] = np.round(bh_fdr(df_comp["p_perm"].to_numpy()), 6)

    df_audit.to_csv(out_dir / "ipf_depth_audit.csv", index=False)
    df_met.to_csv(out_dir / "ipf_dual_fidelity_metrics.csv", index=False)
    df_comp.to_csv(out_dir / "ipf_group_comparisons.csv", index=False)
    df_base.to_csv(out_dir / "ipf_baseline_comparison.csv", index=False)

    f7 = plot_fig7(df_audit, df_met, df_comp)
    print("=== IPF CASE STUDY SUMMARY ===")
    print("p<0.05:", int((df_comp["p_perm"] < 0.05).sum()), "| q_str<0.05:", int((df_comp["fdr_q_stratum"] < 0.05).sum()), "| q_glb<0.05:", int((df_comp["fdr_q_global"] < 0.05).sum()), f"/ {len(df_comp)}")
    print(df_audit[df_audit["stratum"] == "All_Airway_DepthCellTypeResid"].to_string(index=False))
    print("\nTop IPF hits (q_glb < 0.05 or top 10):")
    print(df_comp.sort_values("p_perm").head(12).to_string(index=False))
    print("\nFig7 sizes:", f7)


if __name__ == "__main__":
    main()
