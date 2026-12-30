"""Command-line interface for dualfidelity-ot."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

from .baselines import fit_reml_lmm
from .estimators import donor_permutation_test, prejitter_xy
from .guardrails import normalize_joint_pooled, recommend_sample_size, residualize_pooled_ols, validate_zero_overlap
from .pipeline import run_cohort_audit


def _run_selftest() -> int:
    rng = np.random.default_rng(123)
    validate_zero_overlap({"Demo": (["A", "B"], ["C", "D"])})
    z = rng.normal(0.0, 1.0, size=(300, 2))
    x = 1.2 + 0.5 * z[:, 0] + rng.normal(0.0, 0.5, size=300)
    y = 1.0 + 0.7 * z[:, 0] + rng.normal(0.0, 0.5, size=300)
    xa, ya = residualize_pooled_ols(x, y, depth_covariates=z)
    xn, yn = normalize_joint_pooled(xa, ya)
    assert abs(float(np.corrcoef(xa, z[:, 0])[0, 1])) < 1e-9
    assert float(np.std(xn)) > 0.0 and float(np.std(yn)) > 0.0

    groups = np.repeat(np.arange(10), 20)
    cond = (groups >= 5).astype(np.float64)
    yv = 0.5 * cond + rng.normal(0.0, 0.3, size=10)[groups] + rng.normal(0.0, 0.7, size=200)
    _, _, p_lmm = fit_reml_lmm(yv, np.column_stack([np.ones(200), cond]), groups)
    assert 0.0 <= p_lmm <= 1.0

    dmap = {f"d{i}": (xn[i * 30:(i + 1) * 30], yn[i * 30:(i + 1) * 30]) for i in range(6)}
    jmap = {k: prejitter_xy(v[0], v[1], 1e-10, 42, 0, k) for k, v in dmap.items()}
    pvals, n_eff, mode = donor_permutation_test(dmap, jmap, ["d0", "d1", "d2"], ["d3", "d4", "d5"], {"INF_ksg": 0.05}, exact_max_comb=100)
    assert mode == "exact" and n_eff == 20 and pvals["INF_ksg"] >= 0.0

    rec = recommend_sample_size("nonlinear_mi", 16)
    print(json.dumps({"selftest": "PASS", "exact_perm_n": n_eff, "sample_size_check": rec}, indent=2))
    return 0


def _run_audit(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.input)
    pws = [p.strip() for p in args.pathways.split(",")] if args.pathways else sorted(df["pathway"].astype(str).unique().tolist())
    cts = sorted(df["cell_type"].astype(str).unique().tolist())
    strata = {
        "All_Raw": {"cell_types": cts, "min_cells_per_donor": args.min_cells, "residualize_depth": False, "residualize_celltype": False},
        "All_DepthCellTypeResid": {"cell_types": cts, "min_cells_per_donor": args.min_cells, "residualize_depth": True, "residualize_celltype": True},
    }
    res = run_cohort_audit(df, strata, args.ref, args.cmp, pws, n_perm=args.n_perm, seed=args.seed)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "qc_report.json").write_text(json.dumps(res["qc_report"], indent=2), encoding="utf-8")
    res["depth_audit"].to_csv(out / "depth_audit.csv", index=False)
    res["metrics"].to_csv(out / "dual_fidelity_metrics.csv", index=False)
    res["comparisons"].to_csv(out / "group_comparisons.csv", index=False)
    res["baselines"].to_csv(out / "baseline_comparisons.csv", index=False)
    print(f"Audit complete -> {out} (QC gate: {res['qc_report']['decision']})")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(prog="dualfidelity-ot", description="Confounder-hardened dual-fidelity OT/MI scRNA-seq toolkit.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="Verify all statistical guardrails.")
    pa = sub.add_parser("audit", help="Run a multi-stratum dual-fidelity cohort audit.")
    pa.add_argument("--input", required=True, help="CSV with condition, donor_id, cell_type, pathway, input_x, output_y [, log_nUMI, log_nGene].")
    pa.add_argument("--ref", required=True, help="Reference condition label.")
    pa.add_argument("--cmp", required=True, help="Comparison condition label.")
    pa.add_argument("--pathways", default="", help="Comma-separated pathway list (default: all).")
    pa.add_argument("--out", default="dualfidelity_out", help="Output directory.")
    pa.add_argument("--min-cells", type=int, default=30, help="Minimum cells per donor.")
    pa.add_argument("--n-perm", type=int, default=1000, help="Monte Carlo permutations when C(N,n1)>1000.")
    pa.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = ap.parse_args()
    rc = _run_selftest() if args.cmd == "selftest" else _run_audit(args)
    sys.exit(rc)
