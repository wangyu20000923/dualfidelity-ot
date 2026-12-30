# dualfidelity-ot

Confounder-hardened **dual-fidelity optimal transport and information-theoretic decoding** (`INF`–`GMF`) for multi-subject single-cell RNA sequencing (scRNA-seq).

`dualfidelity-ot` enforces six mandatory statistical guardrails when translating information-theoretic and optimal-transport metrics (`INF`, mutual information; `GMF = 1 / [WD2 + ε]` with default **`ε = 1e-6`**, inverse 2-Wasserstein distance) to multi-donor scRNA-seq cohorts:

1. **Zero gene overlap (`validate_zero_overlap`)** between upstream (`input_x`) and downstream (`output_y`) modules to prevent algebraic leakage.
2. **Preset Stop/Go QC gates (`check_stop_go_gates`)** enforcing minimum donors per condition, cells per donor, cells per group, and finite-value rates.
3. **Pooled OLS residualization (`residualize_pooled_ols`)** removing `log1p(nUMI)`, `log1p(nGene)`, optional cell-type effects, and optional quadratic depth terms (`poly_degree=2`) while preserving only the **pooled grand mean** (asserted `|r| < 1e-9`).
4. **Joint cross-condition normalization (`normalize_joint_pooled`)** scaling `concat(x_adj, y_adj)` across conditions on a single shared ruler (preventing Gaussian mean–variance `WD2_gauss ≡ 0` collapse; empirical `WD2_emp` can still retain higher-order distributional differences).
5. **Fixed condition-independent per-donor jitter + Delete-1 Donor Jackknife KSG intervals (`prejitter_xy`, `ksg_mi_1d_prejittered`)** eliminating duplicate-cell *k*-NN bias and tie-breaking asymmetry. (Note: simple donor-cluster bootstrap CIs for empirical `WD2_emp`/`GMF_emp` undercover at small donor counts [`70.7%–88.7%` for `N = 6–20`]; use donor-permutation *p*-values for formal inference.)
6. **Automatic exact combinatorial donor permutation (`donor_permutation_test`)** whenever `C(N, n_1) ≤ 1,000` (Monte Carlo otherwise), plus parallel Benjamini–Hochberg FDR (`bh_fdr`) and housekeeping negative-control reporting.

It also ships exact pure-SciPy **REML random-intercept linear mixed-effects modeling** (`fit_reml_lmm`), a lightweight **per-gene ECDF normal-quantile rank-quantile module score** (`rank_quantile_score`; *not* full kernel-density GSVA), **between-group nonlinear dependence baselines** (`spearman_abs`, `distance_correlation`, `hsic_rbf`), **quadratic pooled OLS residualization** (`poly_degree=2`), and **equal-cells-per-donor subsampling** (`subsample_equal_cells_per_donor`) for rigorous donor-aware benchmarking.

## Installation

```bash
git clone https://github.com/wangyu20000923/dualfidelity-ot.git
cd dualfidelity-ot
pip install -e .
```

Verify the installation with the built-in self-test CLI and unit test suite:

```bash
dualfidelity-ot selftest
python -m unittest discover -s tests -v
```

## Quickstart (Python API)

```python
import pandas as pd
from dualfidelity_ot import (
    validate_zero_overlap,
    run_cohort_audit,
    recommend_sample_size,
)

# 1. Enforce zero overlap between upstream and downstream gene modules
modules = {
    "TGFb_EMT": (["TGFBR1", "TGFBR2", "SMAD2", "SMAD3", "SMAD4", "ACVR1"],
                 ["SERPINE1", "FN1", "VIM", "CDH2", "SNAI1", "SNAI2", "MMP2", "COL1A1", "ACTA2", "CCN2"]),
}
validate_zero_overlap(modules)

# 2. Check donor sample-size recommendation
print(recommend_sample_size(effect_type="nonlinear_mi", n_per_group=16))

# 3. Run full guardrail-hardened multi-stratum audit
df = pd.read_csv("pathway_scores_with_depth.csv")
# Required columns: condition, donor_id, cell_type, pathway, input_x, output_y, log_nUMI, log_nGene
out = run_cohort_audit(
    df=df,
    strata_spec={
        "All_Airway_DepthCellTypeResid": {
            "cell_types": ["Basal", "Club", "Goblet", "Ciliated"],
            "min_cells_per_donor": 30,
            "residualize_depth": True,
            "residualize_celltype": True,
        }
    },
    reference_condition="Healthy_Control",
    compare_condition="Disease",
    pathways=["TGFb_EMT"],
    n_perm=1000,
    seed=42,
)
print(out["comparisons"])
```

## Command-Line Interface

```bash
# Built-in statistical guardrail verification
dualfidelity-ot selftest

# Audit any formatted CSV table
dualfidelity-ot audit --input pathway_scores.csv --ref Healthy_Control --cmp Disease --out results_audit/
```

## Conditional Sample-Size Planning Note

Statistical power under full Benjamini–Hochberg FDR (`M = 16` or `128`) depends jointly on effect type, effect magnitude, cells per donor, donor count `N`, and testing-family size `M`. No universal donor threshold (e.g., `N ≥ 15–20`) holds across all regimes; consult `recommend_sample_size()` and the accompanying manuscript benchmark tables before designing a study.

## Reproducible Environment & Case Study

Pinned core dependencies are provided in `requirements-lock.txt` (`numpy`, `scipy`, `pandas`, `python >= 3.10`). See `examples/ipf_case_study.py` for an end-to-end cross-disease application comparing Control (`n = 16`, `1,462` cells) versus IPF (`n = 32`, `12,283` cells) airway epithelium from `GSE136831` (sharing the 16 controls with COPD). Always pair primary tests with equal-cell weighting, matched random gene-set controls, KSG subsampling stability, and leave-one-donor-out diagnostics:

- `NFkB_TNF WD2_emp` (`Δ = −0.131, q_glb = 0.0080`) persisted across equal-donor weighting (`16 vs 16`, `p = 0.004`), `B = 50` matched random sets (`p_emp = 0.0196`), and `48/48` same-sign LODO drops.
- `TGFb_EMT INF_ksg` exhibited 2,000-cell hash-subsampling variance (`−0.045` to `−0.073`), attenuated to `−0.0467` (`p = 0.040`) on all `12,283` cells, and dropped `84.5%` upon removing control donor `1372C`.

## Citation & Repository

- **Repository:** https://github.com/wangyu20000923/dualfidelity-ot (release `v0.2.1`)
- **Manuscript:** Wang Y, Zuo Z, Zhang Q, Niu T, He Q, Li W. *Donor-aware calibration of information-theoretic and optimal-transport metrics in human airway single-cell transcriptomics.* Submitted to *Computational Biology and Chemistry* (2026).
- **Corresponding author:** Wei Li (`13522418214@163.com`), Department of Pulmonary Diseases, Fangshan Hospital, Beijing University of Chinese Medicine, Beijing, China.

## License

MIT License (Copyright 2026 Yu Wang).
