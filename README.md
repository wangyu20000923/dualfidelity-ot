# dualfidelity-ot

Confounder-hardened **dual-fidelity optimal transport and information-theoretic decoding** (`INF`–`GMF`) for multi-subject single-cell RNA sequencing (scRNA-seq).

`dualfidelity-ot` enforces six mandatory statistical guardrails when translating intracellular signaling-fidelity metrics (`INF`, mutual information; `GMF = 1 / [2-WD + ε]`, inverse 2-Wasserstein distance) from controlled perturbations to steady-state human clinical cohorts:

1. **Zero gene overlap (`validate_zero_overlap`)** between upstream (`input_x`) and downstream (`output_y`) modules to prevent algebraic leakage.
2. **Preset Stop/Go QC gates (`check_stop_go_gates`)** enforcing minimum donors per condition, cells per donor, cells per group, and finite-value rates.
3. **Mean-preserving pooled OLS residualization (`residualize_pooled_ols`)** removing `log1p(nUMI)`, `log1p(nGene)`, and optional cell-type effects with post-fit orthogonality assertions (`|r| < 1e-9`).
4. **Joint cross-condition normalization (`normalize_joint_pooled`)** scaling `concat(x_adj, y_adj)` across conditions on a single shared ruler (preventing `WD2 ≡ 0` collapse).
5. **Fixed condition-independent per-donor jitter + Delete-1 Donor Jackknife KSG intervals (`prejitter_xy`, `ksg_mi_1d_prejittered`)** eliminating duplicate-cell *k*-NN bias and tie-breaking asymmetry.
6. **Automatic exact combinatorial donor permutation (`donor_permutation_test`)** whenever `C(N, n_1) ≤ 1,000`, plus parallel Benjamini–Hochberg FDR (`bh_fdr`) and housekeeping negative-control reporting.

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

## Sample-Size Design Guide

Based on semi-synthetic benchmarks grounded in empirical human airway epithelial depth distributions (`60` cells/donor; `α = 0.05`; `+0.60 SD`, `1.35×` depth imbalance):

| Target Scenario | Recommended Donors / Group | Expected Power (Hardened) |
| :--- | :---: | :---: |
| Moderate geometric shift (`δ = 0.40`, `ΔWD2_emp ≈ 0.07`) | **15–20** | 67.5%–88.8% |
| Moderate-strong nonlinear coupling (`λ = 0.80`, `ΔINF_ksg ≈ 0.07` nats) | **20** | 75.0% |
| State-switched mean-invariant coupling (`w = 0.80`, `ΔINF_ksg ≈ 0.08` nats) | **15–20** | 78.8%–90.0% |
| Strong nonlinear / geometric shift (`λ = 1.10`, `δ = 0.65`) | **10–15** | 86.3%–98.8% |

## Applied Case Study

See `examples/ipf_case_study.py` for an end-to-end cross-disease application comparing human **Control (`n = 16` donors, `1,462` cells)** versus **IPF (`n = 32` donors, `12,283` cells; `13,745` total post-QC)** airway epithelium from `GSE136831`:

- Pooled OLS depth/cell-type residualization strips **69.6%–99.6%** of spurious linear `r(x, y)` (`TGFb_EMT`: `0.163 → 0.0007`).
- Meeting the `N ≥ 15–20`/group power benchmark yields **26/112 global-FDR-significant discoveries (`q_glb < 0.05`)**, including `NFkB_TNF` `WD2_emp` alignment across all seven strata (`q_glb = 0.0080`; `All+CT` `GMF_emp` `q_glb = 0.0080`) and `TGFb_EMT` dual-fidelity decoupling (`INF_ksg Δ = −0.073, q_glb = 0.0438`; `WD2_emp Δ = −0.035, q_glb = 0.0186`).
- `Negative_Control_Housekeeping` `GMF_emp` drops sharply (`Δ = −8.259, q_glb = 0.0132`) even though standard downstream mean tests remain blind (`p = 0.889–0.977`).

## Citation & Repository

- **Repository:** https://github.com/wangyu20000923/dualfidelity-ot (release `v0.2.0`)
- **Manuscript:** Wang Y, Zuo Z, Zhang Q, Niu T, He Q, Li W. *Donor-aware calibration of information-theoretic and optimal-transport metrics in human airway single-cell transcriptomics.* Submitted to *Computational Biology and Chemistry* (2026).
- **Corresponding author:** Wei Li (`13522418214@163.com`), Department of Pulmonary Diseases, Fangshan Hospital, Beijing University of Chinese Medicine, Beijing, China.

## License

MIT License (Copyright 2026 Yu Wang).
