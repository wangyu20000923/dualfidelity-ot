"""dualfidelity_ot: Donor-aware calibration of information-theoretic and OT metrics."""
from .baselines import (
    distance_correlation,
    fit_reml_lmm,
    gsva_rank_score,
    hsic_rbf,
    pseudobulk_welch_test,
    rank_quantile_score,
    spearman_abs,
)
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
from .guardrails import (
    check_stop_go_gates,
    normalize_joint_pooled,
    recommend_sample_size,
    residualize_pooled_ols,
    subsample_equal_cells_per_donor,
    validate_zero_overlap,
)
from .pipeline import run_cohort_audit

__version__ = "0.2.0"
__all__ = [
    "validate_zero_overlap",
    "check_stop_go_gates",
    "residualize_pooled_ols",
    "subsample_equal_cells_per_donor",
    "normalize_joint_pooled",
    "recommend_sample_size",
    "gaussian_mi_and_2wd",
    "empirical_2wd_1d",
    "prejitter_xy",
    "ksg_mi_1d_prejittered",
    "donor_cluster_bootstrap_ci",
    "delete1_jackknife_ksg_ci",
    "donor_permutation_test",
    "bh_fdr",
    "fit_reml_lmm",
    "rank_quantile_score",
    "gsva_rank_score",
    "spearman_abs",
    "distance_correlation",
    "hsic_rbf",
    "pseudobulk_welch_test",
    "run_cohort_audit",
]
