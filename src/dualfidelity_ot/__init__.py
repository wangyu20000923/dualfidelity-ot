"""dualfidelity_ot: Confounder-hardened dual-fidelity OT and information-theoretic decoding."""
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
from .guardrails import (
    check_stop_go_gates,
    normalize_joint_pooled,
    recommend_sample_size,
    residualize_pooled_ols,
    validate_zero_overlap,
)
from .pipeline import run_cohort_audit

__version__ = "0.1.0"
__all__ = [
    "validate_zero_overlap",
    "check_stop_go_gates",
    "residualize_pooled_ols",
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
    "gsva_rank_score",
    "pseudobulk_welch_test",
    "run_cohort_audit",
]
