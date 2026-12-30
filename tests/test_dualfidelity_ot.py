"""Unit test suite verifying all six statistical guardrails and REML LMM baseline."""
from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from dualfidelity_ot import (
    check_stop_go_gates,
    distance_correlation,
    donor_permutation_test,
    empirical_2wd_1d,
    fit_reml_lmm,
    hsic_rbf,
    normalize_joint_pooled,
    prejitter_xy,
    rank_quantile_score,
    residualize_pooled_ols,
    run_cohort_audit,
    spearman_abs,
    subsample_equal_cells_per_donor,
    validate_zero_overlap,
)


class TestDualFidelityGuardrails(unittest.TestCase):
    def test_zero_overlap_enforcement(self) -> None:
        validate_zero_overlap({"OK": (["TGFBR1", "SMAD2"], ["FN1", "VIM"])})
        with self.assertRaises(ValueError):
            validate_zero_overlap({"LEAK": (["STAT1", "JAK1"], ["stat1", "IRF1"])})

    def test_stop_go_gate_blocks_underpowered(self) -> None:
        df = pd.DataFrame({
            "condition": ["Ctrl"] * 40 + ["Case"] * 40,
            "donor_id": ["c1"] * 40 + ["d1"] * 40,
            "pathway": ["P1"] * 80,
            "input_x": np.ones(80),
            "output_y": np.ones(80),
        })
        res = check_stop_go_gates(df, ["Ctrl", "Case"], min_donors_per_group=3, min_cells_per_donor=30, min_cells_per_group=100)
        self.assertEqual(res["decision"], "STOP")
        self.assertGreaterEqual(len(res["failures"]), 2)

    def test_pooled_ols_orthogonality_and_mean_preservation(self) -> None:
        rng = np.random.default_rng(1)
        z = rng.normal(0.0, 1.0, size=(200, 2))
        x = 2.5 + 0.6 * z[:, 0] - 0.3 * z[:, 1] + rng.normal(0.0, 0.4, size=200)
        y = 1.1 + 0.8 * z[:, 0] + 0.2 * z[:, 1] + rng.normal(0.0, 0.4, size=200)
        xa, ya = residualize_pooled_ols(x, y, depth_covariates=z, cell_types=["A"] * 100 + ["B"] * 100)
        self.assertAlmostEqual(float(np.mean(xa)), float(np.mean(x)), places=10)
        self.assertAlmostEqual(float(np.mean(ya)), float(np.mean(y)), places=10)
        self.assertLess(abs(float(np.corrcoef(xa, z[:, 0])[0, 1])), 1e-9)
        self.assertLess(abs(float(np.corrcoef(ya, z[:, 1])[0, 1])), 1e-9)

    def test_joint_normalization_prevents_wd2_collapse(self) -> None:
        rng = np.random.default_rng(2)
        x = rng.normal(1.0, 0.2, size=200)
        y = rng.normal(2.5, 0.2, size=200)
        xn, yn = normalize_joint_pooled(x, y, method="joint_pooled_zscore")
        wd2, _ = empirical_2wd_1d(xn, yn)
        self.assertGreater(wd2, 1.0)

    def test_deterministic_fixed_jitter_order_invariance(self) -> None:
        x = np.linspace(0.0, 1.0, 50)
        y = np.linspace(1.0, 0.0, 50)
        a1, b1 = prejitter_xy(x, y, 1e-10, 42, 0, "S1", "P1", "D1")
        a2, b2 = prejitter_xy(x, y, 1e-10, 42, 0, "S1", "P1", "D1")
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(b1, b2)

    def test_exact_permutation_floor_never_violated(self) -> None:
        rng = np.random.default_rng(3)
        dmap = {f"d{i}": (rng.normal(0, 1, 25), rng.normal(0, 1, 25)) for i in range(5)}
        jmap = {k: prejitter_xy(v[0], v[1], 1e-10, 42, 0, k) for k, v in dmap.items()}
        pvals, n_eff, mode = donor_permutation_test(
            dmap, jmap, ["d0", "d1", "d2"], ["d3", "d4"],
            {"INF_ksg": 0.5, "WD2_emp": 0.5}, exact_max_comb=1000,
        )
        self.assertEqual(mode, "exact")
        self.assertEqual(n_eff, math.comb(5, 2))
        for pv in pvals.values():
            self.assertTrue(pv == 0.0 or pv >= 1.0 / n_eff - 1e-12)

    def test_reml_lmm_matches_balanced_pseudobulk_and_e2e_audit(self) -> None:
        rng = np.random.default_rng(7)
        n_g, m = 12, 20
        groups = np.repeat(np.arange(n_g), m)
        cond = (groups >= n_g // 2).astype(np.float64)
        re = rng.normal(0.0, 0.5, size=n_g)[groups]
        y = 1.0 + 0.6 * cond + re + rng.normal(0.0, 0.8, size=n_g * m)
        _, _, p_lmm = fit_reml_lmm(y, np.column_stack([np.ones_like(cond), cond]), groups)
        dm = np.array([y[groups == g].mean() for g in range(n_g)])
        _, p_pb = ttest_ind(dm[n_g // 2:], dm[:n_g // 2], equal_var=True)
        self.assertLess(abs(p_lmm - p_pb), 1e-4)

        df = pd.DataFrame({
            "condition": np.where(cond == 1, "Disease", "Ctrl"),
            "donor_id": [f"d{g}" for g in groups],
            "cell_type": ["Club"] * (n_g * m),
            "pathway": ["TGFb_EMT"] * (n_g * m),
            "input_x": rng.normal(1.0, 0.5, size=n_g * m),
            "output_y": y,
            "log_nUMI": rng.normal(8.5, 0.5, size=n_g * m),
            "log_nGene": rng.normal(7.5, 0.4, size=n_g * m),
        })
        out = run_cohort_audit(
            df,
            {"Club_DepthResid": {"cell_types": ["Club"], "min_cells_per_donor": 10, "residualize_depth": True, "residualize_celltype": False}},
            "Ctrl", "Disease", ["TGFb_EMT"], n_perm=50, n_boot=50, exact_max_comb=50, seed=42,
        )
        self.assertEqual(len(out["comparisons"]), 4)
        self.assertEqual(len(out["baselines"]), 6)

    def test_quadratic_pooled_ols_removes_nonlinear_depth(self) -> None:
        rng = np.random.default_rng(11)
        z = rng.normal(0.0, 1.0, size=(300, 2))
        x = 1.0 + 0.5 * z[:, 0] + 0.6 * (z[:, 0] ** 2) + rng.normal(0.0, 0.25, size=300)
        y = 0.5 + 0.4 * z[:, 1] + 0.6 * (z[:, 0] ** 2) + rng.normal(0.0, 0.25, size=300)
        xl, yl = residualize_pooled_ols(x, y, depth_covariates=z, poly_degree=1)
        xq, yq = residualize_pooled_ols(x, y, depth_covariates=z, poly_degree=2)
        self.assertGreater(abs(float(np.corrcoef(xl, yl)[0, 1])), 0.5)
        self.assertLess(abs(float(np.corrcoef(xq, yq)[0, 1])), 0.15)
        self.assertAlmostEqual(float(np.mean(xq)), float(np.mean(x)), places=10)

    def test_nonlinear_baselines_detect_quadratic_and_subsample_equal(self) -> None:
        rng = np.random.default_rng(19)
        u = rng.normal(0.0, 1.0, size=200)
        v_quad = u ** 2 - 1.0 + rng.normal(0.0, 0.25, size=200)
        v_ind = rng.normal(0.0, 1.0, size=200)
        self.assertGreater(distance_correlation(u, v_quad), distance_correlation(u, v_ind) + 0.2)
        self.assertGreater(hsic_rbf(u, v_quad), hsic_rbf(u, v_ind) * 3.0)
        self.assertLess(spearman_abs(u, v_quad), 0.2)
        rq = rank_quantile_score(rng.normal(0.0, 1.0, size=(100, 4)))
        self.assertAlmostEqual(float(np.mean(rq)), 0.0, places=2)
        df = pd.DataFrame({
            "donor_id": ["a"] * 50 + ["b"] * 20 + ["c"] * 5,
            "val": np.arange(75),
        })
        sub = subsample_equal_cells_per_donor(df, cells_per_donor=15, seed=7)
        self.assertEqual(sub.groupby("donor_id")["val"].count().to_dict(), {"a": 15, "b": 15})


if __name__ == "__main__":
    unittest.main()
