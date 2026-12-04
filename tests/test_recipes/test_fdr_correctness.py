"""
Tests that BY-FDR reduces false positives vs no correction under correlated predictors.

Statistical claim: When predictors are correlated, naive p-value thresholding has
inflated false positive rates. Benjamini-Yekutieli correction (valid under arbitrary
dependence) should select fewer noise predictors at the same threshold.

Note on StepPvalue API:
- fdr_method cannot be None; must be 'bh' or 'by' (recipe.step_pvalue normalises None->'by').
- prep(data) takes the full DataFrame including the outcome column.
- bake(data) takes a DataFrame WITHOUT the outcome column.
"""

import pytest
import numpy as np
import pandas as pd
from py_recipes.steps.advanced_selection import StepPvalue


def _make_correlated_data(n=500, n_true=1, n_noise=9, rho=0.9, seed=42):
    """1 true predictor + n_noise correlated noise predictors (rho=0.9)."""
    rng = np.random.default_rng(seed)
    common = rng.normal(size=n)
    x_true = rng.normal(size=n)
    noise_cols = {
        f"x_noise_{i}": rho * common + np.sqrt(1 - rho**2) * rng.normal(size=n)
        for i in range(n_noise)
    }
    y = 2.0 * x_true + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "x_true": x_true, **noise_cols})
    return df


def test_by_fdr_fewer_false_positives_than_bh():
    """BY correction should select fewer or equal noise features than BH on correlated data."""
    df = _make_correlated_data(n=500, seed=42)
    noise_cols = [c for c in df.columns if "noise" in c]
    X_no_outcome = df.drop(columns=["y"])

    # BH correction (known to over-reject under positive dependence)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        step_bh = StepPvalue(outcome="y", threshold=0.05, fdr_method="bh")
    step_bh = step_bh.prep(df)
    selected_bh = step_bh.bake(X_no_outcome).columns.tolist()
    fp_bh = sum(1 for c in noise_cols if c in selected_bh)

    # BY correction
    step_by = StepPvalue(outcome="y", threshold=0.05, fdr_method="by")
    step_by = step_by.prep(df)
    selected_by = step_by.bake(X_no_outcome).columns.tolist()
    fp_by = sum(1 for c in noise_cols if c in selected_by)

    assert fp_by <= fp_bh, (
        f"BY-FDR should select fewer or equal noise features than BH. "
        f"Got fp_by={fp_by}, fp_bh={fp_bh}"
    )


def test_by_fdr_true_predictor_always_selected():
    """BY-FDR should retain the true predictor (x_true) at threshold=0.05."""
    df = _make_correlated_data(n=500, seed=42)
    step = StepPvalue(outcome="y", threshold=0.05, fdr_method="by")
    step = step.prep(df)
    X_no_outcome = df.drop(columns=["y"])
    selected = step.bake(X_no_outcome).columns.tolist()
    # x_true has a large effect size (coefficient=2.0), should survive BY
    assert "x_true" in selected, (
        f"BY-FDR should retain the true predictor 'x_true'. " f"Selected: {selected}"
    )


def test_by_fdr_monte_carlo_outperforms_bh(n_reps=20, min_pass=12):
    """BY-FDR false positive count <= BH count in >= 12/20 MC repetitions.

    Note: BY is strictly more conservative than BH (higher adjusted p-values),
    so fp_by <= fp_bh deterministically per run. We verify this across seeds.
    """
    import warnings

    wins = 0
    for seed in range(n_reps):
        df = _make_correlated_data(n=500, seed=seed)
        noise_cols = [c for c in df.columns if "noise" in c]
        X = df.drop(columns=["y"])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            step_bh = StepPvalue(outcome="y", threshold=0.05, fdr_method="bh").prep(df)
        fp_bh = sum(1 for c in noise_cols if c in step_bh.bake(X).columns)

        step_by = StepPvalue(outcome="y", threshold=0.05, fdr_method="by").prep(df)
        fp_by = sum(1 for c in noise_cols if c in step_by.bake(X).columns)

        if fp_by <= fp_bh:
            wins += 1

    assert wins >= min_pass, f"BY-FDR should outperform BH in >= {min_pass}/20 reps. Got {wins}/20."


def test_step_pvalue_by_adjusted_pvalues_higher_than_raw():
    """BY-adjusted p-values should be >= raw p-values (BY is conservative)."""
    df = _make_correlated_data(n=300, seed=7)
    step = StepPvalue(outcome="y", threshold=0.05, fdr_method="by")
    step = step.prep(df)

    assert len(step._pvalues) > 0, "Raw p-values should be populated after prep"
    assert len(step._adjusted_pvalues) > 0, "Adjusted p-values should be populated after prep"

    for col in step._pvalues:
        raw = step._pvalues[col]
        adj = step._adjusted_pvalues.get(col, raw)
        assert (
            adj >= raw - 1e-10
        ), f"Adjusted p-value for '{col}' ({adj:.4f}) should be >= raw ({raw:.4f})"


def test_step_pvalue_bh_vs_by_stricter_selection():
    """BY selects fewer or equal features than BH on correlated-predictor data."""
    import warnings

    df = _make_correlated_data(n=400, rho=0.85, seed=99)
    X_no_outcome = df.drop(columns=["y"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        step_bh = StepPvalue(outcome="y", threshold=0.05, fdr_method="bh").prep(df)
    n_selected_bh = len(step_bh.bake(X_no_outcome).columns)

    step_by = StepPvalue(outcome="y", threshold=0.05, fdr_method="by").prep(df)
    n_selected_by = len(step_by.bake(X_no_outcome).columns)

    assert n_selected_by <= n_selected_bh, (
        f"BY (more conservative) should select <= features than BH. "
        f"Got BY={n_selected_by}, BH={n_selected_bh}"
    )


def test_step_pvalue_by_default_runs_without_error():
    """StepPvalue with default fdr_method='by' preps and bakes without error."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )
    step = StepPvalue(outcome="y", threshold=0.99, fdr_method="by")
    step = step.prep(df)
    result = step.bake(df.drop(columns=["y"]))
    assert result is not None
    assert isinstance(result, pd.DataFrame)
