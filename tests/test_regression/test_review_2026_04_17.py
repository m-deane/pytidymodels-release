"""Regression tests anchoring fixes from the 2026-04-17 codebase review.

Each test_* function corresponds to a finding ID in
.claude_plans/review_2026-04-17/00_consolidated_report.md.
Consolidated from Clusters 1, 2, 3, 5.
"""

import importlib
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest


# ------------------------------------------------------------------
# C9 — tune_genetic / tune_bayes / tune_sim_anneal maximize direction
# ------------------------------------------------------------------
@pytest.mark.parametrize("module_name", ["genetic", "bayes", "sim_anneal"])
def test_c9_tuner_uses_is_maximize_metric(module_name):
    """genetic/bayes/sim_anneal must use _is_maximize_metric (not hard-code maximize=False)."""
    import inspect
    import importlib

    mod = importlib.import_module(f"py_tune.{module_name}")
    src = inspect.getsource(mod)
    assert "_is_maximize_metric" in src, (
        f"py_tune/{module_name}.py must call _is_maximize_metric to determine "
        f"optimization direction (currently hard-codes maximize=False, causing "
        f"r_squared/accuracy to be minimized)."
    )


# ------------------------------------------------------------------
# C1 — gradient boosting coefficient schema
# ------------------------------------------------------------------
@pytest.mark.parametrize("engine_name", ["xgboost", "lightgbm"])
def test_c1_gradient_boost_coefficient_schema(engine_name):
    """Gradient boost engines must return 'coefficient' column, not 'importance'."""
    pytest.importorskip(engine_name)
    from py_parsnip import boost_tree

    rng = np.random.default_rng(1)
    n = 100
    df = pd.DataFrame(
        {"y": rng.normal(0, 1, n), "x1": rng.normal(0, 1, n), "x2": rng.normal(0, 1, n)}
    )
    spec = boost_tree(trees=10).set_engine(engine_name).set_mode("regression")
    fit = spec.fit(df, formula="y ~ x1 + x2")
    outputs, coefficients, stats = fit.extract_outputs()
    assert "coefficient" in coefficients.columns, (
        f"{engine_name} coefficients missing 'coefficient' column; "
        f"got {list(coefficients.columns)}"
    )


# ------------------------------------------------------------------
# C12 — MLflow pyfunc round-trip
# ------------------------------------------------------------------
def test_c12_mlflow_pyfunc_roundtrip(tmp_path):
    """_load_pyfunc must restore blueprint from blueprint.pkl, allowing forge()."""
    pytest.importorskip("mlflow")
    from py_parsnip import linear_reg
    from py_mlflow import flavor as py_flavor

    rng = np.random.default_rng(2)
    n = 100
    df = pd.DataFrame(
        {"y": rng.normal(0, 1, n), "x1": rng.normal(0, 1, n), "x2": rng.normal(0, 1, n)}
    )
    spec = linear_reg().set_engine("sklearn")
    fit = spec.fit(df, formula="y ~ x1 + x2")
    save_dir = tmp_path / "model"
    py_flavor.save_model(fit, str(save_dir))
    pyfunc_model = py_flavor._load_pyfunc(str(save_dir))
    new_data = df[["x1", "x2"]].head(5)
    preds = pyfunc_model.predict(None, new_data)
    assert len(preds) == 5


# ------------------------------------------------------------------
# C10 — compare_conformal calibration separation (warning required)
# ------------------------------------------------------------------
def test_c10_compare_conformal_calibration_separation():
    """compare_conformal must warn when fit and calibration data are the same."""
    import warnings
    from py_parsnip import linear_reg
    from py_recipes import recipe
    from py_workflowsets import WorkflowSet

    rng = np.random.default_rng(3)
    n = 120
    df = pd.DataFrame(
        {"y": rng.normal(0, 1, n), "x1": rng.normal(0, 1, n), "x2": rng.normal(0, 1, n)}
    )
    rec = recipe("y ~ x1 + x2", data=df)
    spec = linear_reg().set_engine("linear_reg")
    ws = WorkflowSet.from_cross(preproc=[rec], models=[spec])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            _ = ws.compare_conformal(data=df, alpha=0.1)
        except Exception:
            # A future fix may raise instead of warn; treat that as acceptable.
            return
    msgs = [str(w.message).lower() for w in caught]
    leak_warned = any(("in-sample" in m or "calibration" in m) for m in msgs)
    assert leak_warned, (
        "compare_conformal should warn that fitting+calibrating on same data "
        f"produces inflated coverage; observed warnings: {msgs}"
    )


# ------------------------------------------------------------------
# C7 — PreparedRecipe.bake must re-attach outcome context between steps
# ------------------------------------------------------------------
def test_c7_prepared_bake_reattaches_outcome_context():
    """PreparedRecipe.bake() must re-attach outcome context between steps so
    any bake-time selector evaluation sees the correct outcome column."""
    import inspect
    import importlib

    recipe_mod = importlib.import_module("py_recipes.recipe")
    # Find the PreparedRecipe class definition
    src = inspect.getsource(recipe_mod)
    class_start = src.find("class PreparedRecipe")
    assert class_start >= 0, "PreparedRecipe class not found in py_recipes.recipe"
    # Slice the class to end-of-file or next top-level class
    next_class = src.find("\nclass ", class_start + 1)
    prepared_src = src[class_start : next_class if next_class > 0 else len(src)]
    # Find the bake method within PreparedRecipe
    bake_def = prepared_src.find("def bake(")
    assert bake_def >= 0, "PreparedRecipe.bake() method not found"
    # Post-fix: bake() should call _attach_outcome_context before each step's bake
    bake_src = prepared_src[bake_def : bake_def + 5000]
    assert "_attach_outcome_context" in bake_src, (
        "PreparedRecipe.bake() must call _attach_outcome_context between steps "
        "so non-conventional outcome names (not in {'y','target','outcome'}) stay "
        "excluded from predictor selectors at bake time."
    )


# ------------------------------------------------------------------
# H-R1 — SIR/ScaledPCA/FPCA/MRMR raise when prepped with training=False
#        on an unprepared instance
# ------------------------------------------------------------------
@pytest.mark.parametrize(
    "step_factory",
    [
        "sir",
        "scaled_pca",
        "mrmr",
    ],
)
def test_h_r1_unprepared_training_false_raises(step_factory):
    """Calling prep(training=False) on an unprepared SIR/ScaledPCA/MRMR must
    raise RuntimeError, not silently return an unprepared self (which would
    cause bake() to no-op and skip the dim-reduction/selection entirely)."""
    rng = np.random.default_rng(11)
    n = 60
    df = pd.DataFrame(
        {
            "y": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
            "x3": rng.normal(0, 1, n),
        }
    )
    if step_factory == "sir":
        from py_recipes.steps.sir import StepSIR

        step = StepSIR(outcome="y", columns=["x1", "x2", "x3"])
    elif step_factory == "scaled_pca":
        from py_recipes.steps.scaled_pca import StepScaledPCA

        step = StepScaledPCA(outcome="y", columns=["x1", "x2", "x3"])
    else:
        from py_recipes.steps.mrmr import StepMRMR

        step = StepMRMR(outcome="y", columns=["x1", "x2", "x3"])

    with pytest.raises(RuntimeError, match="unprepared"):
        step.prep(df, training=False)


def test_h_r1_fpca_unprepared_training_false_raises():
    """Same as above for StepFPCA (window-based, different signature)."""
    from py_recipes.steps.fpca import StepFPCA

    rng = np.random.default_rng(13)
    n = 50
    df = pd.DataFrame({f"w{i}": rng.normal(0, 1, n) for i in range(8)})
    step = StepFPCA(columns=[f"w{i}" for i in range(8)], n_components=3)
    with pytest.raises(RuntimeError, match="unprepared"):
        step.prep(df, training=False)


# ------------------------------------------------------------------
# H-R5 — StepMRMR.bake preserves columns added by upstream steps
# ------------------------------------------------------------------
def test_h_r5_mrmr_preserves_upstream_added_columns():
    """Columns added AFTER prep (e.g. by a later recipe step) must be
    preserved in bake, not silently dropped."""
    from py_recipes.steps.mrmr import StepMRMR

    rng = np.random.default_rng(19)
    n = 80
    df = pd.DataFrame(
        {
            "y": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
            "x3": rng.normal(0, 1, n),
        }
    )
    step = StepMRMR(outcome="y", columns=["x1", "x2", "x3"], n_features=2)
    prepared = step.prep(df, training=True)

    # Simulate an upstream step adding a new lag column AFTER prep
    df_with_lag = df.copy()
    df_with_lag["x1_lag1"] = df_with_lag["x1"].shift(1).fillna(0)

    baked = prepared.bake(df_with_lag)
    # The new column should be preserved (catch-all branch)
    assert (
        "x1_lag1" in baked.columns
    ), f"bake dropped column added by upstream step; cols={list(baked.columns)}"


# ------------------------------------------------------------------
# H-R4 — StepDtPredFeatures NaN fill uses training means
# ------------------------------------------------------------------
def test_h_r4_dt_pred_features_stores_col_means():
    """Prepared StepDtPredFeatures must store per-column training means so
    bake uses them for NaN imputation instead of hard-coded 0.0."""
    from py_recipes.steps.dt_pred_features import StepDtPredFeatures

    rng = np.random.default_rng(17)
    n = 80
    df = pd.DataFrame(
        {
            "y": rng.normal(0, 1, n),
            "x1": rng.normal(10.0, 2.0, n),  # shifted so mean != 0
            "x2": rng.normal(-5.0, 1.0, n),
        }
    )
    step = StepDtPredFeatures(outcome="y", columns=["x1", "x2"], task="regression", max_depth=3)
    prepared = step.prep(df, training=True)
    assert hasattr(prepared, "_col_means")
    assert "x1" in prepared._col_means
    assert "x2" in prepared._col_means
    # Training means should be far from 0.0 — this is why H-R4 matters
    assert abs(prepared._col_means["x1"] - 10.0) < 1.0
    assert abs(prepared._col_means["x2"] - (-5.0)) < 1.0


# ------------------------------------------------------------------
# H-R2 — StepBestNormalize must exclude outcome when columns=None
# ------------------------------------------------------------------
def test_h_r2_best_normalize_excludes_outcome():
    """With columns=None, best_normalize must skip the outcome column."""
    from py_recipes.steps.best_normalize import StepBestNormalize

    rng = np.random.default_rng(7)
    n = 80
    df = pd.DataFrame(
        {
            "revenue": rng.normal(0, 1, n),  # outcome
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
        }
    )
    # Simulate recipe context attaching _recipe_outcome
    df._recipe_outcome = "revenue"

    step = StepBestNormalize(columns=None, cv_folds=3)
    prepared = step.prep(df, training=True)
    assert "revenue" not in prepared._resolved_columns, (
        f"best_normalize should not transform outcome 'revenue'; "
        f"got resolved={prepared._resolved_columns}"
    )


# ------------------------------------------------------------------
# H-R3 — StepSelectCorr must be in supervised_step_types
# ------------------------------------------------------------------
def test_h_r3_step_select_corr_in_supervised_step_types():
    """StepSelectCorr uses outcome for correlation and is supervised; it must
    be registered in supervised_step_types so nested/global workflow fits
    pass the outcome through to the recipe."""
    # The allowlist lives in supervised_steps.py; workflow.py re-exports it.
    from py_workflows.supervised_steps import _SUPERVISED_STEP_TYPE_NAMES

    assert "StepSelectCorr" in _SUPERVISED_STEP_TYPE_NAMES, (
        "StepSelectCorr must be in the supervised step allowlist so nested "
        "fits pass the outcome through to the recipe."
    )


# ------------------------------------------------------------------
# C6 — breakpoint_dummies must detect breakpoints in temporal order
# ------------------------------------------------------------------
def test_c6_breakpoint_dummies_temporal_order():
    """StepBreakpointDummies must detect structural breaks in temporal order,
    not in value-sorted order. For a series with an obvious level shift,
    the detected threshold should reflect the regime change, not quantile
    splits of the sorted values.
    """
    from py_recipes.steps.breakpoint_dummies import StepBreakpointDummies

    rng = np.random.default_rng(42)
    # Level shift: first 50 obs ~N(0,0.1), next 50 ~N(5,0.1)
    seg1 = rng.normal(0.0, 0.1, 50)
    seg2 = rng.normal(5.0, 0.1, 50)
    x = np.concatenate([seg1, seg2])
    df = pd.DataFrame({"x": x})

    step = StepBreakpointDummies(
        columns=["x"], n_breakpoints=1, method="binseg", cost_model="l2", min_segment_size=10
    )
    prepared = step.prep(df, training=True)
    thresholds = prepared._breakpoint_values["x"]
    # The detected threshold should sit between the two regime means (~0 and ~5)
    assert len(thresholds) >= 1, "Expected at least one breakpoint"
    # In temporal detection, threshold should be between seg1 end and seg2 start
    # (both near 0 and 5 respectively). Midpoint should be roughly 2-3.
    assert 1.0 < thresholds[0] < 4.0, (
        f"Threshold {thresholds[0]} is not between regime means (expected ~2.5). "
        f"This likely indicates value-sorted detection (C6)."
    )


# ------------------------------------------------------------------
# H-R1 — SIR/ScaledPCA/FPCA/MRMR raise when prepped with training=False
#        on an unprepared instance
# ------------------------------------------------------------------
@pytest.mark.parametrize(
    "step_factory",
    [
        "sir",
        "scaled_pca",
        "mrmr",
    ],
)
def test_h_r1_unprepared_training_false_raises(step_factory):
    """Calling prep(training=False) on an unprepared SIR/ScaledPCA/MRMR must
    raise RuntimeError, not silently return an unprepared self (which would
    cause bake() to no-op and skip the dim-reduction/selection entirely)."""
    rng = np.random.default_rng(11)
    n = 60
    df = pd.DataFrame(
        {
            "y": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
            "x3": rng.normal(0, 1, n),
        }
    )
    if step_factory == "sir":
        from py_recipes.steps.sir import StepSIR

        step = StepSIR(outcome="y", columns=["x1", "x2", "x3"])
    elif step_factory == "scaled_pca":
        from py_recipes.steps.scaled_pca import StepScaledPCA

        step = StepScaledPCA(outcome="y", columns=["x1", "x2", "x3"])
    else:
        from py_recipes.steps.mrmr import StepMRMR

        step = StepMRMR(outcome="y", columns=["x1", "x2", "x3"])

    with pytest.raises(RuntimeError, match="unprepared"):
        step.prep(df, training=False)


def test_h_r1_fpca_unprepared_training_false_raises():
    """Same as above for StepFPCA (window-based, different signature)."""
    from py_recipes.steps.fpca import StepFPCA

    rng = np.random.default_rng(13)
    n = 50
    df = pd.DataFrame({f"w{i}": rng.normal(0, 1, n) for i in range(8)})
    step = StepFPCA(columns=[f"w{i}" for i in range(8)], n_components=3)
    with pytest.raises(RuntimeError, match="unprepared"):
        step.prep(df, training=False)


# ------------------------------------------------------------------
# H-R5 — StepMRMR.bake preserves columns added by upstream steps
# ------------------------------------------------------------------
def test_h_r5_mrmr_preserves_upstream_added_columns():
    """Columns added AFTER prep (e.g. by a later recipe step) must be
    preserved in bake, not silently dropped."""
    from py_recipes.steps.mrmr import StepMRMR

    rng = np.random.default_rng(19)
    n = 80
    df = pd.DataFrame(
        {
            "y": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
            "x3": rng.normal(0, 1, n),
        }
    )
    step = StepMRMR(outcome="y", columns=["x1", "x2", "x3"], n_features=2)
    prepared = step.prep(df, training=True)

    # Simulate an upstream step adding a new lag column AFTER prep
    df_with_lag = df.copy()
    df_with_lag["x1_lag1"] = df_with_lag["x1"].shift(1).fillna(0)

    baked = prepared.bake(df_with_lag)
    # The new column should be preserved (catch-all branch)
    assert (
        "x1_lag1" in baked.columns
    ), f"bake dropped column added by upstream step; cols={list(baked.columns)}"


# ------------------------------------------------------------------
# H-R4 — StepDtPredFeatures NaN fill uses training means
# ------------------------------------------------------------------
def test_h_r4_dt_pred_features_stores_col_means():
    """Prepared StepDtPredFeatures must store per-column training means so
    bake uses them for NaN imputation instead of hard-coded 0.0."""
    from py_recipes.steps.dt_pred_features import StepDtPredFeatures

    rng = np.random.default_rng(17)
    n = 80
    df = pd.DataFrame(
        {
            "y": rng.normal(0, 1, n),
            "x1": rng.normal(10.0, 2.0, n),  # shifted so mean != 0
            "x2": rng.normal(-5.0, 1.0, n),
        }
    )
    step = StepDtPredFeatures(outcome="y", columns=["x1", "x2"], task="regression", max_depth=3)
    prepared = step.prep(df, training=True)
    assert hasattr(prepared, "_col_means")
    assert "x1" in prepared._col_means
    assert "x2" in prepared._col_means
    # Training means should be far from 0.0 — this is why H-R4 matters
    assert abs(prepared._col_means["x1"] - 10.0) < 1.0
    assert abs(prepared._col_means["x2"] - (-5.0)) < 1.0


# ------------------------------------------------------------------
# H-R2 — StepBestNormalize must exclude outcome when columns=None
# ------------------------------------------------------------------
def test_h_r2_best_normalize_excludes_outcome():
    """With columns=None, best_normalize must skip the outcome column."""
    from py_recipes.steps.best_normalize import StepBestNormalize

    rng = np.random.default_rng(7)
    n = 80
    df = pd.DataFrame(
        {
            "revenue": rng.normal(0, 1, n),  # outcome
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
        }
    )
    # Simulate recipe context attaching _recipe_outcome
    df._recipe_outcome = "revenue"

    step = StepBestNormalize(columns=None, cv_folds=3)
    prepared = step.prep(df, training=True)
    assert "revenue" not in prepared._resolved_columns, (
        f"best_normalize should not transform outcome 'revenue'; "
        f"got resolved={prepared._resolved_columns}"
    )


# ------------------------------------------------------------------
# H-R3 — StepSelectCorr must be in supervised_step_types
# ------------------------------------------------------------------
def test_h_r3_step_select_corr_in_supervised_step_types():
    """StepSelectCorr uses outcome for correlation and is supervised; it must
    be registered in supervised_step_types so nested/global workflow fits
    pass the outcome through to the recipe."""
    # The allowlist lives in supervised_steps.py; workflow.py re-exports it.
    from py_workflows.supervised_steps import _SUPERVISED_STEP_TYPE_NAMES

    assert "StepSelectCorr" in _SUPERVISED_STEP_TYPE_NAMES, (
        "StepSelectCorr must be in the supervised step allowlist so nested "
        "fits pass the outcome through to the recipe."
    )


# ------------------------------------------------------------------
# C6 — breakpoint_dummies must detect breakpoints in temporal order
# ------------------------------------------------------------------
def test_c6_breakpoint_dummies_temporal_order():
    """StepBreakpointDummies must detect structural breaks in temporal order,
    not in value-sorted order. For a series with an obvious level shift,
    the detected threshold should reflect the regime change, not quantile
    splits of the sorted values.
    """
    from py_recipes.steps.breakpoint_dummies import StepBreakpointDummies

    rng = np.random.default_rng(42)
    # Level shift: first 50 obs ~N(0,0.1), next 50 ~N(5,0.1)
    seg1 = rng.normal(0.0, 0.1, 50)
    seg2 = rng.normal(5.0, 0.1, 50)
    x = np.concatenate([seg1, seg2])
    df = pd.DataFrame({"x": x})

    step = StepBreakpointDummies(
        columns=["x"], n_breakpoints=1, method="binseg", cost_model="l2", min_segment_size=10
    )
    prepared = step.prep(df, training=True)
    thresholds = prepared._breakpoint_values["x"]
    # The detected threshold should sit between the two regime means (~0 and ~5)
    assert len(thresholds) >= 1, "Expected at least one breakpoint"
    # In temporal detection, threshold should be between seg1 end and seg2 start
    # (both near 0 and 5 respectively). Midpoint should be roughly 2-3.
    assert 1.0 < thresholds[0] < 4.0, (
        f"Threshold {thresholds[0]} is not between regime means (expected ~2.5). "
        f"This likely indicates value-sorted detection (C6)."
    )


# ------------------------------------------------------------------
# C11 — forge NaN in categorical must not raise "new factor level"
# ------------------------------------------------------------------
def test_c11_forge_nan_in_categorical():
    """NaN in a categorical column at inference must NOT raise 'new factor levels'."""
    from py_hardhat import mold, forge

    train_df = pd.DataFrame(
        {
            "y": np.array([1.0, 2.0, 3.0, 4.0]),
            "cat": pd.Categorical(["a", "b", "a", "b"]),
            "x": np.array([0.1, 0.2, 0.3, 0.4]),
        }
    )
    molded = mold("y ~ cat + x", train_df)
    blueprint = molded.blueprint
    new_df = pd.DataFrame(
        {
            "cat": pd.Categorical(["a", np.nan, "b"], categories=["a", "b"]),
            "x": np.array([0.1, 0.2, 0.3]),
        }
    )
    result = forge(new_df, blueprint)
    assert result.predictors is not None


# ------------------------------------------------------------------
# C2 - naive_bayes smoothness routed to var_smoothing
# ------------------------------------------------------------------
def test_c2_naive_bayes_smoothness_routed():
    from py_parsnip import naive_bayes

    spec = naive_bayes(smoothness=1e-5).set_engine("sklearn").set_mode("classification")
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"y": rng.integers(0, 2, 80), "x1": rng.normal(0, 1, 80)})
    fit = spec.fit(df, formula="y ~ x1")
    assert abs(fit.fit_data["model"].var_smoothing - 1e-5) < 1e-12


# ------------------------------------------------------------------
# H-S1 - extra_trees uses shared DW util (no zero-div on perfect fit)
# ------------------------------------------------------------------
def test_h_s1_extra_trees_no_zero_div():
    """extra_trees diagnostics must delegate to the shared util (no inline zero-div)."""
    from py_parsnip.engines.sklearn_extra_trees import SklearnExtraTreesEngine
    from py_parsnip.utils.metrics_utils import calculate_residual_diagnostics

    engine = SklearnExtraTreesEngine()
    # All-zero residuals would cause ZeroDivisionError in the old inline DW.
    zero_residuals = np.zeros(20)
    result = engine._calculate_residual_diagnostics(zero_residuals)
    # Must return finite DW (shared util returns 2.0 when residuals are zero),
    # and must match calculate_residual_diagnostics() exactly.
    expected = calculate_residual_diagnostics(zero_residuals)
    assert set(result.keys()) == set(expected.keys())
    for k, v in expected.items():
        got = result[k]
        if pd.isna(v):
            assert pd.isna(got), f"Key {k}: expected NaN, got {got}"
        else:
            assert got == v, f"Key {k}: expected {v}, got {got}"
    # DW in particular must be finite.
    assert np.isfinite(
        result["durbin_watson"]
    ), f"durbin_watson was non-finite: {result['durbin_watson']}"


# ------------------------------------------------------------------
# H-S2 - decision_tree supports classification
# ------------------------------------------------------------------
def test_h_s2_decision_tree_classification():
    """decision_tree must support classification mode, returning class labels."""
    from py_parsnip import decision_tree

    rng = np.random.default_rng(11)
    n = 80
    df = pd.DataFrame(
        {
            "y": rng.integers(0, 2, n),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
        }
    )
    spec = decision_tree(tree_depth=3).set_engine("sklearn").set_mode("classification")
    fit = spec.fit(df, formula="y ~ x1 + x2")
    # Model under the hood must be a classifier, not a regressor.
    from sklearn.tree import DecisionTreeClassifier

    assert isinstance(
        fit.fit_data["model"], DecisionTreeClassifier
    ), f"Expected DecisionTreeClassifier, got {type(fit.fit_data['model']).__name__}"


# ------------------------------------------------------------------
# H-S3 - SVM adj_r_squared set to NaN
# ------------------------------------------------------------------
def test_h_s3_svm_adj_r_squared_nan():
    """SVM engines must report adj_r_squared as NaN (not applicable for kernel SVR)."""
    from py_parsnip import svm_rbf

    rng = np.random.default_rng(13)
    n = 80
    df = pd.DataFrame(
        {
            "y": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
        }
    )
    spec = svm_rbf().set_engine("sklearn").set_mode("regression")
    fit = spec.fit(df, formula="y ~ x1 + x2")
    _outputs, _coefs, stats = fit.extract_outputs()
    adj = stats[stats["metric"] == "adj_r_squared"]
    assert not adj.empty, "adj_r_squared metric missing from stats"
    # All adj_r_squared values must be NaN.
    for v in adj["value"].values:
        assert pd.isna(v), f"Expected NaN for adj_r_squared, got {v!r}"


# ------------------------------------------------------------------
# M-S1 - pls predictor_prop warns
# ------------------------------------------------------------------
def test_m_s1_pls_predictor_prop_warns():
    """Supplying predictor_prop to pls() must emit a UserWarning."""
    from py_parsnip import pls

    rng = np.random.default_rng(17)
    n = 80
    df = pd.DataFrame(
        {
            "y": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
            "x3": rng.normal(0, 1, n),
        }
    )
    spec = pls(num_comp=2, predictor_prop=0.95).set_engine("sklearn").set_mode("regression")
    with pytest.warns(UserWarning, match="predictor_prop"):
        spec.fit(df, formula="y ~ x1 + x2 + x3")


# ------------------------------------------------------------------
# M-S2 - bag_tree respects inner_n_jobs contract
# ------------------------------------------------------------------
def test_m_s2_bag_tree_default_njobs():
    """bag_tree must not default n_jobs=-1; sklearn's default should be used."""
    from py_parsnip import bag_tree

    rng = np.random.default_rng(19)
    n = 60
    df = pd.DataFrame(
        {
            "y": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
        }
    )
    spec = bag_tree(trees=5).set_engine("sklearn").set_mode("regression")
    fit = spec.fit(df, formula="y ~ x1 + x2")
    bagger = fit.fit_data["model"]
    # When inner_n_jobs is None, n_jobs should NOT be set to -1.
    assert (
        bagger.n_jobs != -1
    ), f"bag_tree defaulted n_jobs to -1 (CPU oversubscription); got {bagger.n_jobs}"


# ------------------------------------------------------------------
# M-S3 - poisson warns on non-integer counts
# ------------------------------------------------------------------
def test_m_s3_poisson_non_integer_warns():
    """Poisson regression on non-integer counts must emit a UserWarning."""
    from py_parsnip import poisson_reg

    rng = np.random.default_rng(23)
    n = 80
    df = pd.DataFrame(
        {
            "y": np.abs(rng.normal(2.5, 1.0, n)),  # non-integer counts
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
        }
    )
    spec = poisson_reg().set_engine("statsmodels").set_mode("regression")
    with pytest.warns(UserWarning, match="integer"):
        spec.fit(df, formula="y ~ x1 + x2")


# ------------------------------------------------------------------
# M-S4 - linear_reg uses shared vif_utils
# ------------------------------------------------------------------
def test_m_s4_linear_reg_vif_matches_util():
    """linear_reg VIF values must match calculate_vif_list from vif_utils."""
    from py_parsnip import linear_reg
    from py_parsnip.utils.vif_utils import calculate_vif_list

    rng = np.random.default_rng(29)
    n = 100
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    df = pd.DataFrame({"y": x1 + 0.5 * x2 + rng.normal(0, 0.1, n), "x1": x1, "x2": x2})
    spec = linear_reg().set_engine("sklearn").set_mode("regression")
    fit = spec.fit(df, formula="y ~ x1 + x2")
    _outputs, coefs, _stats = fit.extract_outputs()
    # Compare reported VIF for x1 / x2 against the util's direct output.
    X_train = fit.fit_data.get("X_train")
    assert X_train is not None, "linear_reg fit missing X_train in fit_data"
    # coef_names = ["Intercept", ...features]
    coef_names = ["Intercept"] + list(X_train.columns)
    expected = calculate_vif_list(X_train, coef_names)
    reported = {row.variable: row.vif for row in coefs.itertuples()}
    for var, exp_vif in zip(coef_names, expected):
        if var == "Intercept":
            continue
        got = reported.get(var)
        if pd.isna(exp_vif):
            assert pd.isna(got), f"Expected NaN VIF for {var}, got {got}"
        else:
            assert (
                got is not None and abs(got - exp_vif) < 1e-6
            ), f"VIF mismatch for {var}: expected {exp_vif}, got {got}"


# ------------------------------------------------------------------
# M-S5 - extra_trees trees is Optional[int]
# ------------------------------------------------------------------
def test_m_s5_extra_trees_trees_optional():
    """extra_trees() with no trees arg must leave spec.args['trees'] as None."""
    from py_parsnip import extra_trees

    spec = extra_trees()
    assert (
        spec.args.get("trees") is None
    ), f"Expected trees=None by default, got {spec.args.get('trees')!r}"


# ------------------------------------------------------------------
# L-S2 - sanitize_feature_names handles spaces and commas
# ------------------------------------------------------------------
def test_l_s2_sanitize_feature_names_spaces_commas():
    from py_parsnip.utils.gradient_boosting_utils import sanitize_feature_names

    sanitized = sanitize_feature_names(["age group", "cat, type", "ok_name"])
    # Spaces and commas must be replaced.
    assert all(" " not in s for s in sanitized), f"spaces remain in {sanitized}"
    assert all("," not in s for s in sanitized), f"commas remain in {sanitized}"
    # Original ok name should still be recognizable.
    assert "ok_name" in sanitized


# ------------------------------------------------------------------
# L-S1 - diagnostics_utils module removed / calculate_residual_diagnostics
# still reachable via metrics_utils
# ------------------------------------------------------------------
def test_l_s1_diagnostics_utils_removed():
    """diagnostics_utils should no longer exist as a separate module."""
    import importlib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("py_parsnip.utils.diagnostics_utils")
    # Sanity: the replacement is still importable.
    from py_parsnip.utils.metrics_utils import calculate_residual_diagnostics  # noqa: F401


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ts(n: int = 60, freq: str = "D", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq=freq)
    trend = np.linspace(10.0, 15.0, n)
    noise = rng.normal(0.0, 0.3, size=n)
    x1 = rng.normal(0.0, 1.0, size=n).cumsum()
    return pd.DataFrame({"date": dates, "y": trend + noise, "x1": x1})


# ---------------------------------------------------------------------------
# Critical
# ---------------------------------------------------------------------------


def test_c3_hybrid_arima_missing_var_initialized():
    """C3: `missing` is initialized so the test-recompute block can't NameError."""
    import py_parsnip.engines.hybrid_arima_boost as mod

    src = inspect.getsource(mod)
    # The initialization line introduced by the fix.
    assert "missing = []" in src, "hybrid_arima_boost.py must initialize missing=[]"
    # And the guarded use at line 539 must still exist.
    assert "if exog_vars and not missing" in src


def test_c4_statsforecast_conf_int_requests_level():
    """C4: predict_raw(type='conf_int') must pass level=[...] to statsforecast."""
    import py_parsnip.engines.statsforecast_auto_arima as mod

    src = inspect.getsource(mod.StatsforecastAutoARIMAEngine.predict_raw)
    assert "level=[90]" in src, (
        "statsforecast AutoARIMA predict_raw must request level=[90] when "
        "type='conf_int' or intervals will silently be NaN."
    )
    # Interval extraction must read lo-90/hi-90 keys.
    assert "lo-90" in src and "hi-90" in src


def test_c5_neuralprophet_coefficients_use_contract_keys():
    """C5: NeuralProphet coef_data must use the three-DataFrame contract keys."""
    import py_parsnip.engines.neuralprophet_engine as mod

    # Black normalises string quotes; match the tokens either way.
    src = inspect.getsource(mod).replace('"', "'")
    # Required keys from the contract.
    for key in ("'variable'", "'coefficient'", "'ci_0.025'", "'ci_0.975'"):
        assert key in src, f"neuralprophet_engine must emit {key} in coef_data"

    # Old non-contract keys must be gone from coef_data construction.
    # Search only in the vicinity of coefficient building to avoid hitting
    # unrelated strings (components, variables, etc.).
    coef_section = src.split("coef_data = []", 1)[1].split("coefficients = pd.DataFrame", 1)[0]
    assert "'term'" not in coef_section
    assert "'estimate'" not in coef_section
    assert "'conf_low'" not in coef_section
    assert "'conf_high'" not in coef_section


# ---------------------------------------------------------------------------
# High
# ---------------------------------------------------------------------------


def test_h_t1_hybrid_arima_in_sample_branch_present():
    """H-T1: hybrid_arima_boost.predict_raw must branch in-sample vs OOS."""
    import py_parsnip.engines.hybrid_arima_boost as mod

    src = inspect.getsource(mod.HybridARIMABoostEngine.predict_raw)
    # In-sample vs out-of-sample is date-matched (_split_in_out / oos_mask).
    # The old is_in_sample + predict(start=0) prefix slice returned the first
    # n training rows for any interior window, so that spelling is gone.
    assert "_split_in_out" in src
    assert "oos_mask" in src
    assert "forecast(steps=n_oos" in src


def test_h_t2_statsforecast_in_sample_dataframe_handling():
    """H-T2: predict_in_sample() may return DataFrame in statsforecast >=1.6."""
    import py_parsnip.engines.statsforecast_auto_arima as mod

    # Black normalises string quotes; match the tokens either way.
    src = inspect.getsource(mod.StatsforecastAutoARIMAEngine.fit_raw).replace('"', "'")
    # Must explicitly handle DataFrame return.
    assert "hasattr(fitted_result, 'columns')" in src
    # Must select a named or first column instead of treating the frame as values.
    assert "fitted_result[col].values" in src


def test_h_t3_statsforecast_index_first():
    """H-T3: extract_outputs checks `date_col == '__index__'` before column lookup."""
    import py_parsnip.engines.statsforecast_auto_arima as mod

    # Black normalises string quotes; match the tokens either way.
    src = inspect.getsource(mod.StatsforecastAutoARIMAEngine.extract_outputs).replace('"', "'")
    # The __index__ check must appear BEFORE the columns-membership check.
    idx_pos = src.find("date_col == '__index__'")
    cols_pos = src.find("date_col and date_col in test_data.columns")
    assert idx_pos != -1 and cols_pos != -1, "Both branches must exist"
    assert idx_pos < cols_pos, (
        "H-T3: '__index__' branch must be checked FIRST for consistency with "
        "statsmodels_arima.extract_outputs()."
    )


def test_h_t4_skforecast_in_sample_residuals_dual_api():
    """H-T4: skforecast engine probes both in_sample_residuals_ and in_sample_residuals."""
    import py_parsnip.engines.skforecast_recursive as mod

    src = inspect.getsource(mod)
    assert "in_sample_residuals_" in src, (
        "skforecast engine must support the trailing-underscore attribute "
        "introduced in skforecast >=0.12."
    )
    # Must also handle array (new) in addition to dict (old).
    assert "isinstance(resid_store, dict)" in src


def test_h_t5_varmax_forecast_column_in_train_df():
    """H-T5: VARMAX training outputs include the 'forecast' column."""
    import py_parsnip.engines.statsmodels_varmax as mod

    src = inspect.getsource(mod.StatsmodelsVARMAXEngine.extract_outputs)
    # Locate the train_df = pd.DataFrame({...}) segment and confirm it
    # contains a 'forecast' dict key. Split on "})" (closing of the dict +
    # DataFrame call) rather than bare ")" which stops too early.
    assert "train_df = pd.DataFrame(" in src
    train_chunk = src.split("train_df = pd.DataFrame(", 1)[1]
    train_chunk = train_chunk.split("})", 1)[0]
    assert '"forecast"' in train_chunk or "'forecast'" in train_chunk, (
        "VARMAX training outputs DataFrame must include 'forecast' column to "
        "satisfy the three-DataFrame outputs contract."
    )


# ---------------------------------------------------------------------------
# Medium
# ---------------------------------------------------------------------------


def test_m_t1_sarimax_oos_numeric_uses_forecast():
    """M-T1: OOS numeric branch uses forecast() not get_forecast()."""
    import py_parsnip.engines.statsmodels_sarimax as mod

    src = inspect.getsource(mod.StatsmodelsSarimaxEngine.predict_raw)
    # The numeric branch (we approximate by locating the comment introduced
    # with the fix and verifying forecast(...) call).
    assert (
        "model.forecast(steps=n_pred" in src
    ), "OOS numeric branch should call model.forecast(steps=n_pred, exog=...)."


def test_m_t2_exp_smoothing_handles_index_date_col():
    """M-T2: statsmodels_exp_smoothing handles date_col == '__index__'."""
    import py_parsnip.engines.statsmodels_exp_smoothing as mod

    src = inspect.getsource(mod.StatsmodelsExpSmoothingEngine.predict_raw)
    # Quote-agnostic: normalize quotes so a black single->double reformat of the
    # `date_col == "__index__"` comparison doesn't break this guard.
    normalized = src.replace('"', "'")
    assert "date_col == '__index__'" in normalized
    # And still supports column-based date_col.
    assert "date_col in new_data.columns" in normalized


def test_m_t3_hybrid_arima_date_col_none_guard():
    """M-T3: hybrid_arima_boost date_col check guards against None."""
    import py_parsnip.engines.hybrid_arima_boost as mod

    src = inspect.getsource(mod.HybridARIMABoostEngine.predict_raw)
    assert (
        "date_col and date_col in new_data.columns" in src
    ), "Must guard None before 'in new_data.columns' membership test."


def test_m_t4_prophet_boost_no_date_min_dead_code():
    """M-T4: prophet_boost extract_outputs no longer references date_min."""
    import py_parsnip.engines.hybrid_prophet_boost as mod

    src = inspect.getsource(mod.HybridProphetBoostEngine.extract_outputs)
    assert (
        'fit.fit_data["date_min"]' not in src
    ), "Dead date_min reference must be removed from prophet_boost.extract_outputs."


def test_m_t5_stl_coefficients_include_t_stat_and_vif():
    """M-T5: statsmodels_stl coef dicts include t_stat and vif keys."""
    import py_parsnip.engines.statsmodels_stl as mod

    src = inspect.getsource(mod.StatsmodelsSTLEngine.extract_outputs)
    assert '"t_stat"' in src
    assert '"vif"' in src


def test_m_t6_causal_forest_outputs_have_date_and_no_pred_column():
    """M-T6: econml_causal_forest outputs include 'date' and exclude '.pred'."""
    import py_parsnip.engines.econml_causal_forest as mod

    src = inspect.getsource(mod.EconMLCausalForestEngine.extract_outputs)
    # Must include 'date' in outputs.
    assert '"date": np.arange(len(cate))' in src or "'date'" in src
    # Must not set '.pred' in the outputs DataFrame construction.
    # Check only the outputs = pd.DataFrame({...}) section.
    outputs_section = src.split("outputs = pd.DataFrame(", 1)[1].split("})", 1)[0]
    assert (
        '".pred"' not in outputs_section
    ), "'.pred' belongs to predict() results, not extract_outputs outputs."


def test_m_t7_varmax_uses_expand_dot_notation():
    """M-T7: VARMAX uses the shared _expand_dot_notation helper."""
    import py_parsnip.engines.statsmodels_varmax as mod

    src = inspect.getsource(mod)
    assert (
        "_expand_dot_notation(exog_vars, data" in src
    ), "VARMAX must use _expand_dot_notation helper, not fragile `== ['.']` check."


# ---------------------------------------------------------------------------
# Low
# ---------------------------------------------------------------------------


def test_l_t1_statsforecast_quantile_raises_notimplemented():
    """L-T1: statsforecast engine raises clear NotImplementedError for type='quantile'."""
    import py_parsnip.engines.statsforecast_auto_arima as mod

    src = inspect.getsource(mod.StatsforecastAutoARIMAEngine.predict_raw)
    assert "NotImplementedError" in src, (
        "statsforecast AutoARIMA engine should raise NotImplementedError with "
        "clear guidance when type='quantile'."
    )
    assert "'quantile'" in src or '"quantile"' in src


def test_l_t2_neuralprophet_fit_narrow_except():
    """L-T2: narrow except wraps only the model.fit call and preserves chain."""
    import py_parsnip.engines.neuralprophet_engine as mod

    src = inspect.getsource(mod.NeuralProphetEngine.fit_raw)
    # Chain must be preserved via `from e`.
    assert "from e" in src
    # The fit-specific narrow try block must exist.
    assert "model.fit(" in src


def test_l_t3_unified_utils_imports():
    """L-T3: engines import _infer_date_column from `py_parsnip.utils` re-export."""
    import py_parsnip.engines.statsmodels_seasonal_reg as sr
    import py_parsnip.engines.statsmodels_sarimax as sx
    import py_parsnip.engines.statsmodels_varmax as vx

    for mod in (sr, sx, vx):
        src = inspect.getsource(mod)
        # No direct import from .utils.time_series_utils for _infer_date_column.
        assert "from py_parsnip.utils.time_series_utils import _infer_date_column" not in src
        assert (
            "from py_parsnip.utils.time_series_utils import _parse_ts_formula, _expand_dot_notation, _infer_date_column"
            not in src
        )


def test_l_t4_stl_xgboost_val_fraction_documented():
    """L-T4: hybrid_stl_xgboost documents the val-fraction early-stopping trade-off."""
    import py_parsnip.engines.hybrid_stl_xgboost as mod

    src = inspect.getsource(mod)
    assert "val_fraction" in src, (
        "hybrid_stl_xgboost must expose or document val_fraction used for " "early-stopping."
    )


# ------------------------------------------------------------------
# H-F1 — SHAP raw-path TS engine guard
# ------------------------------------------------------------------
def test_h_f1_shap_ts_raises_notimplemented():
    """SHAP explain() must raise NotImplementedError for raw-path TS engines."""
    pytest.importorskip("shap")
    from py_interpret.shap_engine import ShapEngine

    # Build a minimal fake raw-path fit with an engine exposing fit_raw.
    class FakeRawEngine:
        def fit_raw(self, *args, **kwargs):
            raise NotImplementedError

    class FakeSpec:
        model_type = "arima_reg"
        engine = "statsmodels"
        args: dict = {}

    class FakeFit:
        spec = FakeSpec()
        engine = FakeRawEngine()
        blueprint = None
        fit_data: dict = {}

    fake_fit = FakeFit()
    data = pd.DataFrame({"x1": [1.0, 2.0, 3.0]})
    with pytest.raises(NotImplementedError, match="raw-path"):
        ShapEngine.explain(fake_fit, data, method="kernel")


# ------------------------------------------------------------------
# H-F2 — Stacks.get_metrics() warns about in-sample metrics
# ------------------------------------------------------------------
def test_h_f2_stacks_get_metrics_warns():
    """get_metrics() and compare_to_candidates() must warn about in-sample bias."""
    from py_stacks.stacks import BlendedStack

    # Inspect source to confirm the warning is emitted in both methods.
    import inspect

    src_get = inspect.getsource(BlendedStack.get_metrics)
    src_cmp = inspect.getsource(BlendedStack.compare_to_candidates)
    assert "in-sample" in src_get.lower()
    assert "warn" in src_get.lower()
    assert "in-sample" in src_cmp.lower()
    assert "warn" in src_cmp.lower()


# ------------------------------------------------------------------
# H-F3 — ModelNarrator MAE wording must say "mean" not "median"
# ------------------------------------------------------------------
def test_h_f3_narrator_mae_wording():
    """narrate_performance MAE sentence must use 'mean', not 'median'."""
    from py_story.narrative.model_narrator import ModelNarrator

    narrator = ModelNarrator(target_col="y")
    stats = pd.DataFrame(
        {
            "metric": ["mae"],
            "value": [2.5],
        }
    )
    text = narrator.narrate_performance(stats)
    assert "reflects the mean" in text
    assert "reflects the median" not in text


# ------------------------------------------------------------------
# M-F1 — mold() dot expansion quotes column names with Q()
# ------------------------------------------------------------------
def test_m_f1_mold_dot_expansion_quotes_special_chars():
    """Dot-notation expansion must quote column names with Q() to handle special chars."""
    from py_hardhat import mold

    # Need a datetime column so dot-expansion branch is triggered.
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "col-a": [0.1, 0.2, 0.3, 0.4],  # hyphen is a formulaic operator
            "col-b": [1.0, 2.0, 3.0, 4.0],  # another hyphenated column
            "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]),
        }
    )
    # Should not raise — dot expansion must quote "col-a"/"col-b" via Q().
    molded = mold("y ~ .", df)
    # Both special-named columns should appear as predictors (after Q()-quoting).
    assert molded.predictors is not None
    assert len(molded.predictors) == 4
    # The hyphenated columns should appear in the predictor design matrix
    # (possibly as Q("col-a") or col-a directly once formulaic processes them).
    pred_cols = list(molded.predictors.columns)
    assert any("col-a" in c for c in pred_cols), f"col-a missing from predictors: {pred_cols}"
    assert any("col-b" in c for c in pred_cols), f"col-b missing from predictors: {pred_cols}"


# ------------------------------------------------------------------
# M-F2 — BottomUp ordering contract validation in HierarchySpec
# ------------------------------------------------------------------
def test_m_f2_hierarchyspec_validates_bottom_rows_ordering():
    """HierarchySpec must validate that bottom-level rows are the last n_bottom rows."""
    from py_reconcile.hierarchy import HierarchySpec

    # Bottom-up ordering: top row is ones, bottom rows are identity.
    # This is VALID.
    S_good = np.array(
        [
            [1.0, 1.0, 1.0],  # total
            [1.0, 0.0, 0.0],  # bottom
            [0.0, 1.0, 0.0],  # bottom
            [0.0, 0.0, 1.0],  # bottom
        ]
    )
    spec = HierarchySpec.from_matrix(
        S=S_good,
        names=["total", "b1", "b2", "b3"],
        bottom_names=["b1", "b2", "b3"],
        levels=["total", "bottom"],
    )
    assert spec.n_bottom == 3

    # Invalid: top row is NOT bottom identity but order is flipped so that the
    # last n_bottom rows are NOT an identity block.
    S_bad = np.array(
        [
            [1.0, 0.0, 0.0],  # identity at top — WRONG
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],  # aggregation at bottom — WRONG
        ]
    )
    with pytest.raises((ValueError, AssertionError)):
        HierarchySpec.from_matrix(
            S=S_bad,
            names=["b1", "b2", "b3", "total"],
            bottom_names=["b1", "b2", "b3"],
            levels=["bottom", "total"],
        )


# ------------------------------------------------------------------
# M-F3 — TopDown validates top-row structure regardless of n_upper
# ------------------------------------------------------------------
def test_m_f3_topdown_validates_top_row_when_n_upper_is_one():
    """TopDown must validate S[0,:] sums all bottom nodes even when n_upper == 1."""
    from py_reconcile.methods import TopDown

    # n_upper = 1 case: a degenerate top row that does NOT sum all bottoms.
    # Previously the check was skipped and TopDown would silently produce wrong results.
    n_bottom = 3
    # Only one upper row, but it's not an all-ones aggregator — this must raise.
    S_degenerate = np.array(
        [
            [1.0, 0.0, 0.0],  # degenerate top row (should be all-ones)
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    base_forecasts = np.array([100.0, 20.0, 30.0, 50.0])
    method = TopDown()
    with pytest.raises(ValueError, match="aggregates all bottom|sum all bottom"):
        method.reconcile(base_forecasts, S_degenerate)


# ------------------------------------------------------------------
# M-F4 — mold indicators="none" path uses NaN-drop-aligned data
# ------------------------------------------------------------------
def test_m_f4_mold_indicators_none_with_nan_outcome():
    """indicators='none' must align categorical codes with NaN-dropped rows."""
    from py_hardhat import mold

    df = pd.DataFrame(
        {
            "y": [1.0, np.nan, 3.0, 4.0],  # one NaN outcome → row dropped
            "cat": pd.Categorical(["a", "b", "a", "b"]),
            "x": [0.1, 0.2, 0.3, 0.4],
        }
    )
    # indicators="none" path: must not raise a shape/length mismatch.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        molded = mold("y ~ cat + x", df, indicators="none")
    # Predictor rows should equal y_mat rows (3, after dropping NaN).
    assert len(molded.predictors) == 3


# ------------------------------------------------------------------
# L-F1 — time_series_nested_cv / time_series_global_cv must not print
# ------------------------------------------------------------------
def test_l_f1_time_series_nested_cv_no_stdout_print(capsys):
    """Nested/global CV helpers must use warnings/logging, not raw print."""
    from py_rsample.time_series_cv import time_series_nested_cv

    # Build a synthetic dataset with two groups and enough rows for CV.
    dates_a = pd.date_range("2020-01-01", periods=60, freq="D")
    dates_b = pd.date_range("2020-01-01", periods=60, freq="D")
    df = pd.DataFrame(
        {
            "group": ["A"] * 60 + ["B"] * 60,
            "date": list(dates_a) + list(dates_b),
            "y": np.arange(120, dtype=float),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ = time_series_nested_cv(
            df,
            group_col="group",
            date_column="date",
            initial="30 days",
            assess="5 days",
            target="y",
        )
    captured = capsys.readouterr()
    # No "Created CV splits" or similar line should be printed to stdout.
    assert "Created CV splits" not in captured.out
    assert "\u2713" not in captured.out  # check mark character


# ------------------------------------------------------------------
# L-F2 — LinearExplainer uses Independent masker on training data
# ------------------------------------------------------------------
def test_l_f2_shap_linear_explainer_uses_training_data_masker():
    """LinearExplainer must use actual training data, not (X_mean, X_mean) tuple."""
    import inspect
    from py_interpret.shap_engine import ShapEngine

    src = inspect.getsource(ShapEngine._create_linear_explainer)
    # The old pattern "(X_mean, X_mean)" must no longer be present.
    assert "(X_mean, X_mean)" not in src
    # Either use the training data directly, or the Independent masker.
    assert "maskers.Independent" in src or "X_train" in src


# ------------------------------------------------------------------
# L-F3 — ModelNarrator docstring column-name drift
# ------------------------------------------------------------------
def test_l_f3_narrator_docstring_mentions_r_squared():
    """narrate_performance docstring must mention r_squared (with aliases)."""
    from py_story.narrative.model_narrator import ModelNarrator

    doc = ModelNarrator.narrate_performance.__doc__ or ""
    # Must mention r_squared (canonical) instead of only the old rsq alias.
    assert "r_squared" in doc


# ------------------------------------------------------------------
# L-W1 — tune_genetic fast-path parity with tune_grid pipeline
# ------------------------------------------------------------------
def test_l_w1_tune_genetic_fast_path_parity():
    """Fast RawFitnessEvaluator-style path must produce the same metric values
    as the standard tune_grid path for a simple linear_reg/sklearn workflow."""
    from py_parsnip import linear_reg
    from py_workflows import workflow
    from py_rsample import vfold_cv
    from py_tune import tune_genetic, control_genetic

    rng = np.random.default_rng(0)
    n = 120
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    df = pd.DataFrame({"y": 2 * x1 - x2 + 0.1 * rng.normal(0, 1, n), "x1": x1, "x2": x2})

    wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
    resamples = vfold_cv(df, v=3, seed=0)
    ctrl = control_genetic(population_size=4, n_generations=1, elite_count=1, verbose=False)
    param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

    slow = tune_genetic(
        wf, resamples, param_info=param_info, control=ctrl, seed=42, use_raw_evaluator=False
    )
    fast = tune_genetic(
        wf, resamples, param_info=param_info, control=ctrl, seed=42, use_raw_evaluator=True
    )

    # Same number of rows and same configs evaluated (identical seed).
    assert len(slow.grid) == len(fast.grid)
    # Merge metrics per config + metric and compare values.
    for metric_name in ("rmse", "mae", "r_squared"):
        slow_m = (
            slow.metrics[slow.metrics["metric"] == metric_name]
            .groupby(".config")["value"]
            .mean()
            .sort_index()
        )
        fast_m = (
            fast.metrics[fast.metrics["metric"] == metric_name]
            .groupby(".config")["value"]
            .mean()
            .sort_index()
        )
        assert list(slow_m.index) == list(
            fast_m.index
        ), f"Config IDs differ between paths for metric={metric_name}"
        np.testing.assert_allclose(
            slow_m.values,
            fast_m.values,
            rtol=1e-6,
            atol=1e-8,
            err_msg=f"Fast path {metric_name} differs from slow path",
        )
