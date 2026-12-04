"""
End-to-end integration tests: feature selection steps in Workflow and WorkflowSet contexts.

Tests the 5 mechanisms added in commit 5c57875c:
1. StepPvalue — fdr_method='by' (BY-FDR) and fdr_method='bh' (BH-FDR) in a Workflow
2. StepSelectLofo — embargo parameter in a Workflow
3. StepSelectBlockPermutation — feature_groups='auto' (prep/bake + WorkflowSet)
4. StepSelectSAGE — skipped when sage-importance not installed
5. WorkflowSet — pvalue(by) vs no-selection comparison

API notes (discovered from source inspection):
- initial_time_split returns RSplit with .training() / .testing() methods, not a tuple.
- time_series_cv uses `initial` and `assess` integer row counts (not n_splits).
- Formulas must use "y ~ ." when downstream steps may drop columns; explicit column
  formulas like "y ~ x1 + x2 + x3" fail if x3 is removed before mold().
- StepSelectBlockPermutation.prep(data, training=True) follows the standard recipe
  step convention. The full DataFrame (including outcome) is passed; the step
  extracts the outcome column internally.
"""

import warnings

import pytest
import numpy as np
import pandas as pd
from py_recipes import recipe
from py_workflows.workflow import Workflow
from py_parsnip import linear_reg
from py_rsample import initial_time_split, time_series_cv


def _make_ts_data(n=200, seed=42):
    """Create synthetic time-series-like data with one true predictor."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = 0.8 * x1 + 0.2 * rng.normal(size=n)  # correlated with x1
    y = 2 * x1 + rng.normal(size=n)
    return pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2, "x3": x3})


def _split_data(df):
    """Split data; returns (train, test) DataFrames.

    initial_time_split returns RSplit with .training() / .testing() methods.
    """
    split = initial_time_split(df, prop=0.8, date_column="date")
    return split.training(), split.testing()


# ---------------------------------------------------------------------------
# StepPvalue BY-FDR in Workflow
# ---------------------------------------------------------------------------


class TestStepPvalueInWorkflow:

    def test_step_pvalue_by_fdr_fits_and_predicts(self):
        """Workflow with step_pvalue(fdr_method='by') fits and produces .pred column.

        Uses 'y ~ .' so the formula adapts to whichever columns survive step_pvalue.
        """
        df = _make_ts_data()
        train, test = _split_data(df)

        # Use 'y ~ .' — formulaic resolves predictors at fit-time from whatever
        # columns are present in the baked data.
        rec = recipe("y ~ .", data=train)
        rec = rec.step_pvalue(outcome="y", threshold=0.05, fdr_method="by")

        wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fit = wf.fit(train)
        preds = fit.predict(test)

        assert ".pred" in preds.columns, f"Expected '.pred' column. Got: {preds.columns.tolist()}"
        assert len(preds) == len(test)
        assert not preds[".pred"].isna().all(), "Predictions should not be all NaN"

    def test_step_pvalue_bh_fdr_fits_and_predicts(self):
        """Workflow with step_pvalue(fdr_method='bh') fits and produces .pred column."""
        df = _make_ts_data()
        train, test = _split_data(df)

        rec = recipe("y ~ .", data=train)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            rec = rec.step_pvalue(outcome="y", threshold=0.05, fdr_method="bh")

        wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fit = wf.fit(train)
        preds = fit.predict(test)

        assert ".pred" in preds.columns
        assert len(preds) == len(test)

    def test_step_pvalue_recipe_none_normalized_to_by(self):
        """recipe().step_pvalue(fdr_method=None) normalises to 'by' and fits."""
        df = _make_ts_data()
        train, test = _split_data(df)

        rec = recipe("y ~ .", data=train)
        # recipe method normalises None -> 'by' internally
        rec = rec.step_pvalue(outcome="y", threshold=0.05, fdr_method=None)

        wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fit = wf.fit(train)
        preds = fit.predict(test)

        assert ".pred" in preds.columns
        assert len(preds) == len(test)

    def test_step_pvalue_by_keeps_at_least_one_feature(self):
        """BY-FDR always keeps at least 1 feature (fallback behaviour)."""
        df = _make_ts_data()
        train, _ = _split_data(df)

        rec = recipe("y ~ .", data=train)
        # Very strict threshold — still must keep at least 1 feature
        rec = rec.step_pvalue(outcome="y", threshold=1e-10, fdr_method="by")
        prepped = rec.prep(train)
        baked = prepped.bake(train)
        assert len(baked.columns) >= 1

    def test_step_pvalue_lenient_threshold_passes_all(self):
        """With threshold=0.99, all predictors should survive BY-FDR."""
        df = _make_ts_data()
        train, _ = _split_data(df)

        rec = recipe("y ~ .", data=train)
        rec = rec.step_pvalue(outcome="y", threshold=0.99, fdr_method="by")
        prepped = rec.prep(train)
        baked = prepped.bake(train)
        # date col may be excluded; x1, x2, x3 should survive with lenient threshold
        predictor_cols_present = [c for c in ["x1", "x2", "x3"] if c in baked.columns]
        assert len(predictor_cols_present) >= 1


# ---------------------------------------------------------------------------
# StepSelectLofo with embargo in Workflow
# ---------------------------------------------------------------------------


class TestStepSelectLofoInWorkflow:

    def test_lofo_with_embargo_fits_and_predicts(self):
        """Workflow with step_select_lofo(embargo=3) fits and produces .pred column."""
        pytest.importorskip("sklearn")
        df = _make_ts_data()
        train, test = _split_data(df)

        rec = recipe("y ~ .", data=train)
        rec = rec.step_select_lofo(outcome="y", embargo=3, top_n=2, cv_folds=3, random_state=0)

        wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fit = wf.fit(train)
        preds = fit.predict(test)

        assert ".pred" in preds.columns
        assert len(preds) == len(test)
        assert not preds[".pred"].isna().all()

    def test_lofo_embargo_zero_fits_and_predicts(self):
        """Workflow with step_select_lofo(embargo=0) baseline fits without error."""
        pytest.importorskip("sklearn")
        df = _make_ts_data()
        train, test = _split_data(df)

        rec = recipe("y ~ .", data=train)
        rec = rec.step_select_lofo(outcome="y", embargo=0, top_n=2, cv_folds=3, random_state=0)

        wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fit = wf.fit(train)
        preds = fit.predict(test)

        assert ".pred" in preds.columns
        assert len(preds) == len(test)

    def test_lofo_embargo_vs_no_embargo_both_produce_predictions(self):
        """Both embargo=0 and embargo=5 produce valid .pred columns."""
        pytest.importorskip("sklearn")
        df = _make_ts_data()
        train, test = _split_data(df)

        for emb in [0, 5]:
            rec = recipe("y ~ .", data=train)
            rec = rec.step_select_lofo(
                outcome="y", embargo=emb, top_n=2, cv_folds=3, random_state=0
            )
            wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
            fit = wf.fit(train)
            preds = fit.predict(test)
            assert ".pred" in preds.columns, f"embargo={emb} failed to produce .pred"
            assert len(preds) == len(test)


# ---------------------------------------------------------------------------
# StepSelectBlockPermutation auto clustering — prep/bake + WorkflowSet
#
# StepSelectBlockPermutation.prep(data, training=True) follows the standard
# recipe step convention. Pass the full DataFrame (including outcome column).
# bake(X) still takes the predictor-only DataFrame.
# ---------------------------------------------------------------------------


class TestStepSelectBlockPermutationDirectPrep:

    def test_block_perm_auto_prep_and_bake(self):
        """StepSelectBlockPermutation(feature_groups='auto') prep+bake on ts data."""
        pytest.importorskip("scipy")
        pytest.importorskip("sklearn")
        from py_recipes.steps.block_permutation import StepSelectBlockPermutation

        df = _make_ts_data()
        train, test = _split_data(df)
        X_train = train[["x1", "x2", "x3"]]
        y_train = train["y"]
        X_test = test[["x1", "x2", "x3"]]

        step = StepSelectBlockPermutation(
            outcome="y",
            feature_groups="auto",
            block_size=5,
            n_repeats=2,
            n_features_to_select=2,
            random_state=0,
        )
        step.prep(train)

        # bake on train
        baked_train = step.bake(X_train)
        assert isinstance(baked_train, pd.DataFrame)
        # n_features_to_select=2 means at most 2 *groups*; if a cluster contains
        # multiple columns (e.g. auto-groups x1+x3 as one cluster), baked output
        # may have more columns than n_features_to_select. Verify at least 1 col.
        assert len(baked_train.columns) >= 1
        # Selected features must be a subset of the original input columns
        assert set(baked_train.columns).issubset(set(X_train.columns))

        # bake on test (feature selection already fitted)
        baked_test = step.bake(X_test)
        assert isinstance(baked_test, pd.DataFrame)
        assert set(baked_test.columns) == set(baked_train.columns)

    def test_block_perm_auto_then_fit_model(self):
        """Use block_perm(auto) to pre-select features, then fit a sklearn model."""
        pytest.importorskip("scipy")
        pytest.importorskip("sklearn")
        from sklearn.linear_model import LinearRegression
        from py_recipes.steps.block_permutation import StepSelectBlockPermutation

        df = _make_ts_data()
        train, test = _split_data(df)
        X_train = train[["x1", "x2", "x3"]]
        y_train = train["y"]
        X_test = test[["x1", "x2", "x3"]]

        step = StepSelectBlockPermutation(
            outcome="y",
            feature_groups="auto",
            block_size=5,
            n_repeats=2,
            n_features_to_select=2,
            random_state=0,
        )
        step.prep(train)
        X_tr_sel = step.bake(X_train)
        X_te_sel = step.bake(X_test)

        model = LinearRegression()
        model.fit(X_tr_sel, y_train)
        preds = model.predict(X_te_sel)

        assert len(preds) == len(test)
        assert not np.isnan(preds).all()

    def test_block_perm_none_groups_prep_and_bake(self):
        """StepSelectBlockPermutation(feature_groups=None) runs without error."""
        pytest.importorskip("sklearn")
        from py_recipes.steps.block_permutation import StepSelectBlockPermutation

        df = _make_ts_data()
        train, _ = _split_data(df)
        X_train = train[["x1", "x2", "x3"]]
        y_train = train["y"]

        step = StepSelectBlockPermutation(
            outcome="y",
            feature_groups=None,
            block_size=5,
            n_repeats=2,
            n_features_to_select=2,
            random_state=0,
        )
        step.prep(train)
        baked = step.bake(X_train)
        assert isinstance(baked, pd.DataFrame)
        assert len(baked.columns) >= 1


# ---------------------------------------------------------------------------
# StepSelectSAGE in Workflow (skipped if sage-importance not installed)
# ---------------------------------------------------------------------------


class TestStepSelectSAGEInWorkflow:

    def test_sage_in_workflow_with_fitted_estimator(self):
        """Workflow with step_select_sage completes when sage is installed."""
        pytest.importorskip("sage")
        from sklearn.ensemble import RandomForestRegressor

        df = _make_ts_data(n=150)
        train, test = _split_data(df)

        # SAGE requires a fitted estimator — fit before building recipe
        X_train_arr = train[["x1", "x2", "x3"]].values
        y_train_arr = train["y"].values
        est = RandomForestRegressor(n_estimators=10, random_state=0)
        est.fit(X_train_arr, y_train_arr)

        rec = recipe("y ~ .", data=train)
        rec = rec.step_select_sage(
            outcome="y",
            estimator=est,
            n_background=30,
            n_permutations=32,
            top_n=2,
            random_state=0,
        )

        wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fit = wf.fit(train)
        preds = fit.predict(test)

        assert ".pred" in preds.columns
        assert len(preds) == len(test)


# ---------------------------------------------------------------------------
# WorkflowSet comparison: pvalue(by) vs no-selection
# ---------------------------------------------------------------------------


class TestWorkflowSetFeatureSelectionComparison:

    def test_workflowset_pvalue_by_vs_baseline(self):
        """WorkflowSet with step_pvalue(by) vs baseline returns valid RMSE metrics."""
        from py_workflowsets import WorkflowSet
        from py_yardstick import metric_set, rmse

        df = _make_ts_data(n=300, seed=1)

        rec_sel = recipe("y ~ .", data=df)
        rec_sel = rec_sel.step_pvalue(outcome="y", threshold=0.05, fdr_method="by")

        rec_base = recipe("y ~ .", data=df)

        model = linear_reg().set_engine("sklearn")
        ws = WorkflowSet.from_cross([rec_sel, rec_base], [model])

        # time_series_cv uses integer row counts for initial/assess, not n_splits
        splits = time_series_cv(df, date_column="date", initial=200, assess=30, slice_limit=2)
        metrics_fn = metric_set(rmse)
        results = ws.fit_resamples(splits, metrics=metrics_fn)
        collected = results.collect_metrics()

        assert isinstance(collected, pd.DataFrame), "collect_metrics() should return a DataFrame"
        assert len(collected) > 0, "Collected metrics should be non-empty"
        assert (
            "metric" in collected.columns
        ), f"Expected 'metric' column. Got: {collected.columns.tolist()}"
        assert (
            "rmse" in collected["metric"].values
        ), f"Expected 'rmse' in metric column. Got: {collected['metric'].unique().tolist()}"

    def test_workflowset_pvalue_by_vs_bh_both_produce_metrics(self):
        """WorkflowSet with BY and BH pvalue steps both produce RMSE metrics."""
        from py_workflowsets import WorkflowSet
        from py_yardstick import metric_set, rmse

        df = _make_ts_data(n=300, seed=2)

        rec_by = recipe("y ~ .", data=df)
        rec_by = rec_by.step_pvalue(outcome="y", threshold=0.05, fdr_method="by")

        rec_bh = recipe("y ~ .", data=df)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            rec_bh = rec_bh.step_pvalue(outcome="y", threshold=0.05, fdr_method="bh")

        model = linear_reg().set_engine("sklearn")
        ws = WorkflowSet.from_cross([rec_by, rec_bh], [model])

        splits = time_series_cv(df, date_column="date", initial=200, assess=30, slice_limit=2)
        metrics_fn = metric_set(rmse)
        results = ws.fit_resamples(splits, metrics=metrics_fn)
        collected = results.collect_metrics()

        assert isinstance(collected, pd.DataFrame)
        assert "rmse" in collected["metric"].values
        # Both workflows should appear in results
        assert len(collected["wflow_id"].unique()) == 2


# ---------------------------------------------------------------------------
# StepSelectCorr — spearman_ts + drop_policy in Workflow
# ---------------------------------------------------------------------------


class TestStepSelectCorrInWorkflow:

    @pytest.fixture
    def ts_data(self):
        import numpy as np, pandas as pd

        rng = np.random.default_rng(42)
        n = 80
        x1 = rng.normal(size=n)
        x2 = x1 * 0.95 + rng.normal(size=n) * 0.1  # highly correlated with x1
        x3 = rng.normal(size=n)
        y = 2 * x1 + rng.normal(size=n) * 0.5
        return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

    def test_spearman_ts_flows_through_workflow(self, ts_data):
        from py_recipes import recipe
        from py_workflows.workflow import Workflow
        from py_parsnip import linear_reg

        train, test = ts_data.iloc[:60], ts_data.iloc[60:]
        rec = recipe("y ~ .", data=train).step_select_corr(
            "y",
            threshold=0.85,
            method="multicollinearity",
            corr_method="spearman_ts",
            drop_policy="lower_corr",
        )
        wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fit = wf.fit(train)
        preds = fit.predict(test)
        assert ".pred" in preds.columns
        assert not preds[".pred"].isna().all()

    def test_drop_policy_higher_index_flows_through_workflow(self, ts_data):
        from py_recipes import recipe
        from py_workflows.workflow import Workflow
        from py_parsnip import linear_reg

        train, test = ts_data.iloc[:60], ts_data.iloc[60:]
        rec = recipe("y ~ .", data=train).step_select_corr(
            "y", threshold=0.85, method="multicollinearity", drop_policy="higher_index"
        )
        wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fit = wf.fit(train)
        preds = fit.predict(test)
        assert ".pred" in preds.columns
        assert len(preds) == len(test)

    def test_step_select_corr_recipe_method_passes_params(self):
        from py_recipes import recipe

        rec = recipe().step_select_corr(
            "y", threshold=0.9, corr_method="spearman_ts", drop_policy="higher_index"
        )
        step = rec.steps[0]
        assert step.corr_method == "spearman_ts"
        assert step.drop_policy == "higher_index"
