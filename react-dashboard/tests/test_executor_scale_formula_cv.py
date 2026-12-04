"""Regression tests for confirmed dashboard E2E findings in the backend executor.

Covers the backend-executor domain fixes:

- Scale mismatch (findings 19#1, 38#1, critical): when a recipe transforms the
  outcome, the single ``actuals`` output column was internally inconsistent —
  train rows on the baked (normalized) scale, test rows on the raw scale — while
  predictions stayed on the baked scale. Test metrics were pure scale artifacts.
  Fix: bake the test outcome onto the prediction scale so all splits are
  consistent, or flag + NaN when it cannot be recovered (never mixed-scale).

- Predictor allowlist ignored by ``~ .`` (findings 18#1/18#2/18#3, 20#1, 20#2,
  21#1): an explicit ``target ~ .`` formula expanded to every column of a wide
  dataset, ignoring ``column_roles.predictors`` and producing a saturated /
  overfit fit. Fix: when a predictor allowlist is declared, restrict the dot
  expansion (and recipe template) to exactly those predictors. Constant
  single-level columns are also dropped (finding 20#2).

- cv_results misrepresentation (findings 05#2, 21#2, critical/low): the
  train/test ranking from ``rank_results()`` was surfaced under ``cv_results``,
  presenting a failed/absent CV as a successful one. Fix: ``cv_results`` holds
  ONLY genuine fold-level resampling output (empty when no CV ran); the
  train/test ranking moves to a separate ``ranked_results`` field.

- ``_parse_columns`` discarded selector names (findings 19#2, 38#2): every
  ``{"selector": ...}`` collapsed to ``None``, losing the difference between
  ``all_numeric`` (outcome-inclusive) and ``all_numeric_predictors``
  (outcome-excluding). Fix: forward the real selector callable.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import services.workflow_executor as we  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _wide_csv(tmp_path, n=120, n_extra=30, seed=0):
    """Wide synthetic dataset: many extra columns, a constant 'group' column,
    a date column, two meaningful predictors, and a target driven by them."""
    rng = np.random.default_rng(seed)
    data = {f"extra{i}": rng.standard_normal(n) for i in range(n_extra)}
    data["med_gasoil"] = rng.standard_normal(n)
    data["med_mogas"] = rng.standard_normal(n)
    data["group"] = ["only_level"] * n  # constant single-level column
    data["target"] = 2.0 * data["med_gasoil"] + rng.standard_normal(n) * 0.5 + 5.0
    data["date"] = pd.date_range("2020-01-01", periods=n, freq="D")
    df = pd.DataFrame(data)
    path = tmp_path / "wide.csv"
    df.to_csv(path, index=False)
    return path


def _simple_csv(tmp_path, n=120, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "x1": rng.standard_normal(n),
            "x2": rng.random(n) * 5,
            "target": rng.standard_normal(n) * 5 + 10,
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        }
    )
    path = tmp_path / "simple.csv"
    df.to_csv(path, index=False)
    return path


def _outputs_df(res):
    return pd.DataFrame(res["outputs"])


# ---------------------------------------------------------------------------
# Scale consistency (findings 19#1, 38#1)
# ---------------------------------------------------------------------------


class TestScaleConsistency:
    def test_outcome_normalized_train_and_test_share_one_scale(self, tmp_path):
        """When the recipe normalizes the outcome (all_numeric includes it),
        train and test actuals must be on the SAME (baked) scale as fitted."""
        path = _simple_csv(tmp_path)
        config = {
            "column_roles": {"target": "target", "date": "date", "predictors": ["x1", "x2"]},
            "models": [
                {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            # all_of including the target forces outcome normalization
            "recipes": [
                {
                    "name": "r1",
                    "formula": "target ~ .",
                    "steps": [
                        {"type": "step_normalize", "columns": {"all_of": ["target", "x1", "x2"]}}
                    ],
                }
            ],
            "split_config": {"prop": 0.8},
        }
        res = WorkflowExecutor(str(path), config, results_dir=tmp_path).execute()
        out = _outputs_df(res)
        train = out[out["split"] == "train"]
        test = out[out["split"] == "test"]
        assert len(train) > 0 and len(test) > 0

        # Outcome was normalized -> train actuals are standardized (mean ~0, std ~1)
        assert abs(train["actuals"].mean()) < 0.3
        assert abs(train["actuals"].std() - 1.0) < 0.3

        # The fix: test actuals must ALSO be on the baked (normalized) scale,
        # not the raw scale (which would have |mean| >> 1 here).
        assert abs(test["actuals"].mean()) < 2.0, (
            f"test actuals mean={test['actuals'].mean():.3f} looks like the RAW "
            f"scale — scale mismatch was not fixed"
        )
        # Both splits' actuals occupy a comparable (standardized) range.
        assert test["actuals"].abs().max() < 5.0

    def test_predictor_only_normalization_keeps_raw_outcome(self, tmp_path):
        """all_numeric_predictors must NOT touch the outcome; both splits stay on
        the raw target scale and are consistent."""
        path = _simple_csv(tmp_path)
        config = {
            "column_roles": {"target": "target", "date": "date", "predictors": ["x1", "x2"]},
            "models": [
                {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            "recipes": [
                {
                    "name": "r1",
                    "formula": "target ~ .",
                    "steps": [
                        {
                            "type": "step_normalize",
                            "columns": {"selector": "all_numeric_predictors"},
                        }
                    ],
                }
            ],
            "split_config": {"prop": 0.8},
        }
        res = WorkflowExecutor(str(path), config, results_dir=tmp_path).execute()
        out = _outputs_df(res)
        train = out[out["split"] == "train"]
        test = out[out["split"] == "test"]
        # Raw target ~ N(10, 5): both splits well above the standardized range.
        assert train["actuals"].mean() > 5.0
        assert test["actuals"].mean() > 5.0

    def test_outcome_transform_detection_helper(self, tmp_path):
        """_outcome_is_transformed must return True only when the outcome scale
        actually changes."""
        from py_workflows import Workflow
        from py_recipes import Recipe
        from py_parsnip.models.linear_reg import linear_reg

        path = _simple_csv(tmp_path)
        df = pd.read_csv(path)
        train = df.iloc[:96].drop(columns=["date"])

        # Outcome normalized -> transformed
        rec_t = Recipe(formula="target ~ .", template=train).step_normalize(
            columns=["target", "x1", "x2"]
        )
        fit_t = (
            Workflow().add_recipe(rec_t).add_model(linear_reg(engine="sklearn")).fit(df.iloc[:96])
        )
        assert we._outcome_is_transformed(fit_t, "target", df.iloc[:96]) is True

        # Predictors-only normalize -> outcome untouched
        rec_p = Recipe(formula="target ~ .", template=train).step_normalize(columns=["x1", "x2"])
        fit_p = (
            Workflow().add_recipe(rec_p).add_model(linear_reg(engine="sklearn")).fit(df.iloc[:96])
        )
        assert we._outcome_is_transformed(fit_p, "target", df.iloc[:96]) is False


# ---------------------------------------------------------------------------
# Predictor allowlist honoured by ~ . (findings 18, 20, 21)
# ---------------------------------------------------------------------------


class TestPredictorAllowlist:
    def test_dot_formula_restricted_to_declared_predictors_formula_path(self, tmp_path):
        """Formula-only path: explicit 'target ~ .' must expand to ONLY the
        declared predictors, not every column."""
        path = _wide_csv(tmp_path)
        config = {
            "column_roles": {
                "target": "target",
                "date": "date",
                "group": "group",
                "predictors": ["med_gasoil", "med_mogas"],
            },
            "models": [
                {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            "split_config": {"prop": 0.8},
        }
        ex = WorkflowExecutor(str(path), config, results_dir=tmp_path)
        formula = ex._create_formula({"formula": "target ~ ."}, preserve_dot=False)
        rhs = formula.split("~", 1)[1]
        assert "med_gasoil" in rhs and "med_mogas" in rhs
        assert "extra0" not in rhs
        assert "group" not in rhs

    def test_recipe_template_restricted_to_declared_predictors(self, tmp_path):
        """Recipe path: only declared predictors (plus intercept) appear in the
        fitted coefficients — not all 30+ wide-dataset columns."""
        path = _wide_csv(tmp_path)
        config = {
            "column_roles": {
                "target": "target",
                "date": "date",
                "group": "group",
                "predictors": ["med_gasoil", "med_mogas"],
            },
            "models": [
                {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            "recipes": [{"name": "r1", "formula": "target ~ .", "steps": []}],
            "split_config": {"prop": 0.8},
        }
        res = WorkflowExecutor(str(path), config, results_dir=tmp_path).execute()
        coefs = pd.DataFrame(res["coefficients"])
        assert "variable" in coefs.columns
        predictor_vars = {
            v for v in coefs["variable"].unique() if v not in ("(Intercept)", "Intercept")
        }
        assert predictor_vars == {"med_gasoil", "med_mogas"}, predictor_vars

    def test_recipe_dot_restricted_on_standard_nongrouped_fit_path(self, tmp_path):
        """Standard (non-grouped) fit path: a 'target ~ .' recipe must fit on
        ONLY the declared predictors.

        Regression for dot-formula-expansion-bypasses-predictor-allowlist: the
        recipe-template restriction in _create_recipe() only restricts the
        TEMPLATE, but Workflow.fit() bakes/molds '~ .' against the data passed to
        .fit().  On the *grouped* path the nested fitter happened to mask this;
        on the *non-grouped* standard path the full wide train_data re-expanded
        the dot to every column (92 coefs over 76 rows -> overfit). This config
        declares NO group, so it routes through the standard fit path that the
        prior tests never exercised.
        """
        path = _wide_csv(tmp_path, n=96, n_extra=88)  # ~90 cols, 76 train rows
        config = {
            "column_roles": {
                "target": "target",
                "date": "date",
                # No "group" -> forces the standard (non-nested) fit path.
                "predictors": ["med_gasoil", "med_mogas"],
            },
            "models": [
                {"name": "hr", "model_type": "huber_reg", "engine": "sklearn", "params": {}}
            ],
            "recipes": [
                {
                    "name": "r1",
                    "formula": "target ~ .",
                    # A step that selects all_numeric_predictors against the baked
                    # FULL frame is what re-admitted every column on the standard
                    # path (the recipe template restriction was bypassed at bake
                    # time). With the data-level allowlist enforced it sees only
                    # the two declared predictors.
                    "steps": [
                        {
                            "type": "step_normalize",
                            "params": {},
                            "columns": {"selector": "all_numeric_predictors"},
                        }
                    ],
                }
            ],
            "split_config": {"prop": 0.8},
        }
        res = WorkflowExecutor(str(path), config, results_dir=tmp_path).execute()
        coefs = pd.DataFrame(res["coefficients"])
        predictor_vars = {
            v for v in coefs["variable"].unique() if v not in ("(Intercept)", "Intercept")
        }
        # The dot must expand to exactly the two declared predictors, NOT the 88
        # extra columns that would saturate the fit (baseline produced ~90).
        assert predictor_vars == {"med_gasoil", "med_mogas"}, predictor_vars

    def test_overfit_resolved_by_predictor_restriction(self, tmp_path):
        """With predictors restricted, the linear fit is no longer saturated
        (train R^2 must not be a perfect 1.0 interpolation)."""
        path = _wide_csv(tmp_path, n=96, n_extra=88)  # wide: ~90 cols, 76 train rows
        config = {
            "column_roles": {
                "target": "target",
                "date": "date",
                "group": "group",
                "predictors": ["med_gasoil", "med_mogas"],
            },
            "models": [
                {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            "recipes": [{"name": "r1", "formula": "target ~ .", "steps": []}],
            "split_config": {"prop": 0.8},
        }
        res = WorkflowExecutor(str(path), config, results_dir=tmp_path).execute()
        stats = pd.DataFrame(res["stats"])
        r2_rows = stats[stats["metric"] == "r_squared"]["value"].astype(float)
        assert len(r2_rows) > 0
        # Not a degenerate perfect interpolation.
        assert (r2_rows < 0.999).all(), f"train R^2 still saturated: {r2_rows.tolist()}"

    def test_constant_column_dropped_from_dot_expansion(self, tmp_path):
        """The constant single-level 'group' column must never enter a '~ .'
        expansion (finding 20#2)."""
        path = _wide_csv(tmp_path)
        config = {
            # No declared predictors -> ~ . expands to all valid columns, but the
            # constant 'group' must still be excluded.
            "column_roles": {"target": "target", "date": "date"},
            "models": [
                {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            "split_config": {"prop": 0.8},
        }
        ex = WorkflowExecutor(str(path), config, results_dir=tmp_path)
        formula = ex._create_formula({"formula": "target ~ ."}, preserve_dot=False)
        rhs = formula.split("~", 1)[1]
        assert "group" not in rhs
        # constant column is reported by the helper
        assert "group" in ex._constant_columns()


# ---------------------------------------------------------------------------
# _parse_columns selector forwarding (findings 19#2, 38#2)
# ---------------------------------------------------------------------------


class TestParseColumnsSelectors:
    def test_predictor_and_outcome_selectors_distinguished(self, tmp_path):
        path = _simple_csv(tmp_path)
        config = {"column_roles": {"target": "target", "date": "date"}}
        ex = WorkflowExecutor(str(path), config, results_dir=tmp_path)

        pred_sel = ex._parse_columns({"selector": "all_numeric_predictors"})
        num_sel = ex._parse_columns({"selector": "all_numeric"})
        # Both resolve to distinct callables (not collapsed to None).
        assert callable(pred_sel)
        assert callable(num_sel)
        assert pred_sel is not num_sel

        # Outcome exclusion actually differs when resolved against data.
        df = pd.DataFrame({"target": [1.0, 2.0], "x1": [3.0, 4.0]})
        df.attrs["_recipe_outcome"] = "target"
        assert "target" not in pred_sel(df)
        assert "target" in num_sel(df)

    def test_unknown_selector_raises(self, tmp_path):
        path = _simple_csv(tmp_path)
        ex = WorkflowExecutor(
            str(path), {"column_roles": {"target": "target"}}, results_dir=tmp_path
        )
        with pytest.raises(ValueError, match="Unknown column selector"):
            ex._parse_columns({"selector": "definitely_not_a_selector"})

    def test_all_of_still_returns_explicit_list(self, tmp_path):
        path = _simple_csv(tmp_path)
        ex = WorkflowExecutor(
            str(path), {"column_roles": {"target": "target"}}, results_dir=tmp_path
        )
        assert ex._parse_columns({"all_of": ["x1", "x2"]}) == ["x1", "x2"]


# ---------------------------------------------------------------------------
# cv_results vs ranked_results (findings 05#2, 21#2)
# ---------------------------------------------------------------------------


class TestCvResultsHonesty:
    def test_cv_results_empty_when_no_cv(self, tmp_path):
        """cv.enabled=False, tuning=none -> cv_results MUST be empty; the
        train/test ranking goes to ranked_results."""
        path = _simple_csv(tmp_path)
        config = {
            "column_roles": {"target": "target", "date": "date", "predictors": ["x1", "x2"]},
            "models": [
                {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            "recipes": [{"name": "r1", "formula": "target ~ .", "steps": []}],
            "split_config": {"prop": 0.8},
            "cv": {"enabled": False, "type": "vfold_cv", "v": 3},
            "tuning": {"method": "none"},
        }
        res = WorkflowExecutor(str(path), config, results_dir=tmp_path).execute()
        assert res["cv_results"] == [], "cv_results must be empty when no CV ran"
        # The train/test ranking is preserved, just under the honest key.
        assert len(res["ranked_results"]) > 0

    def test_cv_results_populated_with_genuine_folds(self, tmp_path):
        """fit_resamples -> cv_results holds real fold-level metrics (mean/std/n),
        distinct from the train/test ranking."""
        path = _simple_csv(tmp_path)
        config = {
            "column_roles": {"target": "target", "date": "date", "predictors": ["x1", "x2"]},
            "models": [
                {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            "recipes": [{"name": "r1", "formula": "target ~ .", "steps": []}],
            "split_config": {"prop": 0.8},
            "cv": {"enabled": True, "type": "vfold_cv", "v": 3},
            "tuning": {"method": "fit_resamples"},
            "metrics": {"all": ["rmse", "mae"]},
        }
        res = WorkflowExecutor(str(path), config, results_dir=tmp_path).execute()
        assert len(res["cv_results"]) > 0
        cv_df = pd.DataFrame(res["cv_results"])
        # Genuine resampling output carries aggregation columns, NOT the
        # in-sample diagnostic columns (breusch_pagan_p, n_leaves, ...).
        assert "mean" in cv_df.columns or "metric" in cv_df.columns
        assert "breusch_pagan_p" not in cv_df.columns


# ---------------------------------------------------------------------------
# B3: test-horizon predictions routed to the `forecast` column
# ---------------------------------------------------------------------------


def _predictive_csv(tmp_path, n=120, seed=0):
    """Target genuinely driven by a predictor, so out-of-sample predictions on
    the held-out split are non-trivial (not a constant) and can be checked for
    real values in the `forecast` column."""
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rng.random(n) * 5
    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "target": 3.0 * x1 - 1.5 * x2 + rng.standard_normal(n) * 0.5 + 4.0,
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        }
    )
    path = tmp_path / "predictive.csv"
    df.to_csv(path, index=False)
    return path


class TestForecastColumnRouting:
    """B3: out-of-sample (test-split) predictions must populate the `forecast`
    column, not only `fitted`. The dashboard's forecast view and CSV export read
    `forecast`; before the fix it was empty on test rows (predictions landed only
    in `fitted`), so held-out forecasts were invisible downstream.

    Contract (py_parsnip extract_outputs docstring): fitted (training) /
    forecast (test).
    """

    def _run(self, tmp_path, recipe_steps=None):
        path = _predictive_csv(tmp_path)
        config = {
            "column_roles": {"target": "target", "date": "date", "predictors": ["x1", "x2"]},
            "models": [
                {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            "recipes": [{"name": "r1", "formula": "target ~ .", "steps": recipe_steps or []}],
            "split_config": {"prop": 0.8},
        }
        return WorkflowExecutor(str(path), config, results_dir=tmp_path).execute()

    def test_test_split_forecast_column_populated(self, tmp_path):
        """The test split must carry finite `forecast` values equal to the
        out-of-sample predictions (`fitted`)."""
        out = _outputs_df(self._run(tmp_path))
        assert "forecast" in out.columns
        test = out[out["split"] == "test"]
        assert len(test) > 0

        fc = pd.to_numeric(test["forecast"], errors="coerce")
        ft = pd.to_numeric(test["fitted"], errors="coerce")
        # forecast on the test split must NOT be all-NaN (the bug symptom)...
        assert fc.notna().sum() == len(test), (
            "test-split forecast column has NaNs — held-out predictions did not "
            "land in `forecast`"
        )
        # ...and must equal the out-of-sample predictions stored in `fitted`.
        assert np.allclose(fc.dropna().values, ft.dropna().values)
        # Genuine predictions, not a flat constant.
        assert fc.nunique() > 1

    def test_forecast_matches_residuals_on_test(self, tmp_path):
        """forecast == fitted on test, so residuals = actuals - forecast holds
        exactly (no fabricated/zeroed column)."""
        out = _outputs_df(self._run(tmp_path))
        test = out[out["split"] == "test"].copy()
        sub = (
            test[["actuals", "forecast", "residuals"]]
            .apply(pd.to_numeric, errors="coerce")
            .dropna()
        )
        assert len(sub) > 0
        expected = sub["actuals"] - sub["forecast"]
        assert float((expected - sub["residuals"]).abs().max()) < 1e-9

    def test_recipe_path_test_split_forecast_populated(self, tmp_path):
        """Same routing fix must hold when a recipe is present (recipe/standard
        path) — e.g. a normalize step on predictors."""
        out = _outputs_df(
            self._run(
                tmp_path,
                recipe_steps=[
                    {"type": "step_normalize", "columns": {"selector": "all_numeric_predictors"}}
                ],
            )
        )
        test = out[out["split"] == "test"]
        fc = pd.to_numeric(test["forecast"], errors="coerce")
        assert fc.notna().sum() == len(test)
        assert fc.nunique() > 1


# ---------------------------------------------------------------------------
# B5: PCA recipe keeps `fitted` on the raw outcome scale (no scale mismatch)
# ---------------------------------------------------------------------------


class TestPcaFittedScale:
    """B5: with a step_normalize + step_pca recipe, the PCA acts only on the
    PREDICTORS (all_numeric_predictors). The outcome is never transformed, so
    `fitted` stays on the raw target scale and tracks `actuals`. The old symptom
    was `fitted` on a normalized/centered scale while `actuals` stayed raw,
    depressing whole-frame corr to ~0.08 with residuals min ~-16.
    """

    def _run(self, tmp_path):
        path = _predictive_csv(tmp_path)
        config = {
            "column_roles": {"target": "target", "date": "date", "predictors": ["x1", "x2"]},
            "models": [
                {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            "recipes": [
                {
                    "name": "pca",
                    "formula": "target ~ .",
                    "steps": [
                        {
                            "type": "step_normalize",
                            "columns": {"selector": "all_numeric_predictors"},
                        },
                        {
                            "type": "step_pca",
                            "params": {"num_comp": 2},
                            "columns": {"selector": "all_numeric_predictors"},
                        },
                    ],
                }
            ],
            "split_config": {"prop": 0.8},
        }
        return WorkflowExecutor(str(path), config, results_dir=tmp_path).execute()

    def test_fitted_on_raw_outcome_scale(self, tmp_path):
        """fitted and actuals must share the raw outcome scale (centres close),
        not a normalized-vs-raw mismatch."""
        out = _outputs_df(self._run(tmp_path))
        a = pd.to_numeric(out["actuals"], errors="coerce")
        f = pd.to_numeric(out["fitted"], errors="coerce")
        m = a.notna() & f.notna()
        assert m.sum() > 0
        # Centres on the same scale: the gap is small relative to the spread,
        # not the ~target.mean() offset a normalized fitted would show.
        a_mean, f_mean = a[m].mean(), f[m].mean()
        assert abs(a_mean - f_mean) < a[m].std(), (
            f"fitted mean {f_mean:.3g} vs actuals mean {a_mean:.3g} — looks like a "
            f"scale mismatch (fitted on a different/normalized scale)"
        )

    def test_pca_whole_frame_corr_not_depressed(self, tmp_path):
        """Whole-frame corr(actuals, fitted) must reflect a real fit, not the
        ~0.08 the scale mismatch produced."""
        out = _outputs_df(self._run(tmp_path))
        a = pd.to_numeric(out["actuals"], errors="coerce")
        f = pd.to_numeric(out["fitted"], errors="coerce")
        m = a.notna() & f.notna()
        corr = float(np.corrcoef(a[m], f[m])[0, 1])
        assert math.isfinite(corr)
        assert corr > 0.5, f"corr={corr:.4f} depressed — PCA outcome-scale leak?"

    def test_pca_recipe_does_not_transform_outcome(self, tmp_path):
        """The PCA recipe (predictors-only selectors) must NOT be detected as an
        outcome transform — confirming fitted stays on the raw scale."""
        from py_workflows import Workflow
        from py_recipes import Recipe
        from py_parsnip.models.linear_reg import linear_reg

        path = _predictive_csv(tmp_path)
        df = pd.read_csv(path)
        train = df.iloc[:96].drop(columns=["date"])
        rec = (
            Recipe(formula="target ~ .", template=train)
            .step_normalize(columns=["x1", "x2"])
            .step_pca(columns=["x1", "x2"], num_comp=2)
        )
        fit = Workflow().add_recipe(rec).add_model(linear_reg(engine="sklearn")).fit(df.iloc[:96])
        assert we._outcome_is_transformed(fit, "target", df.iloc[:96]) is False
