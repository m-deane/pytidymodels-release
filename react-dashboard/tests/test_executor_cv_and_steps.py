"""Regression tests for GAP-02 (CV routing) and GAP-03/USE-01 (recipe steps)
in the dashboard workflow executor.

GAP-02: nested_cv / group_vfold_cv must route to the real rsample functions, and
genuinely unsupported modes (loo_cv/mc_cv/bootstrap) must raise a visible error
instead of silently downgrading to random vfold_cv(v=5).

GAP-03/USE-01: the six notebook steps (step_math_features, step_relative_features,
step_quantile_encode, step_optimal_bin, step_best_normalize, step_mrmr) must be
dispatched, and a configured step that cannot be constructed must hard-fail (or be
recorded as completed_with_errors) — never silently run a different recipe.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_rsample.vfold_cv import VFoldCV  # noqa: E402
from py_rsample.time_series_cv import TimeSeriesCV  # noqa: E402

import services.workflow_executor as we  # noqa: E402
from services.workflow_executor import (  # noqa: E402
    WorkflowExecutor,
    _coerce_slice_limit,
    _compute_expanded_test_metrics,
    should_run_cv_metrics,
)


def _write_csv(tmp_path, n=120, with_group=True, with_date=True):
    np.random.seed(0)
    data = {
        "x1": np.random.randn(n),
        "x2": np.random.rand(n) * 5,
        "y": np.random.randn(n) + 3,
    }
    if with_date:
        data["date"] = pd.date_range("2020-01-01", periods=n, freq="D")
    if with_group:
        data["grp"] = np.tile(["A", "B", "C"], n // 3 + 1)[:n]
    df = pd.DataFrame(data)
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


def _make_executor(tmp_path, config, **csv_kwargs):
    path = _write_csv(tmp_path, **csv_kwargs)
    return WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)


# ---------------------------------------------------------------------------
# GAP-02: CV routing
# ---------------------------------------------------------------------------


class TestCvRouting:
    def test_group_vfold_cv_routed(self, tmp_path):
        config = {
            "column_roles": {"target": "y", "date": "date", "group": "grp"},
            "cv": {"type": "group_vfold_cv", "v": 3},
        }
        ex = _make_executor(tmp_path, config)
        cv = ex._create_cv_splits()
        assert isinstance(cv, VFoldCV)

    def test_group_vfold_cv_without_group_raises(self, tmp_path):
        config = {
            "column_roles": {"target": "y", "date": "date"},
            "cv": {"type": "group_vfold_cv", "v": 3},
        }
        ex = _make_executor(tmp_path, config, with_group=False)
        with pytest.raises(ValueError, match="group column"):
            ex._create_cv_splits()

    def test_nested_cv_routed(self, tmp_path):
        config = {
            "column_roles": {"target": "y", "date": "date", "group": "grp"},
            "cv": {"type": "nested_cv", "initial": 20, "assess": 10},
        }
        ex = _make_executor(tmp_path, config)
        cv = ex._create_cv_splits()
        # time_series_nested_cv returns a dict {group -> TimeSeriesCV}
        assert isinstance(cv, dict)
        assert len(cv) >= 1

    def test_nested_cv_without_group_raises(self, tmp_path):
        config = {
            "column_roles": {"target": "y", "date": "date"},
            "cv": {"type": "nested_cv", "initial": 20, "assess": 10},
        }
        ex = _make_executor(tmp_path, config, with_group=False)
        with pytest.raises(ValueError, match="group column"):
            ex._create_cv_splits()

    @pytest.mark.parametrize("bad", ["loo_cv", "mc_cv", "bootstrap", "bootstraps"])
    def test_unsupported_cv_raises_not_silent_downgrade(self, tmp_path, bad):
        config = {
            "column_roles": {"target": "y", "date": "date", "group": "grp"},
            "cv": {"type": bad},
        }
        ex = _make_executor(tmp_path, config)
        with pytest.raises(ValueError, match="not supported"):
            ex._create_cv_splits()

    def test_unknown_cv_type_raises(self, tmp_path):
        config = {
            "column_roles": {"target": "y", "date": "date"},
            "cv": {"type": "totally_made_up_cv"},
        }
        ex = _make_executor(tmp_path, config)
        with pytest.raises(ValueError, match="Unknown CV type"):
            ex._create_cv_splits()

    def test_known_vfold_still_works(self, tmp_path):
        config = {
            "column_roles": {"target": "y"},
            "cv": {"type": "vfold_cv", "v": 4},
        }
        ex = _make_executor(tmp_path, config)
        cv = ex._create_cv_splits()
        assert isinstance(cv, VFoldCV)

    def test_per_group_group_vfold_cv_rejected(self, tmp_path):
        """I10: group_vfold_cv must NOT be built per single group.

        It is a WHOLE-DATASET split (it holds out entire groups per fold), so
        filtering the data to one group and asking for group_vfold_cv is
        meaningless. The previous code built a per-group ``VFoldCV`` here, which
        then crashed every fold inside ``fit_global_resamples`` with
        ``'VFoldCV' object has no attribute 'date_column'`` and silently dropped
        all CV metrics. The per-group builder must now raise loudly instead.
        """
        config = {
            "column_roles": {"target": "y", "date": "date", "group": "grp"},
            "cv": {"type": "group_vfold_cv", "v": 3},
        }
        ex = _make_executor(tmp_path, config)
        with pytest.raises(ValueError, match="whole-dataset split"):
            ex._create_per_group_cv_splits(ex.data, "grp")

    def test_per_group_vfold_cv_still_builds(self, tmp_path):
        """Plain per-group vfold_cv (a legitimate within-group random k-fold)
        must still be created — the I10 guard only rejects group_vfold_cv."""
        config = {
            "column_roles": {"target": "y", "date": "date", "group": "grp"},
            "cv": {"type": "vfold_cv", "v": 3},
        }
        ex = _make_executor(tmp_path, config)
        per_group = ex._create_per_group_cv_splits(ex.data, "grp")
        assert isinstance(per_group, dict)
        assert len(per_group) >= 1
        assert all(isinstance(cv, VFoldCV) for cv in per_group.values())


class TestGroupVfoldGlobalCvMetrics:
    """I10 regression: a global fit with cv.type='group_vfold_cv' must route to
    the STANDARD CV path and produce GENUINE per-fold CV metrics (stats rows
    tagged split=='cv'), not silently produce zero CV metrics.

    Before the fix the executor sent group_vfold_cv down the per-group path,
    where ``fit_global_resamples`` read ``cv_splits.date_column`` on a VFoldCV
    (which has no such attribute) and every group fold failed, leaving
    ``cv_results`` empty and no split=='cv' rows. This exercises the REAL
    executor end-to-end (real fit, real CV) — no mocks.
    """

    def _global_groupvfold_config(self):
        return {
            "column_roles": {
                "target": "y",
                "date": "date",
                "group": "grp",
                "predictors": ["x1", "x2"],
            },
            "recipes": [
                {"name": "formula", "formula": "y ~ x1 + x2", "steps": []},
            ],
            "models": [
                {
                    "name": "rf",
                    "model_type": "rand_forest",
                    "engine": "sklearn",
                    "params": {"trees": 30, "min_n": 3},
                }
            ],
            "workflow_set": {
                "mode": "cross",
                "fit_mode": "global",
                "per_group_prep": False,
            },
            "tuning": {"method": "fit_resamples"},
            "cv": {"type": "group_vfold_cv", "v": 3, "include_cv_metrics": True},
            "metrics": {"primary": "rmse", "all": ["rmse", "mae", "r_squared"]},
            "execution": {"n_jobs": 1, "generate_shap": False},
        }

    def test_global_group_vfold_cv_produces_authentic_cv_metrics(self, tmp_path):
        ex = _make_executor(tmp_path, self._global_groupvfold_config())
        results = ex.execute()

        assert results.get("status") == "completed", results.get("workflow_errors")

        stats = results.get("stats") or []
        cv_rows = [r for r in stats if str(r.get("split", "")).lower() == "cv"]
        # The bug produced ZERO split=='cv' rows; the fix yields genuine per-fold
        # CV metrics merged into stats.
        assert cv_rows, "expected genuine split=='cv' metric rows, got none"

        cv_metric_names = {str(r.get("metric", "")).lower() for r in cv_rows}
        # At least the core error metric must be present and finite.
        assert "rmse" in cv_metric_names
        finite_vals = [
            float(r["value"])
            for r in cv_rows
            if r.get("value") is not None
            and not (isinstance(r["value"], float) and np.isnan(r["value"]))
        ]
        assert finite_vals, "CV metric values must be finite, real numbers"
        # cv_results (rank-style fold output) must be non-empty too.
        assert results.get("cv_results"), "cv_results must be populated"


# ---------------------------------------------------------------------------
# GAP-03/USE-01: recipe step dispatch + hard-fail
# ---------------------------------------------------------------------------


def _recipe_config(step_type, params=None, columns=None):
    return {
        "name": "r1",
        "steps": [
            {"type": step_type, "params": params or {}, "columns": columns or {}},
        ],
    }


class TestRecipeStepDispatch:
    @pytest.mark.parametrize(
        "step_type,params,columns",
        [
            ("step_math_features", {"functions": ["mean"]}, {"all_of": ["x1", "x2"]}),
            (
                "step_relative_features",
                {"reference": "x2", "functions": ["ratio"]},
                {"all_of": ["x1"]},
            ),
            ("step_quantile_encode", {}, {"all_of": ["x1"]}),
            ("step_optimal_bin", {"max_n_bins": 3}, {"all_of": ["x1"]}),
            ("step_best_normalize", {}, {"all_of": ["x1"]}),
            ("step_mrmr", {"n_features": 1}, {"all_of": ["x1", "x2"]}),
        ],
    )
    def test_notebook_step_is_dispatched(self, tmp_path, step_type, params, columns):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(_recipe_config(step_type, params, columns))
        # The step must actually be added (not silently dropped) and no
        # construction error recorded.
        assert len(recipe.steps) == 1
        assert not getattr(ex, "_skipped_steps", [])

    def test_unknown_step_hard_fails(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        with pytest.raises(ValueError, match="Unknown recipe step type"):
            ex._create_recipe(_recipe_config("step_does_not_exist"))

    def test_relative_features_missing_reference_hard_fails(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        with pytest.raises(ValueError, match="reference"):
            ex._create_recipe(
                _recipe_config(
                    "step_relative_features", {"functions": ["ratio"]}, {"all_of": ["x1"]}
                )
            )

    def test_strict_mode_construction_failure_hard_fails(self, tmp_path, monkeypatch):
        """A configured step whose construction raises must hard-fail in strict
        mode (default) rather than silently running a different recipe."""
        config = {"column_roles": {"target": "y"}, "execution": {"strict_recipe_steps": True}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)

        with pytest.raises(ValueError, match="failed to construct|not available"):
            # step_math_features with an unknown function name raises during build
            ex._create_recipe(
                _recipe_config(
                    "step_math_features",
                    {"functions": ["not_a_real_function_xyz"]},
                    {"all_of": ["x2"]},
                )
            )

    def test_lenient_mode_records_completed_with_errors(self, tmp_path):
        """In lenient mode the construction failure is recorded (so the run can
        be marked completed_with_errors) instead of being silently dropped with
        no record."""
        config = {"column_roles": {"target": "y"}, "execution": {"strict_recipe_steps": False}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)

        recipe = ex._create_recipe(
            _recipe_config(
                "step_math_features",
                {"functions": ["not_a_real_function_xyz"]},
                {"all_of": ["x2"]},
            )
        )
        # Step was NOT silently added as if valid; the failure is recorded.
        assert getattr(ex, "_skipped_steps", []), "lenient failure must be recorded"
        assert ex._skipped_steps[0]["step"] == "step_math_features"


class TestGrangerAlphaForwarded:
    """Regression: the executor's step_select_granger dispatch branch must forward
    the catalog-supplied ``alpha`` to ``Recipe.step_select_granger`` instead of
    silently dropping it (which pinned every dashboard granger run to alpha=0.05).
    """

    def test_non_default_alpha_is_forwarded_to_step(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_select_granger",
                {"max_lag": 4, "alpha": 0.2},
                {"all_of": ["x1", "x2"]},
            )
        )
        # The granger step must actually be added (not dropped) ...
        assert len(recipe.steps) == 1
        granger = recipe.steps[0]
        assert type(granger).__name__ == "StepSelectGranger"
        # ... and it must carry the NON-DEFAULT alpha the catalog sent, proving
        # alpha was forwarded rather than silently dropped to the 0.05 default.
        assert granger.alpha == pytest.approx(0.2)
        assert granger.alpha != pytest.approx(0.05)
        # max_lag must also survive (coerced to int).
        assert granger.max_lag == 4

    def test_default_alpha_when_omitted(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_select_granger",
                {"max_lag": 5},
                {"all_of": ["x1", "x2"]},
            )
        )
        assert len(recipe.steps) == 1
        assert recipe.steps[0].alpha == pytest.approx(0.05)


class TestStepCutBreaksParsing:
    """Regression: the catalog's step_cut sends `breaks` as a CSV STRING
    ("0,10,50,100"), which used to fall into the `else` branch and silently
    degrade to a 4-bin quantile step_discretize, ignoring the user's explicit
    cut points and include_lowest entirely.
    """

    def test_csv_breaks_string_builds_a_real_step_cut(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_cut",
                {"breaks": "0,1,3,10", "include_lowest": False},
                {"all_of": ["x2"]},  # x2 = np.random.rand(n) * 5, always in [0, 5)
            )
        )
        assert len(recipe.steps) == 1
        step = recipe.steps[0]
        # Must be a real StepCut, NOT the discretize fallback.
        assert type(step).__name__ == "StepCut"
        assert step.breaks == {"x2": [0.0, 1.0, 3.0, 10.0]}
        assert step.include_lowest is False

    def test_integer_breaks_still_uses_discretize(self, tmp_path):
        """The legacy numeric-count path (a plain int, not the catalog's CSV
        string) must still route to step_discretize, unchanged."""
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_cut", {"breaks": 4}, {"all_of": ["x2"]})
        )
        assert len(recipe.steps) == 1
        assert type(recipe.steps[0]).__name__ == "StepDiscretize"


class TestNineDroppedInspectorParams:
    """Regression: 9 executor branches accepted a param the catalog's
    Inspector rendered but never forwarded it to the Recipe step, so the
    corresponding UI control silently no-op'd.
    """

    def test_step_h_stat_forwards_top_n_n_estimators_max_depth(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_h_stat",
                {"top_n": 3, "n_estimators": 50, "max_depth": 2},
                {"all_of": ["x1", "x2"]},
            )
        )
        step = recipe.steps[0]
        assert step.top_n == 3
        assert step.n_estimators == 50
        assert step.max_depth == 2

    def test_step_pvalue_forwards_model_type(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_pvalue", {"model_type": "linear"}, {"all_of": ["x1", "x2"]})
        )
        assert recipe.steps[0].model_type == "linear"

    def test_step_poly_forwards_include_interactions(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_poly", {"include_interactions": True}, {"all_of": ["x1", "x2"]})
        )
        assert recipe.steps[0].include_interactions is True

    def test_step_percentile_forwards_num_breaks(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_percentile", {"num_breaks": 20}, {"all_of": ["x1"]})
        )
        assert recipe.steps[0].num_breaks == 20

    def test_step_discretize_forwards_method(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_discretize", {"method": "uniform"}, {"all_of": ["x1"]})
        )
        assert recipe.steps[0].method == "uniform"

    def test_step_select_cointegration_forwards_alpha(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_select_cointegration", {"alpha": 0.2}, {"all_of": ["x1"]})
        )
        assert recipe.steps[0].alpha == pytest.approx(0.2)

    def test_step_select_stationary_forwards_alpha(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_select_stationary", {"alpha": 0.2}, {"all_of": ["x1"]})
        )
        assert recipe.steps[0].alpha == pytest.approx(0.2)

    def test_step_select_seasonal_forwards_threshold(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_select_seasonal", {"threshold": 0.5}, {"all_of": ["x1"]})
        )
        assert recipe.steps[0].threshold == pytest.approx(0.5)

    def test_step_select_psi_forwards_bins(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_select_psi", {"bins": 5}, {"all_of": ["x1"]})
        )
        assert recipe.steps[0].bins == 5


class TestGroupBySuffixKeepOriginalInplaceForwarded:
    """Regression: the dashboard review flagged step_lag/step_rolling/
    step_stationary's `group_by=` (panel-aware resets), step_stationary's
    `suffix=`/`keep_original=`, and the 5 value-changing transform steps'
    `inplace=` as never exposed by the executor -- the UI had no way to set
    them even though the library step accepts them.
    """

    def test_step_lag_forwards_group_by(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=True, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_lag", {"lags": "1", "group_by": "grp"}, {"all_of": ["x1"]})
        )
        assert recipe.steps[0].group_by == "grp"

    def test_step_rolling_forwards_group_by(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=True, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_rolling", {"window": 3, "group_by": "grp"}, {"all_of": ["x1"]}
            )
        )
        assert recipe.steps[0].group_by == "grp"

    def test_step_stationary_forwards_group_by_suffix_keep_original(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=True, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_stationary",
                {"group_by": "grp", "suffix": "_stat", "keep_original": False},
                {"all_of": ["x1"]},
            )
        )
        step = recipe.steps[0]
        assert step.group_by == "grp"
        assert step.suffix == "_stat"
        assert step.keep_original is False

    def test_step_stationary_suffix_none_string_becomes_none(self, tmp_path):
        """The catalog's 'blank or none = overwrite' UX sends the literal
        string 'none' -- must be coerced to a real None, not passed through
        as the literal suffix string 'none'."""
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_stationary", {"suffix": "none"}, {"all_of": ["x1"]})
        )
        assert recipe.steps[0].suffix is None

    @pytest.mark.parametrize(
        "step_type", ["step_log", "step_sqrt", "step_boxcox", "step_yeojohnson", "step_inverse"]
    )
    def test_value_transform_forwards_inplace(self, tmp_path, step_type):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config(step_type, {"inplace": True}, {"all_of": ["x2"]})
        )
        assert recipe.steps[0].inplace is True

    def test_step_vif_forwards_method(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_vif", {"method": "ts"}, {"all_of": ["x1", "x2"]})
        )
        assert recipe.steps[0].method == "ts"

    def test_step_vif_default_threshold_matches_library_default(self, tmp_path):
        """The executor previously hardcoded threshold=5.0 while both the
        library and the frontend catalog default to 10.0 -- silently pruning
        far more aggressively than the UI implied."""
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(_recipe_config("step_vif", {}, {"all_of": ["x1", "x2"]}))
        assert recipe.steps[0].threshold == pytest.approx(10.0)


class TestDeadCvSurfaced:
    """No-silent-fallback: when CV is requested (run_cv) but every fold fails, the
    executor must surface an explicit 'cv' workflow_error and report
    completed_with_errors — not a silent 'completed' with an empty cv_results the
    user cannot account for. Surfaced via combinatorial E2E fuzzing.
    """

    def _neg_target_csv(self, tmp_path, n=120):
        # y centred on 0 -> ~half the rows are negative, so poisson_reg
        # ("non-negative count outcomes") rejects every CV fold deterministically.
        np.random.seed(0)
        df = pd.DataFrame(
            {
                "x1": np.random.randn(n),
                "x2": np.random.rand(n) * 5,
                "y": np.random.randn(n),
                "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            }
        )
        path = tmp_path / "neg.csv"
        df.to_csv(path, index=False)
        return path

    def test_all_folds_failed_is_surfaced_not_silent(self, tmp_path):
        config = {
            "column_roles": {"target": "y", "date": "date", "predictors": ["x1", "x2"]},
            "recipes": [{"name": "f", "formula": "y ~ x1 + x2", "steps": []}],
            "models": [
                {"name": "p", "model_type": "poisson_reg", "engine": "statsmodels", "params": {}}
            ],
            "tuning": {"method": "fit_resamples"},
            "cv": {"type": "vfold_cv", "v": 3, "include_cv_metrics": True},
            "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
            "execution": {"n_jobs": 1, "generate_shap": False},
        }
        path = self._neg_target_csv(tmp_path)
        result = WorkflowExecutor(
            data_path=str(path), config=config, results_dir=tmp_path
        ).execute()

        # CV was requested but every fold failed -> no genuine fold metrics.
        assert not result.get(
            "cv_results"
        ), f"expected empty cv_results, got {len(result.get('cv_results') or [])}"
        # The dead CV is surfaced explicitly (this 'cv' error only exists because
        # of the no-silent-fallback guard) and the run is completed_with_errors.
        cv_errs = [e for e in (result.get("workflow_errors") or []) if e.get("wflow_id") == "cv"]
        assert cv_errs, f"dead CV not surfaced: {result.get('workflow_errors')}"
        assert "fold" in cv_errs[0]["error"].lower()
        assert result["status"] == "completed_with_errors"


# ---------------------------------------------------------------------------
# Section B (train/test split review 2026-06-27): slice_limit forwarding,
# enabled-gate fix, explicit-date split consumption, surfaced downgrade
# warnings, and isfinite metric masking.
# ---------------------------------------------------------------------------


class TestCoerceSliceLimit:
    """_coerce_slice_limit normalizes the frontend's walk-forward `slices`
    value into time_series_cv's slice_limit: positive int passes through,
    everything else (None/blank/0/negative/garbage) collapses to None ("all
    folds"), never a misleading 0-fold cap."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            (3, 3),
            ("4", 4),
            (None, None),
            ("", None),
            (0, None),
            (-2, None),
            ("not_a_number", None),
            (5.0, 5),
        ],
    )
    def test_coerce(self, raw, expected):
        assert _coerce_slice_limit(raw) == expected


class TestSliceLimitForwarding:
    """The walk-forward "Number of Slices" control (cv.slices) must cap the
    number of folds time_series_cv builds. Before the fix slice_limit was never
    passed and the backend always generated all computable folds."""

    def test_time_series_cv_respects_slices(self, tmp_path):
        # 120 daily rows, initial=20 + assess=10 -> 10 computable folds; slices=3
        # must cap to 3.
        config = {
            "column_roles": {"target": "y", "date": "date"},
            "cv": {
                "type": "time_series_cv",
                "initial": 20,
                "assess": 10,
                "skip": 0,
                "slices": 3,
            },
        }
        ex = _make_executor(tmp_path, config, with_group=False)
        cv = ex._create_cv_splits()
        assert isinstance(cv, TimeSeriesCV)
        assert len(cv) == 3

    def test_time_series_cv_all_folds_when_slices_absent(self, tmp_path):
        config = {
            "column_roles": {"target": "y", "date": "date"},
            "cv": {"type": "time_series_cv", "initial": 20, "assess": 10, "skip": 0},
        }
        ex = _make_executor(tmp_path, config, with_group=False)
        cv_all = ex._create_cv_splits()
        assert isinstance(cv_all, TimeSeriesCV)
        # No slice_limit -> all computable folds (> the capped count above).
        assert len(cv_all) > 3

    def test_sliding_window_respects_slices(self, tmp_path):
        config = {
            "column_roles": {"target": "y", "date": "date"},
            "cv": {
                "type": "sliding_window",
                "initial": 20,
                "assess": 10,
                "skip": 0,
                "slices": 2,
            },
        }
        ex = _make_executor(tmp_path, config, with_group=False)
        cv = ex._create_cv_splits()
        assert isinstance(cv, TimeSeriesCV)
        assert cv.cumulative is False
        assert len(cv) == 2

    def test_per_group_time_series_cv_respects_slices(self, tmp_path):
        config = {
            "column_roles": {"target": "y", "date": "date", "group": "grp"},
            "cv": {
                "type": "time_series_cv",
                "initial": 10,
                "assess": 4,
                "skip": 0,
                "slices": 2,
            },
        }
        ex = _make_executor(tmp_path, config)
        per_group = ex._create_per_group_cv_splits(ex.data, "grp")
        assert per_group, "expected per-group CV objects"
        for cv in per_group.values():
            assert isinstance(cv, TimeSeriesCV)
            assert len(cv) <= 2


class TestShouldRunCvMetricsEnabledGate:
    """A walk-forward-only run (cv.type='time_series_cv', no tuning) must still
    validate. The gate now returns True when the type is time_series_cv even if
    the explicit `enabled` flag is absent."""

    def test_time_series_cv_type_enables_without_flag(self):
        assert should_run_cv_metrics({"type": "time_series_cv"}, has_tunable_params=False) is True

    def test_explicit_enabled_true_still_runs(self):
        assert (
            should_run_cv_metrics(
                {"type": "time_series_cv", "enabled": True}, has_tunable_params=False
            )
            is True
        )

    def test_explicit_enabled_false_hard_override(self):
        # enabled:False must win even for time_series_cv.
        assert (
            should_run_cv_metrics(
                {"type": "time_series_cv", "enabled": False}, has_tunable_params=False
            )
            is False
        )

    def test_vfold_without_optin_still_skips(self):
        # Non-time-series CV with no tunables / opt-in stays fast (skips).
        assert should_run_cv_metrics({"type": "vfold_cv"}, has_tunable_params=False) is False

    def test_no_type_skips(self):
        assert should_run_cv_metrics({}, has_tunable_params=False) is False


class TestExplicitDateSplitConsumption:
    """Explicit train/test date boundaries from the split panel must be honoured
    end-to-end (req1). Before the fix they were silently dropped and a proportion
    split ran instead."""

    def _explicit_date_config(self):
        return {
            "column_roles": {
                "target": "y",
                "date": "date",
                "predictors": ["x1", "x2"],
            },
            "recipes": [{"name": "f", "formula": "y ~ x1 + x2", "steps": []}],
            "models": [
                {"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            # 120 daily rows from 2020-01-01. Train Jan+Feb, test March.
            "split_config": {
                "type": "initial_time_split",
                "train_start": "2020-01-01",
                "train_end": "2020-02-29",
                "test_start": "2020-03-01",
                "test_end": "2020-03-31",
            },
            "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
            "execution": {"n_jobs": 1, "generate_shap": False},
        }

    def test_explicit_dates_produce_dated_train_test(self, tmp_path):
        ex = _make_executor(tmp_path, self._explicit_date_config(), with_group=False)
        # Drive the real split by invoking the library directly with the same
        # consumption path the executor uses; assert the boundaries are honoured.
        from py_rsample import initial_time_split

        split = initial_time_split(
            ex.data,
            date_column="date",
            train_start="2020-01-01",
            train_end="2020-02-29",
            test_start="2020-03-01",
            test_end="2020-03-31",
            target="y",
        )
        train = split.training()
        test = split.testing()
        # Train ends in February, test starts in March -> explicit boundaries.
        assert train["date"].max() <= pd.Timestamp("2020-02-29")
        assert test["date"].min() >= pd.Timestamp("2020-03-01")
        assert test["date"].max() <= pd.Timestamp("2020-03-31")

    def test_executor_honours_explicit_dates_end_to_end(self, tmp_path):
        ex = _make_executor(tmp_path, self._explicit_date_config(), with_group=False)
        result = ex.execute()
        assert result.get("status") in ("completed", "completed_with_errors"), result.get(
            "workflow_errors"
        )
        # No downgrade warning should be surfaced (a date column exists).
        warnings_out = (result.get("metadata") or {}).get("warnings") or []
        assert not any("explicit" in w.lower() for w in warnings_out), warnings_out
        # Test rows must reflect the March window, not a 80/20 proportion tail.
        outputs = result.get("outputs") or []
        test_dates = [
            pd.Timestamp(r["date"])
            for r in outputs
            if str(r.get("split", "")).lower() == "test" and r.get("date") is not None
        ]
        assert test_dates, "expected dated test outputs"
        assert min(test_dates) >= pd.Timestamp("2020-03-01")
        assert max(test_dates) <= pd.Timestamp("2020-03-31")

    def test_random_split_type_routes_to_initial_split(self, tmp_path):
        # split_config.type='initial_split' must route to the random/positional
        # initial_split path (date_column NOT forwarded), not the time path.
        # py_rsample's initial_split is a positional split that does NOT enforce
        # ascending-date sorting, whereas the time path raises on unsorted dates.
        # Build a dataset whose dates are out of order to make the routing
        # observable: initial_split tolerates it; the time path would raise.
        np.random.seed(1)
        n = 120
        df = pd.DataFrame(
            {
                "x1": np.random.randn(n),
                "x2": np.random.rand(n) * 5,
                "y": np.random.randn(n) + 3,
                # Deliberately UNSORTED dates (descending).
                "date": pd.date_range("2020-01-01", periods=n, freq="D")[::-1],
            }
        )
        path = tmp_path / "unsorted.csv"
        df.to_csv(path, index=False)

        config = {
            "column_roles": {"target": "y", "date": "date", "predictors": ["x1", "x2"]},
            "recipes": [{"name": "f", "formula": "y ~ x1 + x2", "steps": []}],
            "models": [
                {"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            "split_config": {"type": "initial_split", "prop": 0.7},
            "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
            "execution": {"n_jobs": 1, "generate_shap": False},
        }
        ex = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
        # The random/positional split path tolerates unsorted dates, so the run
        # completes. (The chronological path would raise "not sorted in
        # ascending order" — proving initial_split was selected, not the time
        # split.)
        result = ex.execute()
        assert result.get("status") in ("completed", "completed_with_errors"), result.get(
            "workflow_errors"
        )
        outputs = result.get("outputs") or []
        n_train = sum(1 for r in outputs if str(r.get("split", "")).lower() == "train")
        n_test = sum(1 for r in outputs if str(r.get("split", "")).lower() == "test")
        assert n_train > 0 and n_test > 0


class TestSurfacedDowngradeWarnings:
    """Silent downgrades (missing date column, unusable explicit dates) must be
    surfaced to the user via metadata['warnings'], not just logged."""

    def test_walk_forward_without_date_column_surfaces_warning(self, tmp_path):
        config = {
            "column_roles": {"target": "y"},
            "cv": {"type": "time_series_cv", "initial": 20, "assess": 10, "slices": 3},
        }
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        cv = ex._create_cv_splits()
        # Downgraded to vfold_cv (not chronological) ...
        assert isinstance(cv, VFoldCV)
        # ... and the downgrade is recorded for surfacing.
        assert ex._run_warnings, "missing-date walk-forward downgrade must be surfaced"
        assert any("date column" in w.lower() for w in ex._run_warnings)

    def test_explicit_dates_without_date_column_surfaces_warning(self, tmp_path):
        config = {
            "column_roles": {"target": "y", "predictors": ["x1", "x2"]},
            "recipes": [{"name": "f", "formula": "y ~ x1 + x2", "steps": []}],
            "models": [
                {"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            "split_config": {
                "type": "initial_time_split",
                "train_start": "2020-01-01",
                "train_end": "2020-02-29",
                "test_start": "2020-03-01",
                "test_end": "2020-03-31",
            },
            "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
            "execution": {"n_jobs": 1, "generate_shap": False},
        }
        # No date column in the data -> explicit dates cannot be applied.
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        result = ex.execute()
        warnings_out = (result.get("metadata") or {}).get("warnings") or []
        assert any(
            "explicit" in w.lower() and "date column" in w.lower() for w in warnings_out
        ), warnings_out

    def test_run_warning_deduplicates(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        ex._add_run_warning("same message")
        ex._add_run_warning("same message")
        ex._add_run_warning("other message")
        assert ex._run_warnings == ["same message", "other message"]


class TestExpandedTestMetricsIsfiniteMasking:
    """_compute_expanded_test_metrics must drop +/-inf (not just NaN) rows so an
    inf prediction cannot poison test RMSE/MAE into inf."""

    def test_inf_prediction_is_masked(self):
        y_true = pd.Series([1.0, 2.0, 3.0, 4.0])
        y_pred = pd.Series([1.1, 2.1, np.inf, 4.1])
        metrics = _compute_expanded_test_metrics(y_true, y_pred, "wf")
        assert "test_rmse" in metrics
        assert np.isfinite(metrics["test_rmse"])
        # RMSE over the 3 finite rows (residuals ~0.1 each).
        assert metrics["test_rmse"] == pytest.approx(0.1, abs=1e-6)

    def test_nan_still_masked(self):
        y_true = pd.Series([1.0, 2.0, np.nan, 4.0])
        y_pred = pd.Series([1.1, 2.1, 3.1, 4.1])
        metrics = _compute_expanded_test_metrics(y_true, y_pred, "wf")
        assert np.isfinite(metrics["test_rmse"])
        assert metrics["test_rmse"] == pytest.approx(0.1, abs=1e-6)

    def test_all_nonfinite_returns_empty_metrics(self):
        y_true = pd.Series([np.inf, np.nan])
        y_pred = pd.Series([1.0, 2.0])
        metrics = _compute_expanded_test_metrics(y_true, y_pred, "wf")
        # No finite rows -> no test_rmse key (early-return path).
        assert "test_rmse" not in metrics
        assert metrics["wflow_id"] == "wf"
