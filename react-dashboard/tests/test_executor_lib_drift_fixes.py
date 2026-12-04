"""Regression tests for confirmed library<->dashboard drift findings.

These cover the dashboard-backend fixes for:

PM-01  step_woe  — was dispatched without the required `outcome` (TypeError).
PM-02  step_dt_features — was dispatched with a bogus `features=` kwarg and no
       required `outcome` (TypeError).
PM-03  step_dt_discretiser — was dispatched with a bogus `period=` kwarg and no
       required `outcome` (TypeError).
PM-04  step_weight_time_decay — was dispatched with non-existent `columns`/`decay`
       kwargs and no required `date_col` (TypeError).
PM-05  step_clean_anomalies — was dispatched with a non-existent `columns` kwarg,
       no required `date_column`, and an invalid method default 'iqr' (TypeError).
PM-06  step_log — forwarded a STRING base ('natural'/'10'/'2') to a float param
       (TypeError in np.log).
PM-08  step_deseasonalize / step_best_lag — UI model/method/test selections were
       silently dropped (library defaults used).

LCA-01 / LCA-02 / LCA-03  per-group nested CV — the per-group builder passed
       group_col=None and the wrong return shape (silent metric loss), did not
       recognise the frontend's 'nested_cv' spelling, and lacked a date-column
       None-guard.

LCA-04  VintageCV — route used the deprecated `date_col=` alias (no longer in
       the backend call site; covered indirectly via the signature assertion).

WC-01  WorkflowSetConfig — per_group_prep / min_group_size / flatten_folds /
       pre_prep_recipes were silently stripped by Pydantic on model_dump().
WC-02  ExecutionConfig — conformal_alpha / conformal_method / verbose /
       suppress_warnings / show_progress were silently stripped.

Every assertion uses the REAL library / executor — no mocks, no stubbed results.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_rsample.time_series_cv import TimeSeriesCV  # noqa: E402

from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _write_csv(tmp_path, n=150, with_group=True, with_date=True, binary_y=False):
    rng = np.random.default_rng(0)
    data = {
        "x1": rng.normal(0, 1, n),
        "x2": rng.random(n) * 5 + 0.1,  # strictly positive for log
    }
    if binary_y:
        data["y"] = rng.integers(0, 2, n)
    else:
        data["y"] = rng.normal(0, 1, n).cumsum() + 50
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


def _recipe_config(step_type, params=None, columns=None):
    return {
        "name": "r1",
        "steps": [
            {"type": step_type, "params": params or {}, "columns": columns or {}},
        ],
    }


# ---------------------------------------------------------------------------
# PM-01..06, PM-08: recipe-step dispatch must build, not raise TypeError
# ---------------------------------------------------------------------------


class TestSupervisedStepDispatch:
    def _strict_config(self, **roles):
        cr = {"target": "y"}
        cr.update(roles)
        return {"column_roles": cr, "execution": {"strict_recipe_steps": True}}

    def test_pm01_step_woe_builds_with_outcome(self, tmp_path):
        # Previously TypeError: missing required positional 'outcome'.
        config = self._strict_config()
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False, binary_y=True)
        recipe = ex._create_recipe(
            _recipe_config("step_woe", {"min_bin_size": 5}, {"all_of": ["x1"]})
        )
        assert len(recipe.steps) == 1
        assert not getattr(ex, "_skipped_steps", [])

    def test_pm02_step_dt_features_builds(self, tmp_path):
        # Previously TypeError: unexpected keyword argument 'features'.
        config = self._strict_config()
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_dt_features", {"cv": 3, "regression": True}, {"all_of": ["x1"]})
        )
        assert len(recipe.steps) == 1
        assert not getattr(ex, "_skipped_steps", [])

    def test_pm03_step_dt_discretiser_builds(self, tmp_path):
        # Previously TypeError: unexpected keyword argument 'period'.
        config = self._strict_config()
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_dt_discretiser", {"cv": 3, "regression": True}, {"all_of": ["x1"]})
        )
        assert len(recipe.steps) == 1
        assert not getattr(ex, "_skipped_steps", [])

    def test_pm04_step_weight_time_decay_builds(self, tmp_path):
        # Previously TypeError: unexpected keyword argument 'columns'.
        config = self._strict_config(date="date")
        ex = _make_executor(tmp_path, config)
        recipe = ex._create_recipe(
            _recipe_config("step_weight_time_decay", {"decay": 0.1, "method": "exponential"})
        )
        assert len(recipe.steps) == 1
        assert not getattr(ex, "_skipped_steps", [])

    def test_pm04_step_weight_time_decay_skips_without_date(self, tmp_path):
        # No date role -> explicit recorded skip (NOT a silent TypeError swallow).
        config = self._strict_config()
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(_recipe_config("step_weight_time_decay", {"decay": 0.1}))
        assert len(recipe.steps) == 0
        skipped = getattr(ex, "_skipped_steps", [])
        assert any(s["step"] == "step_weight_time_decay" for s in skipped)

    def test_pm05_step_clean_anomalies_builds(self, tmp_path):
        # Previously TypeError: unexpected keyword argument 'columns' + invalid 'iqr'.
        config = self._strict_config(date="date")
        ex = _make_executor(tmp_path, config)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_clean_anomalies",
                {"method": "stl", "decomp": "additive", "max_anomalies": 0.2},
                {"all_of": ["x2"]},
            )
        )
        assert len(recipe.steps) == 1
        assert not getattr(ex, "_skipped_steps", [])

    def test_pm05_step_clean_anomalies_skips_without_date(self, tmp_path):
        config = self._strict_config()
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_clean_anomalies", {"method": "stl"}, {"all_of": ["x2"]})
        )
        assert len(recipe.steps) == 0
        skipped = getattr(ex, "_skipped_steps", [])
        assert any(s["step"] == "step_clean_anomalies" for s in skipped)

    @pytest.mark.parametrize(
        "ui_base,expected",
        [
            ("natural", math.e),
            ("10", 10.0),
            ("2", 2.0),
        ],
    )
    def test_pm06_step_log_string_base_maps_to_float(self, tmp_path, ui_base, expected):
        # Previously TypeError: ufunc 'log' not supported for the input types.
        config = self._strict_config()
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config("step_log", {"base": ui_base, "offset": 0}, {"all_of": ["x2"]})
        )
        assert len(recipe.steps) == 1
        assert not getattr(ex, "_skipped_steps", [])
        # The constructed step must carry the numeric base, not the UI string.
        log_step = recipe.steps[0]
        assert pytest.approx(getattr(log_step, "base")) == expected

    def test_pm08_step_deseasonalize_forwards_model_method(self, tmp_path):
        config = self._strict_config()
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_deseasonalize",
                {"period": 7, "model": "multiplicative", "method": "stl"},
                {"all_of": ["x2"]},
            )
        )
        assert len(recipe.steps) == 1
        step = recipe.steps[0]
        assert getattr(step, "model") == "multiplicative"
        assert getattr(step, "method") == "stl"

    def test_pm08_step_best_lag_forwards_test(self, tmp_path):
        config = self._strict_config()
        ex = _make_executor(tmp_path, config, with_group=False, with_date=False)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_best_lag",
                {"max_lag": 5, "test": "ssr_chi2test"},
                {"all_of": ["x1"]},
            )
        )
        assert len(recipe.steps) == 1
        assert getattr(recipe.steps[0], "test") == "ssr_chi2test"


# ---------------------------------------------------------------------------
# LCA-01 / LCA-02 / LCA-03: per-group nested CV
# ---------------------------------------------------------------------------


class TestPerGroupNestedCv:
    def test_lca01_nested_cv_returns_single_ts_cv_per_group(self, tmp_path):
        """time_series_nested_cv spelling, already-group-filtered: each group
        value must be a single TimeSeriesCV (the shape fit_nested_resamples
        expects), not a nested dict, and must NOT raise/silently drop."""
        config = {
            "column_roles": {"target": "y", "date": "date", "group": "grp"},
            "cv": {"type": "time_series_nested_cv", "initial": 20, "assess": 10},
        }
        ex = _make_executor(tmp_path, config)
        cv_by_group = ex._create_per_group_cv_splits(ex.data, "grp")
        assert len(cv_by_group) >= 1, "per-group nested CV silently produced nothing"
        for grp, cv in cv_by_group.items():
            assert isinstance(
                cv, TimeSeriesCV
            ), f"group {grp}: expected single TimeSeriesCV, got {type(cv)}"

    def test_lca02_frontend_nested_cv_spelling_recognised(self, tmp_path):
        """The frontend sends 'nested_cv'; the per-group builder must accept it
        (previously fell through to the else-branch ValueError, silently
        dropping all per-group nested CV metrics)."""
        config = {
            "column_roles": {"target": "y", "date": "date", "group": "grp"},
            "cv": {"type": "nested_cv", "initial": 20, "assess": 10},
        }
        ex = _make_executor(tmp_path, config)
        cv_by_group = ex._create_per_group_cv_splits(ex.data, "grp")
        assert len(cv_by_group) >= 1
        for cv in cv_by_group.values():
            assert isinstance(cv, TimeSeriesCV)

    def test_lca03_nested_cv_without_date_falls_back_to_vfold(self, tmp_path):
        """Time-series per-group CV with no resolvable date column must fall back
        to vfold_cv per group (matching the standard path) rather than letting a
        missing-date error be silently swallowed downstream."""
        from py_rsample.vfold_cv import VFoldCV

        config = {
            "column_roles": {"target": "y", "group": "grp"},  # no date role
            "cv": {"type": "nested_cv", "initial": 20, "assess": 10},
        }
        ex = _make_executor(tmp_path, config, with_date=False)
        cv_by_group = ex._create_per_group_cv_splits(ex.data, "grp")
        assert len(cv_by_group) >= 1
        for cv in cv_by_group.values():
            assert isinstance(cv, VFoldCV)


# ---------------------------------------------------------------------------
# LCA-04: VintageCV preferred date_column keyword (no DeprecationWarning)
# ---------------------------------------------------------------------------


class TestVintageDateColumnKeyword:
    def test_lca04_vintage_cv_accepts_date_column_no_warning(self):
        """The backtest routes now pass date_column=; constructing VintageCV that
        way must not emit a DeprecationWarning (the deprecated alias did)."""
        import warnings

        from py_backtest.vintage_cv import VintageCV

        rng = np.random.default_rng(1)
        n = 60
        df = pd.DataFrame(
            {
                "date": pd.date_range("2021-01-01", periods=n, freq="D"),
                "as_of": pd.date_range("2021-01-01", periods=n, freq="D"),
                "y": rng.normal(0, 1, n),
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            # date_column= (preferred) must NOT raise the DeprecationWarning.
            VintageCV(
                data=df,
                as_of_col="as_of",
                date_column="date",
                initial=20,
                assess=10,
            )


# ---------------------------------------------------------------------------
# WC-01 / WC-02: Pydantic config retention
# ---------------------------------------------------------------------------


class TestPydanticConfigRetention:
    def test_wc01_workflowset_advanced_fields_survive_model_dump(self):
        from api.routes.workflow import WorkflowSetConfig

        cfg = WorkflowSetConfig(
            mode="cross",
            fit_mode="nested",
            group_column="store",
            per_group_prep=True,
            pre_prep_recipes=True,
            min_group_size=50,
            flatten_folds=True,
            allow_pooled_fallback=True,
        )
        dumped = cfg.model_dump()
        assert dumped["per_group_prep"] is True
        assert dumped["pre_prep_recipes"] is True
        assert dumped["min_group_size"] == 50
        assert dumped["flatten_folds"] is True
        assert dumped["allow_pooled_fallback"] is True

    def test_wc01_defaults_match_executor_fallbacks(self):
        from api.routes.workflow import WorkflowSetConfig

        dumped = WorkflowSetConfig(mode="cross", fit_mode="standard").model_dump()
        # POLICY (2026-06-04): per_group_prep defaults TRUE (per-group recipe prep
        # so group statistics never leak across series); matches the executor fallback.
        assert dumped["per_group_prep"] is True
        assert dumped["pre_prep_recipes"] is False
        assert dumped["min_group_size"] == 30
        assert dumped["flatten_folds"] is False
        assert dumped["allow_pooled_fallback"] is False

    def test_wc02_execution_advanced_fields_survive_model_dump(self):
        from api.routes.workflow import ExecutionConfig

        cfg = ExecutionConfig(
            n_jobs=4,
            random_seed=42,
            conformal_alpha=0.1,
            conformal_method="split",
            conformal_alphas=[0.05, 0.1, 0.2],
            verbose=True,
            suppress_warnings=False,
            show_progress=True,
            strict_recipe_steps=False,
        )
        dumped = cfg.model_dump()
        assert dumped["conformal_alpha"] == 0.1
        assert dumped["conformal_method"] == "split"
        assert dumped["conformal_alphas"] == [0.05, 0.1, 0.2]
        assert dumped["verbose"] is True
        assert dumped["suppress_warnings"] is False
        assert dumped["show_progress"] is True
        assert dumped["strict_recipe_steps"] is False

    def test_wc02_defaults_match_executor_fallbacks(self):
        from api.routes.workflow import ExecutionConfig

        dumped = ExecutionConfig().model_dump()
        assert dumped["conformal_alpha"] == 0.05
        assert dumped["conformal_method"] == "auto"
        assert dumped["verbose"] is True
        assert dumped["suppress_warnings"] is False
        assert dumped["show_progress"] is False
        assert dumped["strict_recipe_steps"] is True
