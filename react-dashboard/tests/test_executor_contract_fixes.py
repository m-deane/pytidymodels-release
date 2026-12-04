"""Regression tests for the B1 executor-contract fixes (dashboard review
2026-07-02, findings C1/C2/C3/C7/C8/C10).

Each test exercises the real executor code (only file I/O is faked via a tiny
on-disk CSV), asserting the run-payload contract between the frontend and the
executor is honoured:

- C1  step_rolling: the UI sends `stats` as a comma-joined string; the executor
      must CSV-parse it into a list (like the adjacent step_ewm/step_expanding
      branches) so StepRolling never iterates the string char-by-char.
- C2  _parse_columns: explicit user picks arrive as {"columns": [...]}
      (serializeStepColumns.ts); the executor must honour them so the fitted
      recipe matches the bake preview.
- C3  _apply_nan_handling: the nan_handling config must actually execute the
      declared strategy when enabled, and be a clean no-op otherwise (including
      the Optional-field-serialised-as-None contract from WorkflowConfig).
- C7  _resolve_primary_metric: metrics.primary must win over metrics.all[0]
      when set and valid.
- C8  should_run_cv_metrics: CV-metrics opt-in must follow the PR #88
      walk-forward-only rule and consume cv.enabled / cv.include_cv_metrics.
- C10 requirements.txt must declare pydantic-settings (config.py imports it).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import (  # noqa: E402
    WorkflowExecutor,
    should_run_cv_metrics,
)


def _write_csv(tmp_path, n=12):
    """Minimal CSV so WorkflowExecutor can be constructed."""
    df = pd.DataFrame(
        {
            "x1": np.arange(n, dtype=float),
            "x2": np.arange(n, dtype=float) + 1,
            "y": np.arange(n, dtype=float) + 3,
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


def _make_executor(tmp_path, config=None):
    path = _write_csv(tmp_path)
    return WorkflowExecutor(
        data_path=str(path), config=config or {}, results_dir=tmp_path
    )


def _rolling_step(recipe):
    """Return the built StepRolling instance from a recipe (or None)."""
    for step in recipe.steps:
        if type(step).__name__ == "StepRolling":
            return step
    return None


# ---------------------------------------------------------------------------
# C1 — step_rolling stats string is CSV-parsed into a list
# ---------------------------------------------------------------------------


class TestStepRollingStatsParse:
    def test_comma_string_becomes_list(self, tmp_path):
        ex = _make_executor(
            tmp_path, {"column_roles": {"target": "y", "date": "date"}}
        )
        recipe = ex._create_recipe(
            {
                "steps": [
                    {
                        "type": "step_rolling",
                        "params": {"stats": "mean,std", "window": 3},
                        "columns": {"columns": ["x1"]},
                    }
                ]
            }
        )
        step = _rolling_step(recipe)
        assert step is not None
        assert step.stats == ["mean", "std"]

    def test_whitespace_padded_string_tolerated(self, tmp_path):
        ex = _make_executor(
            tmp_path, {"column_roles": {"target": "y", "date": "date"}}
        )
        recipe = ex._create_recipe(
            {
                "steps": [
                    {
                        "type": "step_rolling",
                        "params": {"stats": " mean , std ", "window": 3},
                        "columns": {"columns": ["x1"]},
                    }
                ]
            }
        )
        step = _rolling_step(recipe)
        assert step is not None
        assert step.stats == ["mean", "std"]

    def test_single_stat_string(self, tmp_path):
        """The catalog default that used to crash the run: stats='mean'."""
        ex = _make_executor(
            tmp_path, {"column_roles": {"target": "y", "date": "date"}}
        )
        recipe = ex._create_recipe(
            {
                "steps": [
                    {
                        "type": "step_rolling",
                        "params": {"stats": "mean", "window": 3},
                        "columns": {"columns": ["x1"]},
                    }
                ]
            }
        )
        step = _rolling_step(recipe)
        assert step is not None
        # Must be a one-element LIST, not the string "mean" iterated char-by-char.
        assert step.stats == ["mean"]

    def test_none_stats_falls_back_to_default(self, tmp_path):
        """stats absent -> None passthrough -> StepRolling default ['mean']."""
        ex = _make_executor(
            tmp_path, {"column_roles": {"target": "y", "date": "date"}}
        )
        recipe = ex._create_recipe(
            {
                "steps": [
                    {
                        "type": "step_rolling",
                        "params": {"window": 3},
                        "columns": {"columns": ["x1"]},
                    }
                ]
            }
        )
        step = _rolling_step(recipe)
        assert step is not None
        assert step.stats == ["mean"]

    def test_list_passes_through_unchanged(self, tmp_path):
        ex = _make_executor(
            tmp_path, {"column_roles": {"target": "y", "date": "date"}}
        )
        recipe = ex._create_recipe(
            {
                "steps": [
                    {
                        "type": "step_rolling",
                        "params": {"stats": ["mean", "min"], "window": 3},
                        "columns": {"columns": ["x1"]},
                    }
                ]
            }
        )
        step = _rolling_step(recipe)
        assert step is not None
        assert step.stats == ["mean", "min"]

    def test_recipe_preps_without_char_iteration_crash(self, tmp_path):
        """End-to-end: the previously-crashing default now preps cleanly and
        builds real rolling feature columns (no 'Unsupported rolling stat(s)')."""
        ex = _make_executor(
            tmp_path, {"column_roles": {"target": "y", "date": "date"}}
        )
        recipe = ex._create_recipe(
            {
                "steps": [
                    {
                        "type": "step_rolling",
                        "params": {"stats": "mean,std", "window": 3},
                        "columns": {"columns": ["x1"]},
                    }
                ]
            }
        )
        prepped = recipe.prep(ex.data)
        baked = prepped.bake(ex.data)
        rolling_cols = [c for c in baked.columns if "roll" in c or "x1_" in c]
        assert rolling_cols, "expected rolling feature columns to be created"


# ---------------------------------------------------------------------------
# C2 — _parse_columns honours explicit {"columns": [...]} picks
# ---------------------------------------------------------------------------


class TestParseColumnsExplicit:
    def test_columns_branch_returns_list(self, tmp_path):
        ex = _make_executor(tmp_path)
        assert ex._parse_columns({"columns": ["x1"]}) == ["x1"]
        assert ex._parse_columns({"columns": ["x1", "x2"]}) == ["x1", "x2"]

    def test_empty_columns_falls_back_to_default(self, tmp_path):
        ex = _make_executor(tmp_path)
        assert ex._parse_columns({"columns": []}) is None

    def test_columns_pick_reaches_built_step(self, tmp_path):
        """The fitted recipe must lag only the picked column (matches preview)."""
        ex = _make_executor(
            tmp_path, {"column_roles": {"target": "y", "date": "date"}}
        )
        recipe = ex._create_recipe(
            {
                "steps": [
                    {
                        "type": "step_lag",
                        "params": {"lags": "1"},
                        "columns": {"columns": ["x1"]},
                    }
                ]
            }
        )
        lag_step = next(
            (s for s in recipe.steps if type(s).__name__ == "StepLag"), None
        )
        assert lag_step is not None
        assert lag_step.columns == ["x1"]

    def test_existing_branches_unaffected(self, tmp_path):
        ex = _make_executor(tmp_path)
        # all_of
        assert ex._parse_columns({"all_of": ["x1", "x2"]}) == ["x1", "x2"]
        # empty config -> None
        assert ex._parse_columns({}) is None
        # plain list
        assert ex._parse_columns(["x1"]) == ["x1"]
        # named selector -> callable (not a list)
        sel = ex._parse_columns({"selector": "all_numeric_predictors"})
        assert callable(sel)
        # pattern_combo -> callable
        pat = ex._parse_columns(
            {"type": "pattern_combo", "include_contains": ["x"]}
        )
        assert callable(pat)


# ---------------------------------------------------------------------------
# C3 — _apply_nan_handling executes the declared strategy when enabled
# ---------------------------------------------------------------------------


def _nan_frame():
    # y has a NaN in the MIDDLE (idx 2) and TRAILING NaNs (idx 5, 6).
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=7, freq="D"),
            "y": [1.0, 2.0, np.nan, 4.0, 5.0, np.nan, np.nan],
            "x1": np.arange(7, dtype=float),
        }
    )


class TestApplyNanHandling:
    def _executor_with(self, tmp_path, nan_handling):
        config = {
            "column_roles": {"target": "y", "date": "date"},
        }
        if nan_handling is not None:
            config["nan_handling"] = nan_handling
        ex = _make_executor(tmp_path, config)
        ex.data = _nan_frame()
        return ex

    def test_disabled_is_noop(self, tmp_path):
        ex = self._executor_with(
            tmp_path, {"enabled": False, "strategy": "drop_na"}
        )
        ex._apply_nan_handling()
        assert len(ex.data) == 7  # untouched

    def test_drop_na_removes_all_nan_target_rows(self, tmp_path):
        ex = self._executor_with(
            tmp_path, {"enabled": True, "strategy": "drop_na"}
        )
        ex._apply_nan_handling()
        # middle + 2 trailing NaN rows removed -> 4 remain
        assert len(ex.data) == 4
        assert ex.data["y"].isna().sum() == 0

    def test_truncate_removes_only_trailing(self, tmp_path):
        ex = self._executor_with(
            tmp_path, {"enabled": True, "strategy": "truncate"}
        )
        ex._apply_nan_handling()
        # only the 2 trailing NaN rows (beyond last non-NaN date) removed ->
        # the middle NaN row survives -> 5 rows, still 1 NaN present.
        assert len(ex.data) == 5
        assert ex.data["y"].isna().sum() == 1

    def test_none_config_is_safe_noop(self, tmp_path):
        """WorkflowConfig declares nan_handling as Optional, so model_dump()
        serialises it to None when unset. That must NOT crash `.get()`."""
        config = {
            "column_roles": {"target": "y", "date": "date"},
            "nan_handling": None,
        }
        ex = _make_executor(tmp_path, config)
        ex.data = _nan_frame()
        ex._apply_nan_handling()  # must not raise
        assert len(ex.data) == 7

    def test_absent_config_is_safe_noop(self, tmp_path):
        ex = self._executor_with(tmp_path, None)
        ex._apply_nan_handling()
        assert len(ex.data) == 7


# ---------------------------------------------------------------------------
# C7 — metrics.primary wins over metrics.all[0]
# ---------------------------------------------------------------------------


class TestResolvePrimaryMetric:
    def test_primary_set_and_valid_wins(self):
        assert (
            WorkflowExecutor._resolve_primary_metric(
                {"primary": "mae", "all": ["rmse", "mae"]}
            )
            == "mae"
        )

    def test_primary_absent_falls_back_to_first(self):
        assert (
            WorkflowExecutor._resolve_primary_metric({"all": ["rmse", "mae"]})
            == "rmse"
        )

    def test_explicit_primary_wins_even_when_missing_from_all(self):
        """A chosen primary must not silently fall back to RMSE."""
        assert (
            WorkflowExecutor._resolve_primary_metric(
                {"primary": "mae", "all": ["rmse"]}
            )
            == "mae"
        )

    def test_rsq_alias_canonicalizes_before_select_best(self):
        assert (
            WorkflowExecutor._resolve_primary_metric(
                {"primary": "rsq", "all": ["rmse", "mae", "rsq"]}
            )
            == "r_squared"
        )

    def test_scaled_primary_is_not_replaced_by_rmse(self):
        assert (
            WorkflowExecutor._resolve_primary_metric(
                {"primary": "rmsse", "all": ["rmse", "mae", "rsq", "smape"]}
            )
            == "rmsse"
        )

    def test_empty_all_uses_default(self):
        assert WorkflowExecutor._resolve_primary_metric({"all": []}) == "rmse"
        assert WorkflowExecutor._resolve_primary_metric({}) == "rmse"

    def test_none_config_uses_default(self):
        assert WorkflowExecutor._resolve_primary_metric(None) == "rmse"

    def test_call_site_reads_self_config(self, tmp_path):
        """Mirrors exactly what the three call sites compute:
        self._resolve_primary_metric(self.config.get('metrics', {}))."""
        ex = _make_executor(
            tmp_path,
            {"metrics": {"primary": "mae", "all": ["rmse", "mae"]}},
        )
        assert (
            ex._resolve_primary_metric(ex.config.get("metrics", {})) == "mae"
        )


# ---------------------------------------------------------------------------
# C8 — should_run_cv_metrics follows the PR #88 walk-forward-only rule
# ---------------------------------------------------------------------------


class TestShouldRunCvMetrics:
    def test_enabled_true_no_tunables_walkforward_runs(self):
        assert (
            should_run_cv_metrics(
                {"enabled": True, "type": "time_series_cv"}, False, ""
            )
            is True
        )

    def test_walkforward_type_runs_without_explicit_enabled(self):
        # PR #88: time_series_cv from the split panel validates even untuned.
        assert (
            should_run_cv_metrics({"type": "time_series_cv"}, False, "") is True
        )

    def test_enabled_unset_no_tunables_no_type_does_not_run(self):
        assert should_run_cv_metrics({}, False, "") is False

    def test_non_walkforward_type_does_not_run_without_optin(self):
        assert should_run_cv_metrics({"type": "vfold_cv"}, False, "") is False

    def test_tunables_run(self):
        assert should_run_cv_metrics({"type": "vfold_cv"}, True, "") is True

    def test_fit_resamples_runs(self):
        assert (
            should_run_cv_metrics({"type": "vfold_cv"}, False, "fit_resamples")
            is True
        )

    def test_include_cv_metrics_flag_runs(self):
        assert (
            should_run_cv_metrics(
                {"type": "vfold_cv", "include_cv_metrics": True}, False, ""
            )
            is True
        )

    def test_enabled_false_is_hard_override(self):
        # Even a walk-forward type with tunables cannot override enabled=False.
        assert (
            should_run_cv_metrics(
                {"enabled": False, "type": "time_series_cv"}, True, ""
            )
            is False
        )


# ---------------------------------------------------------------------------
# C10 — requirements.txt declares pydantic-settings (config.py imports it)
# ---------------------------------------------------------------------------


class TestRequirementsPydanticSettings:
    def test_requirements_lists_pydantic_settings(self):
        req = (
            Path(__file__).parent.parent / "backend" / "requirements.txt"
        ).read_text()
        assert "pydantic-settings" in req

    def test_pydantic_settings_importable(self):
        # config.py does `from pydantic_settings import BaseSettings`.
        from pydantic_settings import BaseSettings  # noqa: F401
