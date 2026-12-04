"""Regression tests for AUTOML-1: AutoML must source the real metric from the
wide-format ``<metric>_mean`` leaderboard column instead of fabricating a 0.

rank_results() returns a *wide* DataFrame (rank, wflow_id, preprocessor, model,
rmse_mean, rmse_std, rmse_n) — there is NO 'value'/'mean' column. The previous
implementation did ``entry.get("value") or entry.get("mean")`` which is always
None and then wrote ``0`` for every workflow's test metric.

Fail-before: with a wide-format leaderboard, every primary metric stat was 0.0.
Pass-after: the real ``rmse_mean`` is written, and rows with no real metric are
skipped (no fabricated 0).

The leaderboard numbers are cross-validation means, so the rows are saved as
``metric == "rmse"`` with ``split == "cv"`` (the executor's naming for resample
metrics), not as ``test_rmse`` / ``split == "test"``.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from api.routes.automl import _resolve_leaderboard_metric, _save_automl_results


def _wide_leaderboard():
    """Mimic rank_results() wide output: no 'value'/'mean' column."""
    return [
        {"rank": 1, "wflow_id": "recipe_0_linear_reg", "preprocessor": "recipe_0",
         "model": "linear_reg", "rmse_mean": 0.95, "rmse_std": 0.05, "rmse_n": 5},
        {"rank": 2, "wflow_id": "recipe_0_rand_forest", "preprocessor": "recipe_0",
         "model": "rand_forest", "rmse_mean": 1.20, "rmse_std": 0.10, "rmse_n": 5},
    ]


class TestResolveLeaderboardMetric:
    def test_sources_metric_mean_column(self):
        entry = {"wflow_id": "wf", "rmse_mean": 0.95, "rmse_std": 0.05}
        resolved = _resolve_leaderboard_metric(entry, "rmse")
        assert resolved is not None
        name, value = resolved
        assert name == "rmse"
        assert value == pytest.approx(0.95)

    def test_returns_none_when_no_real_metric(self):
        # No "<metric>_mean", no value/mean -> must be None (NOT 0)
        entry = {"wflow_id": "wf", "rank": 1, "preprocessor": "p", "model": "m"}
        assert _resolve_leaderboard_metric(entry, "rmse") is None

    def test_falls_back_to_other_mean_column(self):
        entry = {"wflow_id": "wf", "mae_mean": 0.42}
        resolved = _resolve_leaderboard_metric(entry, "rmse")
        assert resolved is not None
        name, value = resolved
        assert name == "mae"
        assert value == pytest.approx(0.42)

    def test_legacy_value_key_still_supported(self):
        entry = {"wflow_id": "wf", "value": 0.7}
        resolved = _resolve_leaderboard_metric(entry, "rmse")
        assert resolved is not None
        assert resolved[1] == pytest.approx(0.7)

    def test_nan_is_treated_as_missing(self):
        entry = {"wflow_id": "wf", "rmse_mean": float("nan")}
        assert _resolve_leaderboard_metric(entry, "rmse") is None


class TestSaveAutomlResultsRealMetric:
    def test_writes_real_metric_not_zero(self, tmp_path, monkeypatch):
        import api.routes.automl as automl_mod
        monkeypatch.setattr(automl_mod.settings, "RESULTS_DIR", tmp_path)

        _save_automl_results(
            job_id="job-real",
            leaderboard=_wide_leaderboard(),
            data_info={"n_rows": 100},
            preset="quick",
            outputs_rows=None,
            metric_name="rmse",
        )

        saved = json.loads((tmp_path / "job-real.json").read_text())
        stats = saved["stats"]

        # The primary rmse stat must carry the REAL rmse_mean, not 0, and be
        # labelled as the cross-validation mean it is.
        lr_rmse = [
            s for s in stats
            if s["wflow_id"] == "recipe_0_linear_reg" and s["metric"] == "rmse"
        ]
        assert len(lr_rmse) == 1, "expected one rmse stat row for the linear_reg workflow"
        assert lr_rmse[0]["value"] == pytest.approx(0.95)
        assert lr_rmse[0]["value"] != 0.0
        assert lr_rmse[0]["split"] == "cv"
        assert not [s for s in stats if s["split"] == "test" or s["metric"].startswith("test_")]

        rf_rmse = [
            s for s in stats
            if s["wflow_id"] == "recipe_0_rand_forest" and s["metric"] == "rmse"
        ]
        assert rf_rmse and rf_rmse[0]["value"] == pytest.approx(1.20)

        # model_stats must carry real values too
        model_stats = saved["model_stats"]
        assert all(m["value"] != 0 for m in model_stats)
        assert any(m["value"] == pytest.approx(0.95) for m in model_stats)

    def test_row_without_real_metric_is_skipped_not_zeroed(self, tmp_path, monkeypatch):
        import api.routes.automl as automl_mod
        monkeypatch.setattr(automl_mod.settings, "RESULTS_DIR", tmp_path)

        leaderboard = [
            {"rank": 1, "wflow_id": "wf_good", "model": "linear_reg", "rmse_mean": 0.5},
            {"rank": 2, "wflow_id": "wf_no_metric", "model": "rand_forest"},  # no metric
        ]
        _save_automl_results(
            job_id="job-skip",
            leaderboard=leaderboard,
            data_info={},
            preset="quick",
            metric_name="rmse",
        )

        saved = json.loads((tmp_path / "job-skip.json").read_text())
        stats = saved["stats"]

        # The workflow with no real metric must NOT have a fabricated rmse=0
        bad_primary = [
            s for s in stats
            if s["wflow_id"] == "wf_no_metric" and s["metric"] in ("rmse", "test_rmse")
        ]
        assert bad_primary == [], "must not write a fabricated 0 metric row"

        # And it must not appear in model_stats either
        assert all(m["wflow_id"] != "wf_no_metric" for m in saved["model_stats"])
