"""R1 — interval-calibration emission.

The dashboard backend must emit REAL interval-calibration metrics (yardstick
coverage / interval_width / winkler) WHEN a run actually computes conformal
prediction intervals, plus normalised conf_lo/conf_hi columns on the conformal
rows. Nothing is fabricated: every number is a yardstick metric on the run's
real intervals and real truth. When conformal does not run, the `calibration`
block stays absent (None) so the frontend gates the chart on availability.

These tests exercise:
  1. the pure helper functions (_align_truth_to_conformal,
     _conformal_value_columns, _compute_interval_calibration) against real
     yardstick output — no mocks; and
  2. a full executor run with conformal_intervals=True, asserting the emitted
     `calibration` block + normalised conformal columns.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import (  # noqa: E402
    WorkflowExecutor,
    _align_truth_to_conformal,
    _compute_interval_calibration,
    _conformal_value_columns,
)


# ---------------------------------------------------------------------------
# Helper-level tests (real yardstick, no mocks)
# ---------------------------------------------------------------------------


class TestCalibrationHelpers:
    def test_conformal_value_columns_resolves_library_names(self):
        cdf = pd.DataFrame({".pred": [1.0], ".pred_lower": [0.0], ".pred_upper": [2.0]})
        cols = _conformal_value_columns(cdf)
        assert cols == (".pred", ".pred_lower", ".pred_upper")

    def test_conformal_value_columns_none_without_bounds(self):
        cdf = pd.DataFrame({".pred": [1.0]})
        assert _conformal_value_columns(cdf) is None

    def test_align_truth_positional_when_counts_match(self):
        test_data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0, 1, 2]})
        cdf = pd.DataFrame(
            {".pred": [1.1, 2.1, 2.9], ".pred_lower": [0, 1, 2], ".pred_upper": [2, 3, 4]}
        )
        truth = _align_truth_to_conformal(cdf, test_data, "y")
        assert truth is not None
        np.testing.assert_allclose(truth, [1.0, 2.0, 3.0])

    def test_align_truth_by_date_key(self):
        dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
        test_data = pd.DataFrame({"date": dates, "y": [10.0, 20.0, 30.0]})
        # cdf in a DIFFERENT order — date merge must still recover the right truth.
        cdf = pd.DataFrame(
            {
                "date": dates[::-1],
                ".pred": [29.0, 21.0, 11.0],
                ".pred_lower": [28, 19, 9],
                ".pred_upper": [32, 23, 13],
            }
        )
        truth = _align_truth_to_conformal(cdf, test_data, "y")
        assert truth is not None
        np.testing.assert_allclose(truth, [30.0, 20.0, 10.0])

    def test_align_truth_none_when_unalignable(self):
        test_data = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0]})
        cdf = pd.DataFrame(
            {".pred": [1.0, 2.0], ".pred_lower": [0, 1], ".pred_upper": [2, 3]}
        )
        # Lengths differ and no date key -> cannot align safely.
        assert _align_truth_to_conformal(cdf, test_data, "y") is None

    def test_compute_calibration_full_coverage(self):
        # All truths inside [lower, upper] -> coverage == 1.0; width == 2.0.
        truth = np.array([1.0, 2.0, 3.0, 4.0])
        cdf = pd.DataFrame(
            {
                ".pred": truth,
                ".pred_lower": truth - 1.0,
                ".pred_upper": truth + 1.0,
            }
        )
        rec = _compute_interval_calibration(cdf, truth, alpha=0.1, model_id="m", wflow_id="w")
        assert rec is not None
        assert rec["coverage"] == pytest.approx(1.0)
        assert rec["interval_width"] == pytest.approx(2.0)
        assert rec["nominal_coverage"] == pytest.approx(0.9)
        assert rec["n"] == 4
        assert rec["model_id"] == "m"
        # Winkler with full coverage == mean width (no penalty).
        assert rec["winkler_score"] == pytest.approx(2.0)

    def test_compute_calibration_partial_coverage_and_penalty(self):
        # 2 of 4 truths fall outside -> coverage 0.5 and a non-trivial winkler.
        truth = np.array([0.0, 2.0, 10.0, 4.0])
        cdf = pd.DataFrame(
            {
                ".pred": [1.0, 2.0, 3.0, 4.0],
                ".pred_lower": [0.5, 1.0, 2.0, 3.0],
                ".pred_upper": [1.5, 3.0, 4.0, 5.0],
            }
        )
        rec = _compute_interval_calibration(cdf, truth, alpha=0.1, model_id="m", wflow_id="w")
        assert rec is not None
        assert rec["coverage"] == pytest.approx(0.5)
        assert rec["interval_width"] > 0
        # Misses incur the (2/alpha) penalty -> winkler exceeds mean width.
        assert rec["winkler_score"] > rec["interval_width"]

    def test_compute_calibration_none_without_bounds(self):
        cdf = pd.DataFrame({".pred": [1.0, 2.0]})
        assert (
            _compute_interval_calibration(
                cdf, np.array([1.0, 2.0]), 0.1, "m", "w"
            )
            is None
        )


# ---------------------------------------------------------------------------
# End-to-end executor run with conformal enabled
# ---------------------------------------------------------------------------


def _conformal_csv(tmp_path, n=120):
    rng = np.random.default_rng(7)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2.0 * x1 - 1.5 * x2 + rng.normal(scale=0.5, size=n) + 3.0
    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "y": y,
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


class TestExecutorEmitsCalibration:
    def _run(self, tmp_path, conformal=True):
        path = _conformal_csv(tmp_path)
        config = {
            "column_roles": {"target": "y", "date": "date", "predictors": ["x1", "x2"]},
            "models": [
                {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            "recipes": [
                {
                    "name": "r1",
                    "formula": "y ~ x1 + x2",
                    "steps": [],
                }
            ],
            "split_config": {"prop": 0.8},
            "execution": {
                "conformal_intervals": conformal,
                "conformal_method": "split",
                "conformal_alphas": [0.1, 0.2] if conformal else None,
            },
        }
        return WorkflowExecutor(str(path), config, results_dir=tmp_path).execute()

    def test_calibration_block_emitted_with_real_metrics(self, tmp_path):
        res = self._run(tmp_path, conformal=True)
        calibration = res.get("calibration")
        assert calibration, "calibration block must be populated when conformal runs"

        alphas = {round(rec["alpha"], 3) for rec in calibration}
        assert alphas == {0.1, 0.2}

        for rec in calibration:
            # Every metric is a real yardstick number on real intervals + truth.
            assert rec["coverage"] is not None
            assert 0.0 <= rec["coverage"] <= 1.0
            assert rec["interval_width"] is not None and rec["interval_width"] > 0
            assert rec["winkler_score"] is not None
            assert rec["nominal_coverage"] == pytest.approx(1.0 - rec["alpha"])
            assert rec["n"] > 0
            assert rec["model_id"]

        # Tighter alpha (0.1 -> 90% nominal) should be at least as wide as 0.2.
        by_alpha = {round(r["alpha"], 3): r for r in calibration}
        assert by_alpha[0.1]["interval_width"] >= by_alpha[0.2]["interval_width"]

    def test_conformal_rows_carry_normalised_columns(self, tmp_path):
        res = self._run(tmp_path, conformal=True)
        preds = res.get("conformal_predictions")
        assert preds, "conformal predictions must be present"
        row = preds[0]
        # The conformal route reads prediction/lower/upper; the calibration chart
        # reads conf_lo/conf_hi; the truth column is `actual`.
        for key in ("prediction", "lower", "upper", "conf_lo", "conf_hi", "actual", "alpha"):
            assert key in row, f"missing normalised conformal key: {key}"
        assert row["conf_lo"] == row["lower"]
        assert row["conf_hi"] == row["upper"]

    def test_no_calibration_when_conformal_disabled(self, tmp_path):
        res = self._run(tmp_path, conformal=False)
        assert res.get("calibration") is None
        assert res.get("conformal_predictions") is None
