"""Tests for ultra-review remediations (P2-01, P2-04–P2-08, P2-10, P2-12, P3)."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from py_signals import (
    Confidence,
    DivergencePanel,
    ForwardCurve,
    Recommendation,
    TradeAction,
    VintagedForecast,
    align,
    assess_signal,
)
from py_signals.analysis import test_hac_slope as run_hac_slope
from py_signals.analysis import validate_signal
from py_signals.exceptions import VintageIntegrityError


def _aligned_panel(n_months: int = 14):
    np.random.seed(0)
    start = pd.Timestamp("2022-01-01")
    months = pd.date_range(start, periods=n_months, freq="MS")
    targets = [m.strftime("%Y-%m") for m in months]
    obs_dates = pd.date_range(start, periods=n_months * 4, freq="W")

    f_rows, c_rows, s_rows = [], [], []
    for obs in obs_dates:
        obs_p = obs.strftime("%Y-%m")
        visible = [p for p in targets if p >= obs_p][:7]
        vintage = obs - timedelta(days=2)
        for j, tp in enumerate(visible):
            f_rows.append(
                {
                    "observation_date": obs,
                    "data_vintage": vintage,
                    "target_period": tp,
                    "value": 50.0 + 0.4 * j + np.random.normal(0, 0.2),
                }
            )
            c_rows.append(
                {
                    "observation_date": obs,
                    "target_period": tp,
                    "value": 49.0 + np.random.normal(0, 0.15),
                }
            )
    for tp in targets[:-1]:
        s_rows.append({"settlement_period": tp, "settlement_price": 49.5})

    from py_signals import Settlements

    vf = VintagedForecast.from_dataframe(pd.DataFrame(f_rows))
    fc = ForwardCurve.from_dataframe(
        pd.DataFrame(c_rows),
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
    )
    st = Settlements.from_dataframe(
        pd.DataFrame(s_rows),
        settlement_period="settlement_period",
        value_col="settlement_price",
    )
    return align(vf, fc, settlements=st).compute_divergence(method="simple")


class TestPoolingAndPIT:
    def test_assess_signal_records_pooled_label(self):
        panel = _aligned_panel()
        targets = sorted(panel.to_dataframe()["target_period"].unique())
        mid = targets[len(targets) // 2]
        result = assess_signal(panel, mid, pooling="pooled")
        assert result.pooling == "pooled"
        assert any("pooled" in f.lower() for f in result.key_factors)

    def test_hierarchical_pooling_opt_in(self):
        panel = _aligned_panel()
        targets = sorted(panel.to_dataframe()["target_period"].unique())
        mid = targets[len(targets) // 2]
        result = assess_signal(panel, mid, pooling="hierarchical")
        assert result.pooling == "hierarchical"
        assert any("hierarchical" in f.lower() for f in result.key_factors)

    def test_assess_signal_ignores_future_rows(self):
        panel = _aligned_panel()
        df = panel.to_dataframe()
        target = sorted(df["target_period"].unique())[4]
        dates = sorted(df.loc[df["target_period"] == target, "observation_date"].unique())
        as_of = dates[len(dates) // 2]
        result = assess_signal(panel, target, as_of=as_of)
        assert result.observation_date <= pd.Timestamp(as_of)


class TestVintageAndLookAhead:
    def test_panel_ctor_rejects_future_vintage(self):
        rows = [
            {
                "observation_date": pd.Timestamp("2024-01-15"),
                "target_period": "2024-03",
                "fundamental_value": 50.0,
                "forward_value": 49.0,
                "divergence": 1.0,
                "relative_horizon": 2,
                "data_vintage": pd.Timestamp("2024-01-20"),
                "settlement_value": np.nan,
            }
        ]
        with pytest.raises(VintageIntegrityError):
            DivergencePanel(pd.DataFrame(rows), validate=True)

    def test_align_validate_false_warns(self):
        dates = pd.date_range("2024-01-01", periods=8, freq="D")
        f_rows = []
        c_rows = []
        for d in dates:
            f_rows.append(
                {
                    "observation_date": d,
                    "data_vintage": d - timedelta(days=1),
                    "target_period": "2024-06",
                    "value": 50.0,
                }
            )
            c_rows.append(
                {
                    "observation_date": d,
                    "target_period": "2024-06",
                    "value": 49.0,
                }
            )
        vf = VintagedForecast.from_dataframe(pd.DataFrame(f_rows))
        fc = ForwardCurve.from_dataframe(
            pd.DataFrame(c_rows),
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )
        with pytest.warns(UserWarning, match="allow_look_ahead"):
            align(vf, fc, validate=False)

    def test_align_allow_look_ahead_silent(self):
        dates = pd.date_range("2024-01-01", periods=8, freq="D")
        f_rows = []
        c_rows = []
        for d in dates:
            f_rows.append(
                {
                    "observation_date": d,
                    "data_vintage": d - timedelta(days=1),
                    "target_period": "2024-06",
                    "value": 50.0,
                }
            )
            c_rows.append(
                {
                    "observation_date": d,
                    "target_period": "2024-06",
                    "value": 49.0,
                }
            )
        vf = VintagedForecast.from_dataframe(pd.DataFrame(f_rows))
        fc = ForwardCurve.from_dataframe(
            pd.DataFrame(c_rows),
            observation_date="observation_date",
            target_period="target_period",
            value_col="value",
        )
        with warnings_silenced():
            align(vf, fc, validate=False, allow_look_ahead=True)


class TestFDRWriteback:
    def test_fdr_conclusion_written_back(self):
        panel = _aligned_panel(16)
        result = validate_signal(panel, tests=["cointegration", "predictive_power", "stability"])
        for row in result.test_results:
            assert row.fdr_conclusion is not None
            assert row.fdr_pvalue is not None
            assert row.family in {"predictive", "stability"}
            assert row.raw_conclusion is not None
        assert "fdr_families" in result.summary_stats
        assert "stability_verdict" in result.summary_stats

    def test_hac_slope_available(self):
        panel = _aligned_panel(16)
        row = run_hac_slope(panel)
        assert row.test_name == "hac_slope"
        assert row.family == "predictive"


class TestTopLevelExport:
    def test_assess_signal_exported(self):
        assert callable(assess_signal)
        assert Recommendation.HOLD.value == "hold"
        assert Confidence.HIGH.value == "high"
        assert TradeAction.TRADE.value == "trade"


class warnings_silenced:
    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._cm = self._ctx.__enter__()
        warnings.simplefilter("ignore", UserWarning)
        return self

    def __exit__(self, *args):
        return self._ctx.__exit__(*args)
