"""Regression tests: Cohort.is_complete needs an M+0 row; zero forward gives NaN price_ratio;
missing publication column raises VintageIntegrityError."""

import numpy as np
import pandas as pd
import pytest

from py_signals.core.cohort import Cohort
from py_signals.exceptions import VintageIntegrityError
from py_signals.explanation.shap_explainer import DivergenceExplainer
from py_signals.tidymodels import vintaged_forecast_from_predictions


def _cohort(rows):
    data = pd.DataFrame(
        [
            {
                "observation_date": pd.Timestamp("2024-01-01") + pd.DateOffset(months=2 - h),
                "relative_horizon": h,
                "divergence": 1.0,
                "fundamental_value": 10.0,
                "forward_value": 9.0,
                "settlement_value": s,
            }
            for h, s in rows
        ]
    )
    return Cohort("2024-03", data)


def test_is_complete_false_when_settlement_only_on_m2_row():
    assert _cohort([(3, None), (2, 9.5), (1, None)]).is_complete is False


@pytest.mark.parametrize("rows", [[(1, None), (0, 9.5)], [(1, None), (-1, 9.5)]])
def test_is_complete_true_with_m0_or_post_settlement_row(rows):
    assert _cohort(rows).is_complete is True


def test_is_complete_false_without_settlement_column():
    c = _cohort([(1, None), (0, None)])
    assert c.is_complete is False
    c._data = c._data.drop(columns="settlement_value")
    assert c.is_complete is False


def _explainer(forward):
    ex = DivergenceExplainer.__new__(DivergenceExplainer)
    n = len(forward)
    ex._df = pd.DataFrame(
        {
            "fundamental_value": [2.0] * n,
            "forward_value": forward,
            "divergence": [1.0] * n,
        }
    )
    ex._feature_columns = []
    ex._create_synthetic_features()
    return ex._df["price_ratio"]


def test_price_ratio_nan_at_zero_forward():
    pr = _explainer([0.0, 4.0])
    assert np.isnan(pr.iloc[0])
    assert pr.iloc[1] == 0.5


def test_price_ratio_keeps_negative_forward():
    assert _explainer([-4.0]).iloc[0] == -0.5


@pytest.mark.parametrize("missing", ["fit", "predict"])
def test_missing_publication_column_raises_vintage_integrity_error(missing):
    ok = pd.DataFrame(
        {"date": [pd.Timestamp("2024-01-01")], "publication_date": [pd.Timestamp("2024-02-01")]}
    )
    bad = ok.drop(columns="publication_date")
    fit, pred = (bad, ok) if missing == "fit" else (ok, bad)
    with pytest.raises(
        VintageIntegrityError, match=f"{missing} frame has no column 'publication_date'"
    ):
        vintaged_forecast_from_predictions(
            {pd.Timestamp("2024-03-01"): (fit, pred, np.array([1.0]))}
        )


def test_explain_zero_forward_observation_raises_clear_error():
    """The NaN price_ratio must fail with a named message, not inside the surrogate fit.

    The check runs before the surrogate fit, so this needs neither shap nor sklearn.
    """
    from py_signals import DivergencePanel

    dates = pd.date_range("2024-01-01", periods=12, freq="D")
    fv = np.linspace(10.0, 12.0, 12)
    fw = fv - 0.5
    fw[3] = 0.0
    panel = DivergencePanel(
        pd.DataFrame(
            {
                "observation_date": dates,
                "target_period": "2024-06",
                "fundamental_value": fv,
                "forward_value": fw,
                "divergence": fv - fw,
                "relative_horizon": 3,
                "data_vintage": dates,
                "settlement_value": np.nan,
            }
        )
    )
    ex = DivergenceExplainer(panel)
    assert "price_ratio" in ex._feature_columns
    with pytest.warns(UserWarning, match="synthetic"):
        with pytest.raises(ValueError, match=r"price_ratio.*undefined.*forward_value == 0"):
            ex.explain(dates[3], "2024-06")


def test_explain_nan_feature_message_names_price_ratio_only_when_it_is_missing():
    """A NaN rolling feature (not price_ratio) must not blame forward_value == 0."""
    from py_signals import DivergencePanel

    dates = pd.date_range("2024-01-01", periods=12, freq="D")
    fv = np.linspace(10.0, 12.0, 12)
    fw = fv - 0.5
    panel = DivergencePanel(
        pd.DataFrame(
            {
                "observation_date": dates,
                "target_period": "2024-06",
                "fundamental_value": fv,
                "forward_value": fw,
                "divergence": fv - fw,
                "relative_horizon": 3,
                "data_vintage": dates,
                "settlement_value": np.nan,
            }
        )
    )
    ex = DivergenceExplainer(panel)
    with pytest.warns(UserWarning, match="synthetic"):
        with pytest.raises(ValueError, match="divergence_std5") as info:
            ex.explain(dates[0], "2024-06")
    assert "forward_value == 0" not in str(info.value)
