"""Directional accuracy (sign(fair - forward) vs sign(settlement - forward)) with Wilson intervals."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_backtest.backtest_results import BacktestResults, directional_accuracy, wilson_interval

_spec = importlib.util.spec_from_file_location(
    "asof_support", Path(__file__).resolve().parents[1] / "asof_support.py"
)
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


def test_wilson_known_values():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert all(np.isnan(wilson_interval(0, 0)))
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0)


def test_metric_function_signs_and_ties():
    out = directional_accuracy([12, 8, 10, 12], [11, 9, 11, 9], [10, 10, 10, 10])
    # hit, hit, tie(actual==ref) excluded, miss
    assert out.value.iloc[0] == pytest.approx(2 / 3) and out.n.iloc[0] == 3


def _results(variant, seed=42):
    """BacktestResults built from real ridge predictions of the settlement-month expectation."""
    df, fwd, sett, fair = S.build_case(variant, seed=seed)
    g = sorted(fair.group.unique())[0]
    f = fair[(fair.group == g) & (fair.target_period.notna())]
    s = sett[sett.group == g].set_index("target_period").settlement
    folds = []
    for i, (v, part) in enumerate(f.groupby("observation_date")):
        pr = part.assign(
            date=pd.to_datetime(part.target_period + "-01"),
            actual=part.target_period.map(s),
            **{".pred": part.fundamental_value},
        )[["date", "actual", ".pred"]].dropna()
        pr["residual"] = pr["actual"] - pr[".pred"]
        folds.append(
            {
                "fold_idx": i,
                "vintage_info": {"vintage_date": v},
                "predictions": pr,
                "metrics": pd.DataFrame(),
            }
        )
    ref = fwd[fwd.group == g].rename(columns={"observation_date": "vintage_date"})
    ref = ref.assign(date=pd.to_datetime(ref.target_period + "-01"))[
        ["vintage_date", "date", "forward_price"]
    ]
    return BacktestResults({"ridge": {"wflow_id": "ridge", "folds": folds}}), ref


def test_by_horizon_planted_vs_null_and_columns():
    res, ref = _results("planted")
    tab = res.compute_directional_accuracy(ref)
    assert {"hit_rate", "ci_lower", "ci_upper", "n", "n_asof", "relative_horizon"} <= set(
        tab.columns
    )
    assert (tab.ci_lower <= tab.hit_rate).all() and (tab.hit_rate <= tab.ci_upper).all()
    assert (tab.n_asof <= tab.n).all()
    far = tab[tab.relative_horizon.isin(["4M ahead", "5M ahead", "6M ahead"])]
    assert (far.ci_lower > 0.5).any()  # planted: interval excludes 0.5 at a long horizon

    res_n, ref_n = _results("null", seed=1)
    tn = res_n.compute_directional_accuracy(ref_n)
    assert not (tn.ci_lower > 0.5).any()  # null: no horizon beats a coin flip


def test_by_asof_and_validation():
    res, ref = _results("planted")
    per = res.compute_directional_accuracy(ref, by="asof")
    assert "vintage_date" in per.columns and (per.n_asof == 1).all()
    assert per.groupby("relative_horizon").n.sum().min() > 0
    with pytest.raises(ValueError):
        res.compute_directional_accuracy(ref, by="month")
