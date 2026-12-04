"""signals_from_workflow options used by the dashboard service: fit_at, restrict_forwards, assess."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_signals.tidymodels import signals_from_workflow


@pytest.fixture(scope="module")
def setup():
    from py_parsnip import linear_reg
    from py_workflows import workflow

    rng = np.random.default_rng(11)
    vintages = list(pd.date_range("2024-01-31", periods=14, freq="MS") + pd.Timedelta(days=14))
    dates = pd.date_range("2022-01-01", periods=60, freq="MS")
    x = rng.normal(size=len(dates))
    hist = pd.DataFrame({"date": dates, "x": x, "y": 2.0 * x + rng.normal(0, 0.1, len(dates))})
    hist["publication_date"] = hist["date"] + pd.Timedelta(days=20)

    def frames_for(v):
        fit = hist[hist.publication_date <= v].copy()
        m0 = v.replace(day=1)
        pred = pd.DataFrame(
            {
                "date": [m0, m0 + pd.DateOffset(months=1)],
                "x": [1.0, 1.0],
                "publication_date": [v, v],
            }
        )
        return fit, pred

    rows, periods = [], set()
    for v in vintages + [pd.Timestamp("2030-01-15")]:  # last date is not a requested vintage
        for off in (0, 1):
            p = v.replace(day=1) + pd.DateOffset(months=off)
            rows.append(
                {
                    "observation_date": v,
                    "target_period": f"{p:%Y-%m}",
                    "forward_value": 1.5 + rng.normal(0, 0.3),
                }
            )
            periods.add(f"{p:%Y-%m}")
    forwards = pd.DataFrame(rows)
    settlements = pd.DataFrame({"settlement_period": sorted(periods), "settlement_value": 2.0})
    wf = workflow().add_formula("y ~ x").add_model(linear_reg())
    return wf, vintages, frames_for, forwards, settlements


def _run(setup, **kw):
    wf, vintages, frames_for, forwards, settlements = setup
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return signals_from_workflow(
            wf, vintages, frames_for, forwards, settlements, predictors=["x"], outcome="y", **kw
        )


def test_assess_false_skips_assessment(setup):
    res = _run(setup, assess=False)
    assert res.assessment is None and len(res.metrics) == 2


def test_restrict_forwards_keeps_requested_vintages_only(setup):
    wf, vintages, frames_for, forwards, settlements = setup
    kept = _run(setup, assess=False, restrict_forwards=True).panel.to_dataframe()
    assert set(pd.to_datetime(kept.observation_date)) <= set(vintages)
    # a forward curve holding only unrequested dates fails with restrict_forwards, since nothing is left
    only_extra = forwards[pd.to_datetime(forwards.observation_date) == pd.Timestamp("2030-01-15")]
    with pytest.raises(Exception):
        signals_from_workflow(
            wf,
            vintages,
            frames_for,
            only_extra,
            settlements,
            predictors=["x"],
            outcome="y",
            restrict_forwards=True,
            assess=False,
        )


def test_fit_at_uses_one_fit_for_all_vintages(setup):
    _, vintages, _, _, _ = setup
    res = _run(setup, assess=False, fit_at=vintages[0])
    df = res.panel.to_dataframe()
    # x=1 for every prediction and one fixed fit: fair value is constant across vintages.
    assert df["fundamental_value"].nunique() == 1


def test_defaults_unchanged(setup):
    res = _run(setup)
    assert res.assessment is not None


# --- WorkflowSet entry, column maps, target_period_format, group_col -----------------------


def test_workflow_set_is_refused_with_a_typed_error(setup):
    from py_workflowsets import WorkflowSet

    wf, vintages, frames_for, forwards, settlements = setup
    ws = WorkflowSet.from_workflows([wf], ids=["a"])
    with pytest.raises(TypeError, match="WorkflowSet.*signals_from_workflow_set"):
        signals_from_workflow(
            ws,
            vintages,
            frames_for,
            forwards,
            settlements,
            predictors=["x"],
            outcome="y",
        )
    assert "signals_from_workflow_set" in signals_from_workflow.__doc__


def test_workflow_set_entry_matches_single_runs_in_set_order(setup):
    from py_parsnip import linear_reg
    from py_signals.tidymodels import SignalResultSet, signals_from_workflow_set
    from py_workflows import workflow
    from py_workflowsets import WorkflowSet

    wf, vintages, frames_for, forwards, settlements = setup
    ridge = workflow().add_formula("y ~ x").add_model(linear_reg(penalty=0.1, mixture=0.0))
    ws = WorkflowSet.from_workflows([ridge, wf], ids=["b_ridge", "a_ols"])
    kw = dict(predictors=["x"], outcome="y", assess=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rs = signals_from_workflow_set(ws, vintages, frames_for, forwards, settlements, **kw)
        single = signals_from_workflow(wf, vintages, frames_for, forwards, settlements, **kw)
    assert isinstance(rs, SignalResultSet) and list(rs.results) == ["b_ridge", "a_ols"]
    m = rs.collect_metrics()
    assert list(m.columns) == ["wflow_id", "group", "metric", "value", "n", "horizon"]
    assert len(m) == 4
    mine = m[m.wflow_id == "a_ols"].drop(columns="wflow_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(mine, single.metrics.reset_index(drop=True), check_dtype=False)


def test_workflow_set_entry_forwards_inference_columns(setup):
    from py_signals.tidymodels import signals_from_workflow_set
    from py_workflowsets import WorkflowSet

    wf, vintages, frames_for, forwards, settlements = setup
    ws = WorkflowSet.from_workflows([wf], ids=["a"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rs = signals_from_workflow_set(
            ws,
            vintages,
            frames_for,
            forwards,
            settlements,
            predictors=["x"],
            outcome="y",
            assess=False,
            inference=True,
            n_resamples=50,
        )
    cols = list(rs.collect_metrics().columns)
    assert cols == [
        "wflow_id",
        "group",
        "metric",
        "value",
        "n",
        "horizon",
        "p_value",
        "conf_low",
        "conf_high",
        "n_eff",
    ]


def test_workflow_set_entry_rejects_a_single_workflow(setup):
    from py_signals.tidymodels import signals_from_workflow_set

    wf, vintages, frames_for, forwards, settlements = setup
    with pytest.raises(TypeError, match="WorkflowSet"):
        signals_from_workflow_set(
            wf,
            vintages,
            frames_for,
            forwards,
            settlements,
            predictors=["x"],
            outcome="y",
        )


@pytest.mark.parametrize("restrict", [False, True])
def test_column_maps_give_the_same_panel(setup, restrict):
    wf, vintages, frames_for, forwards, settlements = setup
    fw = forwards.rename(
        columns={
            "observation_date": "asof",
            "target_period": "contract",
            "forward_value": "fwd",
        }
    )
    st = settlements.rename(columns={"settlement_period": "contract", "settlement_value": "px"})
    kw = dict(predictors=["x"], outcome="y", assess=False, restrict_forwards=restrict)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = signals_from_workflow(wf, vintages, frames_for, forwards, settlements, **kw)
        mapped = signals_from_workflow(
            wf,
            vintages,
            frames_for,
            fw,
            st,
            forward_columns={
                "observation_date": "asof",
                "target_period": "contract",
                "value": "fwd",
            },
            settlement_columns={"settlement_period": "contract", "value": "px"},
            **kw,
        )
    a, b = base.panel.to_dataframe(), mapped.panel.to_dataframe()
    assert len(b) > 0
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    pd.testing.assert_frame_equal(base.metrics, mapped.metrics)


def test_column_map_unknown_key_names_the_key(setup):
    wf, vintages, frames_for, forwards, settlements = setup
    with pytest.raises(ValueError, match="bogus"):
        signals_from_workflow(
            wf,
            vintages,
            frames_for,
            forwards,
            settlements,
            predictors=["x"],
            outcome="y",
            forward_columns={"bogus": "x"},
        )
    with pytest.raises(ValueError, match="group"):  # group needs group_col=
        signals_from_workflow(
            wf,
            vintages,
            frames_for,
            forwards,
            settlements,
            predictors=["x"],
            outcome="y",
            settlement_columns={"group": "g"},
        )


def _one_prediction():
    v = pd.Timestamp("2025-02-14")
    fit = pd.DataFrame({"date": pd.to_datetime(["2024-12-01"]), "publication_date": [v]})
    pred = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-02-01", "2025-05-01"]),
            "publication_date": [v, v],
        }
    )
    return {v: (fit, pred, np.array([1.0, 2.0]))}


@pytest.mark.parametrize(
    "fmt, expected",
    [
        ("%Y-%m", ["2025-02", "2025-05"]),
        ("%YM%m", ["2025M02", "2025M05"]),
        ("M", ["2025-02", "2025-05"]),
        ("Q", ["2025Q1", "2025Q2"]),
    ],
)
def test_target_period_format_spellings(fmt, expected):
    from py_signals.tidymodels import vintaged_forecast_from_predictions

    vf = vintaged_forecast_from_predictions(_one_prediction(), target_period_format=fmt)
    assert sorted(vf.to_dataframe().target_period) == expected


@pytest.mark.parametrize("bad", ["W", "D", "Y", "%d/%m/%Y", ""])
def test_target_period_format_rejects_unsupported(bad):
    from py_signals.tidymodels import vintaged_forecast_from_predictions

    with pytest.raises(ValueError, match="YYYY-MM"):
        vintaged_forecast_from_predictions(_one_prediction(), target_period_format=bad)


def test_target_period_format_collision_is_an_error_not_an_aggregate():
    from py_signals.tidymodels import vintaged_forecast_from_predictions

    v = pd.Timestamp("2025-02-14")
    fit = pd.DataFrame({"date": pd.to_datetime(["2024-12-01"]), "publication_date": [v]})
    pred = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-01", "2025-02-01"]),
            "publication_date": [v, v],
        }
    )
    with pytest.raises(ValueError, match="target_period_format"):
        vintaged_forecast_from_predictions(
            {v: (fit, pred, np.array([1.0, 2.0]))}, target_period_format="Q"
        )


def test_quarterly_workflow_end_to_end():
    from py_parsnip import linear_reg
    from py_workflows import workflow

    rng = np.random.default_rng(5)
    vintages = list(pd.date_range("2024-01-01", periods=12, freq="MS") + pd.Timedelta(days=14))
    dates = pd.date_range("2021-01-01", periods=60, freq="MS")
    hist = pd.DataFrame({"date": dates, "x": rng.normal(size=60)})
    hist["y"] = 2.0 * hist.x + rng.normal(0, 0.1, 60)
    hist["publication_date"] = hist.date + pd.Timedelta(days=20)

    def frames_for(vd):
        q0 = pd.Period(vd, "Q").start_time
        pred = pd.DataFrame(
            {
                "date": [q0, q0 + pd.DateOffset(months=3)],
                "x": [1.0, 1.0],
                "publication_date": [vd, vd],
            }
        )
        return hist[hist.publication_date <= vd].copy(), pred

    rows, periods = [], set()
    for vd in vintages:
        for off in (0, 1):
            q = str(pd.Period(vd, "Q") + off)
            rows.append(
                {
                    "observation_date": vd,
                    "target_period": q,
                    "forward_value": 1.5 + rng.normal(0, 0.3),
                }
            )
            periods.add(q)
    settlements = pd.DataFrame({"settlement_period": sorted(periods), "settlement_value": 2.0})
    wf = workflow().add_formula("y ~ x").add_model(linear_reg())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = signals_from_workflow(
            wf,
            vintages,
            frames_for,
            pd.DataFrame(rows),
            settlements,
            predictors=["x"],
            outcome="y",
            assess=False,
            target_period_format="Q",
        )
    df = res.panel.to_dataframe()
    assert len(df) == 2 * len(vintages)
    assert df.target_period.str.fullmatch(r"\d{4}Q[1-4]").all()
    assert sorted(df.relative_horizon.unique()) == [0, 1]
    assert res.metrics.loc[res.metrics.metric == "convergence_hit_rate", "n"].iloc[0] >= 3


def test_group_col_flows_through_the_bridge():
    from py_parsnip import linear_reg
    from py_workflows import workflow

    rng = np.random.default_rng(3)
    vintages = list(pd.date_range("2024-01-01", periods=14, freq="MS") + pd.Timedelta(days=14))
    dates = pd.date_range("2021-01-01", periods=60, freq="MS")
    hist = pd.concat(
        [pd.DataFrame({"series": s, "date": dates, "x": rng.normal(size=60)}) for s in ("A", "B")],
        ignore_index=True,
    )
    hist["y"] = (
        2.0 * hist.x + np.where(hist.series == "A", 0.0, 5.0) + rng.normal(0, 0.1, len(hist))
    )
    hist["publication_date"] = hist.date + pd.Timedelta(days=20)
    xs = {"A": 0.5, "B": -0.5}

    def frames_for(v):
        m0 = v.replace(day=1)
        pred = pd.DataFrame(
            [
                {
                    "series": s,
                    "date": m0 + pd.DateOffset(months=k),
                    "x": xs[s],
                    "publication_date": v,
                }
                for s in ("A", "B")
                for k in (0, 1)
            ]
        )
        return hist[hist.publication_date <= v].copy(), pred

    rows, srows = [], []
    for s in ("A", "B"):
        seen = set()
        for v in vintages:
            for k in (0, 1):
                p = f"{v.replace(day=1) + pd.DateOffset(months=k):%Y-%m}"
                rows.append(
                    {
                        "series": s,
                        "observation_date": v,
                        "target_period": p,
                        "forward_value": 1.0 + (s == "B") * 3 + rng.normal(0, 0.5),
                    }
                )
                seen.add(p)
        srows += [
            {
                "series": s,
                "settlement_period": p,
                "settlement_value": 1.0 + (s == "B") * 3,
            }
            for p in sorted(seen)
        ]
    wf = workflow().add_formula("y ~ x").add_model(linear_reg())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = signals_from_workflow(
            wf,
            vintages,
            frames_for,
            pd.DataFrame(rows),
            pd.DataFrame(srows),
            predictors=["x"],
            outcome="y",
            assess=False,
            group_col="series",
        )
    df = res.panel.to_dataframe()
    assert set(df.group) == {"A", "B"} and len(df) == 4 * len(vintages)
    means = df.groupby("group").forward_value.mean()
    assert means["B"] - means["A"] > 2  # forwards matched within series
    assert set(res.metrics.group) == {"A", "B"} and len(res.metrics) == 4


def test_signal_result_assessment_is_typed():
    import typing

    from py_signals import AssessmentResult
    from py_signals.tidymodels import SignalResult

    assert typing.get_type_hints(SignalResult)["assessment"] == typing.Optional[AssessmentResult]


@pytest.mark.parametrize("entry", ["single", "set"])
def test_group_col_with_assess_true_is_refused_before_any_refit(setup, entry):
    from py_signals.tidymodels import signals_from_workflow_set

    wf, vintages, frames_for, forwards, settlements = setup[:5]
    calls = []

    def counting_frames_for(v):
        calls.append(v)
        return frames_for(v)

    kw = dict(predictors=["x"], outcome="y", group_col="series")  # assess defaults to True
    with pytest.raises(ValueError, match="group_col requires assess=False"):
        if entry == "single":
            signals_from_workflow(wf, vintages, counting_frames_for, forwards, settlements, **kw)
        else:

            class _Set:
                workflows = {"a": wf}

            signals_from_workflow_set(
                _Set(), vintages, counting_frames_for, forwards, settlements, **kw
            )
    assert calls == []  # refused before the first vintage was refit
