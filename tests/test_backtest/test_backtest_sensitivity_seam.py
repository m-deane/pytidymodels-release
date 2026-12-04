"""importance_over_vintages, keep_fits and the stored-fit sensitivity readers."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from py_backtest import BacktestResults, BacktestResultsGrouped, VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_sensitivity import SensitivityError
from py_workflows import workflow
from py_workflowsets import WorkflowSet

warnings.filterwarnings("ignore")


def _wf(formula="y ~ x1 + x2"):
    return workflow().add_formula(formula).add_model(linear_reg().set_engine("sklearn"))


def _cv(policy="first_release"):
    rng = np.random.default_rng(1)
    n = 60
    x1 = rng.normal(size=n) * 5 + 50
    x2 = rng.normal(size=n) * 5 + 50
    base = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
            "x1": x1,
            "x2": x2,
            "y": 2 * x1 + 0.1 * x2 + rng.normal(size=n),
        }
    )
    vd = create_vintage_data(base, "date", n_revisions=3, seed=0)
    return VintageCV(
        vd,
        "as_of_date",
        "date",
        initial="24 months",
        assess="3 months",
        skip="6 months",
        future_predictors=policy,
        outcome_col="y",
    )


def _panel_cv():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", periods=30, freq="D")
    frames = []
    for grp, intercept in (("A", 0.0), ("B", 5.0)):
        x1, x2 = rng.normal(0, 1, 30), rng.normal(0, 1, 30)
        y = intercept + 1.5 * x1 + 0.1 * x2 + rng.normal(0, 0.3, 30)
        vdf = create_vintage_data(
            pd.DataFrame({"date": dates, "x1": x1, "x2": x2, "y": y}),
            date_column="date",
            n_revisions=2,
            revision_std=0.02,
            seed=0,
        )
        vdf["group"] = grp
        frames.append(vdf)
    return VintageCV(
        pd.concat(frames, ignore_index=True),
        as_of_col="as_of_date",
        date_column="date",
        initial=12,
        assess=4,
        skip=4,
        group_by="group",
        future_predictors="first_release",
        outcome_col="y",
    )


@pytest.fixture(scope="module")
def cv():
    return _cv()


@pytest.fixture(scope="module")
def wfs():
    return WorkflowSet.from_workflows([_wf(), _wf("y ~ x1")], ids=["both", "x1_only"])


@pytest.fixture(scope="module")
def kept(cv, wfs):
    return wfs.fit_backtests(cv, keep_fits=True)


def test_fit_backtests_stores_workflows_and_resamples(cv, wfs):
    bt = wfs.fit_backtests(cv)
    assert bt.resamples is cv
    assert set(bt.workflows) == {"both", "x1_only"}


def test_importance_over_vintages_frame(cv, wfs):
    bt = wfs.fit_backtests(cv)
    out = bt.importance_over_vintages(method="pfi")
    assert list(out.columns) == [
        "wflow_id",
        "split_id",
        "window_start",
        "window_end",
        "variable",
        "rank",
        "metric",
        "value",
    ]
    assert set(out["metric"]) == {"importance"}
    assert len(out) == len(cv) * 3
    means = out[out["wflow_id"] == "both"].groupby("variable")["value"].mean()
    assert means["x1"] > means["x2"]
    ordered = out.groupby(["wflow_id", "split_id"], sort=False)["rank"].apply(
        lambda r: list(r) == sorted(r)
    )
    assert ordered.all()


def test_importance_over_vintages_filter_and_unknown_id(cv, wfs):
    bt = wfs.fit_backtests(cv)
    one = bt.importance_over_vintages(wflow_id="x1_only")
    assert set(one["wflow_id"]) == {"x1_only"} and len(one) == len(cv)
    with pytest.raises(ValueError, match="nope"):
        bt.importance_over_vintages(wflow_id="nope")


def test_importance_over_vintages_documents_refit_cost():
    assert "refit" in BacktestResults.importance_over_vintages.__doc__.lower()


def test_importance_over_vintages_refuses_flattened_backtest():
    bt = WorkflowSet.from_workflows([_wf()], ids=["lm"]).fit_backtests(_cv("persistence"))
    with pytest.raises(SensitivityError, match="future_predictors=persistence"):
        bt.importance_over_vintages()


def test_importance_over_vintages_with_no_successful_workflow():
    bt = WorkflowSet.from_workflows([_wf()], ids=["lm"]).fit_backtests(_cv("unavailable"))
    assert not bt.results and bt.errors
    with pytest.raises(ValueError, match="fitted successfully"):
        bt.importance_over_vintages()


def test_default_fold_dicts_unchanged_and_reader_refuses(cv, wfs):
    bt = wfs.fit_backtests(cv)
    for result in bt.results.values():
        for fold in result["folds"]:
            assert set(fold) == {"fold_idx", "vintage_info", "predictions", "metrics"}
    with pytest.raises(ValueError, match="keep_fits=True"):
        bt.sensitivity(method="pfi")


def test_keep_fits_stores_fit_and_test(kept, cv):
    for result in kept.results.values():
        assert len(result["folds"]) == len(cv)
        for fold in result["folds"]:
            assert hasattr(fold["fit"], "predict")
            assert isinstance(fold["test"], pd.DataFrame)
            assert fold["future_predictors"] == "first_release"


@pytest.mark.parametrize("method", ["pfi", "oat"])
def test_stored_fit_sensitivity_long_frame(kept, cv, method):
    out = kept.sensitivity(method=method, wflow_id="both")
    assert list(out.columns)[:6] == [
        "wflow_id",
        "fold_idx",
        "vintage_date",
        "feature",
        "metric",
        "value",
    ]
    assert out["fold_idx"].nunique() == len(cv)
    assert set(out["feature"]) == {"x1", "x2"}
    assert {"importance", "importance_std"} <= set(out["metric"])
    assert "rank" not in set(out["metric"])
    assert pd.api.types.is_float_dtype(out["value"])
    assert isinstance(out.attrs["caveats"], list)
    dates = {f["vintage_info"]["vintage_date"] for f in kept.results["both"]["folds"]}
    assert set(out["vintage_date"]) == dates


def test_stored_fit_scores_the_backtested_fit(kept):
    out = kept.sensitivity(method="pfi", wflow_id="both").query("metric == 'importance'")
    means = out.groupby("feature")["value"].mean()
    assert means["x1"] > means["x2"]


def test_variables_and_caveats_forwarded(kept):
    out = kept.sensitivity(method="pfi", variables=["x1"], caveats=False)
    assert set(out["feature"]) == {"x1"}
    assert out.attrs["caveats"] == []
    flagged = kept.sensitivity(method="pfi", wflow_id="both")
    assert all({"wflow_id", "fold_idx", "code"} <= set(c) for c in flagged.attrs["caveats"])
    assert any(c["code"] == "small_sample" for c in flagged.attrs["caveats"])


def test_unknown_wflow_id(kept):
    with pytest.raises(ValueError, match="nope"):
        kept.sensitivity(wflow_id="nope")


def test_method_failure_names_workflow_and_fold(kept):
    with pytest.raises(Exception, match=r"wflow_id='both' fold_idx=0"):
        kept.sensitivity(method="pfi", wflow_id="both", variables=["not_a_column"])


def test_stored_fit_sensitivity_refuses_flattened_folds():
    bt = WorkflowSet.from_workflows([_wf()], ids=["lm"]).fit_backtests(
        _cv("persistence"), keep_fits=True
    )
    with pytest.raises(SensitivityError, match="future_predictors=persistence"):
        bt.sensitivity(method="pfi")


def test_grouped_keep_fits_and_reader():
    pcv = _panel_cv()
    wfs = WorkflowSet.from_workflows([_wf()], ids=["lm"])
    plain = wfs.fit_backtests_grouped(pcv, group_col="group")
    with pytest.raises(ValueError, match="keep_fits=True"):
        plain.sensitivity(method="pfi")
    kept = wfs.fit_backtests_grouped(pcv, group_col="group", keep_fits=True)
    out = kept.sensitivity(method="pfi")
    assert list(out.columns)[:7] == [
        "group",
        "wflow_id",
        "fold_idx",
        "vintage_date",
        "feature",
        "metric",
        "value",
    ]
    assert set(out["group"]) == {"A", "B"}
    assert set(out["feature"]) == {"x1", "x2"}
    for group_results in kept.results["lm"]["groups"].values():
        for fold in group_results["folds"]:
            assert set(fold["test"]["group"]) <= {"A", "B"} and fold["test"]["group"].nunique() == 1


def test_parallel_fits_survive_loky_and_match_sequential(cv, wfs):
    seq = wfs.fit_backtests(cv, keep_fits=True, n_jobs=1)
    par = wfs.fit_backtests(cv, keep_fits=True, n_jobs=2)
    assert not par.errors
    for wid in ("both", "x1_only"):
        assert all(hasattr(f["fit"], "predict") for f in par.results[wid]["folds"])
    keys = ["wflow_id", "fold_idx", "feature", "metric"]
    a = seq.sensitivity(method="pfi").sort_values(keys).reset_index(drop=True)
    b = par.sensitivity(method="pfi").sort_values(keys).reset_index(drop=True)
    assert len(a) == len(b) > 0
    np.testing.assert_allclose(a["value"].to_numpy(), b["value"].to_numpy())


def test_unpicklable_fit_is_a_named_error_not_a_crash(monkeypatch):
    from py_workflowsets import workflow_set as ws

    class _Unpicklable:
        def __reduce__(self):
            raise TypeError("engine holds a live handle")

    outcome = ({"wflow_id": "w", "folds": [{"fit": _Unpicklable()}]}, None)
    result, error = ws._refuse_unpicklable_fits("w", outcome)
    assert result is None
    assert "keep_fits=True" in error and "cannot be pickled" in error
    assert "n_jobs=1 or keep_fits=False" in error and error.startswith("Workflow 'w' failed")
    grouped = ws._refuse_unpicklable_fits("w", outcome, group="A")
    assert "on group 'A'" in grouped[1]


def test_old_pickles_load_and_readers_raise_value_error(cv, wfs):
    bt = wfs.fit_backtests(cv)
    state = {k: v for k, v in bt.__dict__.items() if k not in ("workflows", "resamples")}
    old = BacktestResults.__new__(BacktestResults)
    old.__setstate__(state)
    old = pickle.loads(pickle.dumps(old))
    assert old.workflows is None and old.resamples is None
    assert len(old.collect_metrics()) > 0
    with pytest.raises(ValueError, match="refit"):
        old.importance_over_vintages()
    with pytest.raises(ValueError, match="keep_fits=True"):
        old.sensitivity()


def test_grouped_old_pickle_raises_value_error():
    grouped = BacktestResultsGrouped.__new__(BacktestResultsGrouped)
    grouped.__setstate__(
        {
            "results": {"lm": {"groups": {}}},
            "group_col": "group",
            "groups": [],
            "workflow_ids": ["lm"],
        }
    )
    with pytest.raises(ValueError, match="keep_fits=True"):
        grouped.sensitivity()
