"""Global resamples built by splitting each group's rows independently.

``global_resamples_from_group_splits`` runs a splitter (walk_forward_cv,
purged_cv, ...) on every group's own rows and maps each fold's per-group
positions back to full-panel row indices, fold k = union of every group's
fold k. The result plugs into ``WorkflowSet.fit_global_resamples``.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_rsample import walk_forward_cv
from py_workflows import workflow
from py_workflowsets import WorkflowSet
from py_workflowsets.workflow_set import global_resamples_from_group_splits
from py_yardstick import metric_set, rmse

GROUPS = ["a", "b", "c"]


def _panel(n=120, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for g in GROUPS:
        x = rng.uniform(1, 5, n)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
                    "grp": g,
                    "x": x,
                    "y": 3 + 2 * x + rng.normal(0, 0.2, n),
                }
            )
        )
    # interleave rows so panel order != group order
    return pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=1)


def _wf_splitter(frame):
    frame = frame.sort_values("date", kind="mergesort")
    return walk_forward_cv(frame, date_column="date", rebalance="monthly", min_train=3)


def test_each_fold_draws_from_every_group_in_date_order_without_leakage():
    data = _panel()
    res = global_resamples_from_group_splits(data, "grp", "date", _wf_splitter)
    assert set(res) == set(GROUPS)
    cv = res["a"]
    assert len(cv) >= 2
    panel = cv.panel_data
    assert len(panel) == len(data)
    for split in cv.splits:
        tr, te = split._split.in_id, split._split.out_id
        # date order (panel is date-sorted so ascending positions == date order)
        assert np.all(np.diff(tr) > 0) and np.all(np.diff(te) > 0)
        assert set(tr).isdisjoint(set(te))
        assert set(panel.iloc[tr]["grp"]) == set(GROUPS)
        assert set(panel.iloc[te]["grp"]) == set(GROUPS)
        # walk-forward: every training row precedes every assessment row
        assert panel.iloc[tr]["date"].max() < panel.iloc[te]["date"].min()


def test_fold_k_is_union_of_each_groups_fold_k():
    data = _panel()
    res = global_resamples_from_group_splits(data, "grp", "date", _wf_splitter)
    cv = res["b"]
    panel = cv.panel_data
    for k, split in enumerate(cv.splits):
        for g in GROUPS:
            gf = data[data["grp"] == g]
            own = _wf_splitter(gf).splits[k]._split
            expected_test = set(own.data.iloc[own.out_id]["date"])
            got = panel.iloc[split._split.out_id]
            got = set(got[got["grp"] == g]["date"])
            assert got == expected_test


def test_uneven_fold_counts_use_minimum_and_warn_naming_groups():
    data = _panel()
    data = data[~((data["grp"] == "c") & (data["date"] > "2020-02-29"))]
    with pytest.warns(UserWarning, match="fold count"):
        res = global_resamples_from_group_splits(data, "grp", "date", _wf_splitter)
    counts = {g: len(_wf_splitter(data[data["grp"] == g])) for g in GROUPS}
    assert len(res["a"]) == min(counts.values())
    assert "a" in res["a"].truncated_groups and "c" not in res["a"].truncated_groups


def test_fit_global_resamples_consumes_group_split_resamples():
    data = _panel().reset_index(drop=True)
    res = global_resamples_from_group_splits(data, "grp", "date", _wf_splitter)
    wf_set = WorkflowSet.from_cross(preproc=["y ~ x"], models=[linear_reg()])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = wf_set.fit_global_resamples(
            data=data, resamples=res, group_col="grp", metrics=metric_set(rmse)
        )
    m = out.collect_metrics(by_group=True)
    assert set(m["group"]) == set(GROUPS)
    assert (m["mean"] if "mean" in m else m["value"]).notna().all()


def test_undersized_group_is_skipped_not_fatal():
    data = _panel()
    short = data[(data["grp"] != "c") | (data["date"] < "2020-01-10")]  # c: 9 rows
    with pytest.warns(UserWarning, match="skipped"):
        res = global_resamples_from_group_splits(short, "grp", "date", _wf_splitter)
    assert set(res) == {"a", "b"}
    assert "c" not in set(res["a"].panel_data.iloc[res["a"].splits[0]._split.in_id]["grp"])


def test_returns_empty_when_no_group_can_split():
    data = _panel(n=10)
    with pytest.warns(UserWarning, match="skipped"):
        assert global_resamples_from_group_splits(data, "grp", "date", _wf_splitter) == {}
