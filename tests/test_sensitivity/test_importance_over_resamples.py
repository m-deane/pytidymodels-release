"""Fold-wise importance stability and user-defined PFI groups.

Importance is fit on each split's analysis rows and scored on its assessment
rows. A synthetic series with one strong, one weak, and one noise column
must rank in that order, with a sample standard deviation across folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_rsample import time_series_cv
from py_sensitivity import importance_over_resamples, plot_importance_stability
from py_workflows import workflow


def _series(n=180, seed=0):
    rng = np.random.default_rng(seed)
    strong = rng.normal(size=n)
    weak = rng.normal(size=n)
    noise = rng.normal(size=n)
    y = 4.0 * strong + 0.4 * weak + rng.normal(scale=0.05, size=n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "strong": strong,
            "weak": weak,
            "noise": noise,
            "y": y,
        }
    )


def _workflow():
    return workflow().add_formula("y ~ strong + weak + noise").add_model(linear_reg())


def _folds(data):
    return time_series_cv(
        data,
        date_column="date",
        initial=80,
        assess=20,
        slice_limit=5,
    )


def test_ranks_strong_weak_noise_and_reports_sd():
    data = _series()
    folds = _folds(data)
    train_sizes = []
    wf = _workflow()
    original_fit = wf.fit

    def _spy(frame, *args, **kwargs):
        train_sizes.append(len(frame))
        return original_fit(frame, *args, **kwargs)

    # Workflow is a frozen dataclass; the spy still has to wrap this instance.
    object.__setattr__(wf, "fit", _spy)
    result = importance_over_resamples(
        wf, resamples=folds, method="pfi", n_repeats=6, random_state=0
    )

    detail = result.detail
    assert list(detail.columns) == [
        "split_id",
        "window_start",
        "window_end",
        "variable",
        "importance",
        "rank",
    ]
    assert detail["split_id"].nunique() == 5
    assert set(detail["variable"]) == {"strong", "weak", "noise"}
    assert len(detail) == 15

    summary = result.summary.set_index("variable")
    assert list(summary.columns) == ["mean", "sd", "cv", "mean_rank", "rank_sd"]
    assert summary.loc["strong", "mean"] > summary.loc["weak", "mean"]
    assert summary.loc["weak", "mean"] > summary.loc["noise", "mean"]
    assert summary.loc["strong", "sd"] >= 0
    assert summary["sd"].notna().all()
    assert int(summary.loc["strong", "mean_rank"]) == 1

    analyses = [split.analysis() for split in _folds(data)]
    assert train_sizes == [len(frame) for frame in analyses]
    assert all(size < len(data) for size in train_sizes)


def test_user_defined_groups_are_one_row_each():
    data = _series(seed=1)
    result = importance_over_resamples(
        _workflow(),
        resamples=_folds(data),
        method="pfi",
        groups={"signal": ["strong", "weak"], "junk": ["noise"]},
        n_repeats=5,
        random_state=1,
    )
    assert set(result.detail["variable"]) == {"signal", "junk"}
    assert len(result.detail) == 10
    summary = result.summary.set_index("variable")
    assert summary.loc["signal", "mean"] > summary.loc["junk", "mean"]
    assert "sd" in result.summary.columns


def test_grouped_pfi_on_a_single_fit():
    data = _series(seed=2)
    fitted = _workflow().fit(data.iloc[:120])
    scored = fitted.sensitivity(
        data.iloc[120:],
        method="pfi",
        groups={"signal": ["strong", "weak"], "junk": ["noise"]},
        n_repeats=4,
        random_state=2,
    )
    assert set(scored.scores["feature"]) == {"signal", "junk"}


def test_lofo_and_shap_rank_the_strong_feature_first():
    data = _series(seed=3)
    folds = _folds(data)
    for method in ("lofo", "shap"):
        result = importance_over_resamples(
            _workflow(), resamples=folds, method=method, random_state=3
        )
        order = result.summary.sort_values("mean", ascending=False)["variable"].tolist()
        assert order[0] == "strong", method


def test_unknown_method_and_missing_group_column_raise():
    data = _series()
    folds = _folds(data)
    with pytest.raises(ValueError, match="method"):
        importance_over_resamples(_workflow(), resamples=folds, method="ale")
    with pytest.raises(ValueError, match="missing"):
        importance_over_resamples(
            _workflow(),
            resamples=folds,
            groups={"nope": ["not_a_column"]},
        )


def test_plot_importance_stability_is_a_plotly_figure():
    data = _series(seed=4)
    result = importance_over_resamples(
        _workflow(),
        resamples=_folds(data),
        method="pfi",
        n_repeats=3,
        random_state=4,
    )
    fig = plot_importance_stability(result)
    assert fig.data
    names = {trace.name for trace in fig.data}
    assert "strong" in names or any(
        "strong" in (trace.x.tolist() if hasattr(trace, "x") else []) for trace in fig.data
    )
