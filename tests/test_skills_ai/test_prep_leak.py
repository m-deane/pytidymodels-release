"""prep_leak refuses a prep that would include rows past the training slice."""

import pytest

from py_skills_ai.hooks.prep_leak import check


def test_one_row_past_the_training_slice_is_refused():
    decision = check(
        {
            "step": "normalize",
            "prep": "train",
            "prep_rows": 161,
            "train_rows": 160,
            "outcome": "y",
            "columns": ["x1"],
        }
    )
    assert decision["allow"] is False
    assert "training" in decision["reason"]


def test_prep_on_the_training_rows_is_allowed():
    decision = check(
        {
            "step": "normalize",
            "prep": "train",
            "prep_rows": 160,
            "train_rows": 160,
            "outcome": "y",
            "columns": ["x1"],
        }
    )
    assert decision["allow"] is True


def test_full_frame_prep_is_refused():
    decision = check({"prep": "full", "step": "normalize"})
    assert decision["allow"] is False


def test_non_positive_lag_is_refused():
    decision = check({"step": "lag", "lags": [0], "outcome": "y", "columns": ["y"]})
    assert decision["allow"] is False
    assert "lag" in decision["reason"]


def test_positive_lag_is_allowed():
    decision = check({"step": "lag", "lags": [1, 7], "outcome": "y", "columns": ["y"]})
    assert decision["allow"] is True


def test_scaling_the_outcome_is_refused():
    decision = check({"step": "center", "outcome": "y", "columns": ["y", "x1"]})
    assert decision["allow"] is False
    assert "y" in decision["reason"]


def test_unknown_hook_name_mentions_prep_leak():
    from py_skills_ai import run_hook

    with pytest.raises(ValueError, match="prep_leak"):
        run_hook("missing", {})
