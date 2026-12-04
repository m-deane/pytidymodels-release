"""pit_leak must fail closed on the near-misses the eight eval cases skip."""

import pandas as pd

from py_skills_ai.hooks.pit_leak import blank_after_as_of, check


def _frame(rows=40):
    dates = pd.date_range("2020-01-01", periods=rows, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "x": [float(i) for i in range(rows)],
            "y": [float(i) * 1.5 + 1.0 for i in range(rows)],
        }
    )


def test_later_vintage_blanks_predictors_as_well_as_the_outcome():
    frame = _frame()
    as_of = frame["date"].iloc[20]
    vintage = blank_after_as_of(frame, as_of=as_of)
    later = vintage["as_of_date"] > pd.Timestamp(as_of)
    earlier = ~later
    assert later.any() and earlier.any()
    assert not vintage.loc[later, "y"].notna().any()
    assert not vintage.loc[later, "x"].notna().any()
    assert vintage.loc[earlier, "x"].notna().any()
    assert vintage.loc[later, "date"].notna().all()


def test_predictor_role_is_matched_without_case_sensitivity():
    decision = check({"as_of": "2020-01-01", "revision_date": "2020-06-01", "role": "Predictor"})
    assert decision["allow"] is False
    assert "revision" in decision["reason"]


def test_mixed_timezone_revision_is_refused_without_raising():
    decision = check(
        {
            "role": "predictor",
            "as_of": "2020-01-01",
            "revision_date": pd.Timestamp("2020-06-01", tz="UTC"),
        }
    )
    assert decision["allow"] is False
    assert "timezone" in decision["reason"]


def test_unparseable_revision_is_refused_without_raising():
    decision = check({"role": "predictor", "as_of": "2020-01-01", "revision_date": "not-a-date"})
    assert decision["allow"] is False
    assert "date" in decision["reason"]


def test_shuffled_fold_on_a_dated_series_is_refused():
    decision = check({"split": "vfold", "dated": "true"})
    assert decision["allow"] is False
    assert "future" in decision["reason"]


def test_random_fold_keeps_its_reason():
    decision = check({"split": "random", "dated": True})
    assert decision == {
        "allow": False,
        "reason": "a random fold on a dated series uses the future as if it were the past",
    }


def test_outcome_cannot_be_known_in_advance():
    decision = check({"known_in_advance": ["month", "y"], "outcome": "y"})
    assert decision["allow"] is False
    assert "y" in decision["reason"]


def test_data_vintage_after_observation_date_is_refused():
    decision = check({"observation_date": "2020-01-01", "data_vintage": "2020-06-01"})
    assert decision["allow"] is False
    assert "data_vintage" in decision["reason"]


def test_revision_on_the_as_of_date_stays_visible():
    decision = check({"as_of": "2020-06-01", "revision_date": "2020-06-01", "role": "predictor"})
    assert decision["allow"] is True
    assert "visible" in decision["reason"]


def test_empty_event_does_not_claim_a_revision_was_checked():
    decision = check({})
    assert decision["allow"] is True
    assert "visible" not in decision["reason"]
