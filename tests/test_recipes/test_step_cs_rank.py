"""step_cs_rank: within-date percentile rank, fold-safe.

Parity note
-----------
qs-omega ``main/strategy_lab/engine.py`` ``_cross_sectional_rank`` at
``7350089cd82f9da3490eb61881c696f9ee5112c6`` (not importable from this repo):

    def _cross_sectional_rank(df, cols):
        df = df.copy()
        df[cols] = df.groupby("date")[cols].rank(pct=True)
        return df

``_qs_omega_cross_sectional_rank`` below is that function. ``step_cs_rank``
must match it on a panel whose cross-section column is named ``date``.
``step_percentile`` is a different transform: it learns global training
breakpoints and has no date group, which is why this step exists.
"""

from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.selectors import one_of


# Cited qs-omega body. Do not "improve" this helper: the tests exist to
# notice if step_cs_rank drifts away from it.
def _qs_omega_cross_sectional_rank(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """qs-omega main/strategy_lab/engine.py `_cross_sectional_rank` @ 7350089."""
    df = df.copy()
    df[cols] = df.groupby("date")[cols].rank(pct=True)
    return df


def _panel() -> pd.DataFrame:
    """Three dates, four names. Ties, a NaN, and +inf sit in the features."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01"] * 4 + ["2020-01-02"] * 4 + ["2020-01-03"] * 4),
            "symbol": ["A", "B", "C", "D"] * 3,
            "mom": [1.0, 3.0, 3.0, np.nan, 10.0, 0.0, 5.0, 5.0, 2.0, 2.0, 2.0, 2.0],
            "vol": [4.0, 3.0, 2.0, 1.0, 8.0, 8.0, 8.0, np.inf, 1.0, 2.0, 3.0, 4.0],
            "fwd_ret": np.linspace(0.1, 1.2, 12),
        }
    ).pipe(_with_missing_date)


def _with_missing_date(panel: pd.DataFrame) -> pd.DataFrame:
    """A NaT date locks the same groupby-NA behaviour as the cited function."""
    extra = pd.DataFrame(
        {
            "date": [pd.NaT],
            "symbol": ["Z"],
            "mom": [7.0],
            "vol": [1.5],
            "fwd_ret": [0.0],
        }
    )
    return pd.concat([panel, extra], ignore_index=True)


def _ranked(data: pd.DataFrame, columns=None, date_column: str = "date") -> pd.DataFrame:
    step = recipe().step_cs_rank(columns=columns, date_column=date_column)
    return step.prep(data).bake(data)


class TestQsOmegaParity:
    """Bake output equals the cited `_cross_sectional_rank` body."""

    def test_panel_matches_cited_function(self):
        data = _panel().sample(frac=1.0, random_state=0)
        expected = _qs_omega_cross_sectional_rank(data, ["mom", "vol"])
        with pytest.warns(UserWarning, match="missing values"):
            out = _ranked(data, ["mom", "vol"])

        pd.testing.assert_frame_equal(out, expected)
        assert out.loc[out["date"].isna(), ["mom", "vol"]].isna().all().all()
        pd.testing.assert_series_equal(out["date"], data["date"])
        pd.testing.assert_series_equal(out["symbol"], data["symbol"])
        pd.testing.assert_series_equal(out["fwd_ret"], data["fwd_ret"])

    def test_average_ties_and_nan_use_pandas_pct_rank(self):
        """Hand-checked ranks for the first date, so the cited helper is not the only oracle."""
        data = _panel()
        out = _ranked(data, ["mom"])
        first = out.loc[out["date"] == pd.Timestamp("2020-01-01"), "mom"]
        # values 1, 3, 3, NaN among 3 finite rows: ranks 1, 2.5, 2.5 → / 3
        expected = pd.Series([1.0 / 3.0, 2.5 / 3.0, 2.5 / 3.0, np.nan], index=first.index)
        pd.testing.assert_series_equal(first, expected, check_names=False)

    def test_custom_date_column_is_the_same_groupby(self):
        data = _panel().rename(columns={"date": "trade_date"})
        cited = _qs_omega_cross_sectional_rank(data.rename(columns={"trade_date": "date"}), ["mom"])
        cited = cited.rename(columns={"date": "trade_date"})
        out = _ranked(data, ["mom"], date_column="trade_date")
        pd.testing.assert_series_equal(out["mom"], cited["mom"])
        pd.testing.assert_series_equal(out["trade_date"], data["trade_date"])

    def test_input_frame_is_not_mutated(self):
        data = _panel()
        original = data.copy(deep=True)
        _ranked(data, ["mom", "vol"])
        pd.testing.assert_frame_equal(data, original)


class TestFoldSafety:
    """A bake frame is ranked from its own rows. prep stores no training values."""

    def test_prep_stores_no_training_distribution(self):
        data = _panel()
        prepared = recipe().step_cs_rank(columns=["mom"]).prep(data)
        step = prepared.steps[0]
        assert {item.name for item in fields(step)} == {"columns", "date_column"}
        assert step.columns == ["mom"]
        blob = " ".join(repr(getattr(step, item.name)) for item in fields(step))
        assert "10.0" not in blob

    def test_bake_ignores_the_training_values(self):
        train = _panel().iloc[:8].copy()
        test = _panel().iloc[8:].copy()
        other_train = train.copy()
        other_train["mom"] = other_train["mom"] * 1000.0 + 7.0

        first = recipe().step_cs_rank(columns=["mom"]).prep(train).bake(test)
        second = recipe().step_cs_rank(columns=["mom"]).prep(other_train).bake(test)
        cited = _qs_omega_cross_sectional_rank(test, ["mom"])

        pd.testing.assert_series_equal(first["mom"], cited["mom"])
        pd.testing.assert_series_equal(first["mom"], second["mom"])

    def test_date_blocked_fold_matches_full_panel_then_slice(self):
        """Strategy Lab ranks the panel, then splits by date. Same result."""
        data = _panel()
        cutoff = pd.Timestamp("2020-01-03")
        train = data.loc[data["date"] < cutoff].copy()
        test = data.loc[data["date"] >= cutoff].copy()
        full = _qs_omega_cross_sectional_rank(data, ["mom", "vol"])

        baked_train = recipe().step_cs_rank(columns=["mom", "vol"]).prep(train).bake(train)
        baked_test = recipe().step_cs_rank(columns=["mom", "vol"]).prep(train).bake(test)

        pd.testing.assert_frame_equal(
            baked_train[["mom", "vol"]], full.loc[train.index, ["mom", "vol"]]
        )
        pd.testing.assert_frame_equal(
            baked_test[["mom", "vol"]], full.loc[test.index, ["mom", "vol"]]
        )
        pd.testing.assert_frame_equal(
            baked_test[["mom", "vol"]],
            _qs_omega_cross_sectional_rank(test, ["mom", "vol"])[["mom", "vol"]],
        )

    def test_partial_cross_section_does_not_borrow_the_other_fold(self):
        """One date split by name is ranked only on the rows that were baked."""
        data = _panel().iloc[:4].copy()
        held_in = data.iloc[:1].copy()
        held_out = data.iloc[1:].copy()
        baked = recipe().step_cs_rank(columns=["vol"]).prep(held_in).bake(held_out)
        full = _qs_omega_cross_sectional_rank(data, ["vol"])

        assert set(np.round(baked["vol"].to_numpy(), 10)) != set(
            np.round(full.loc[held_out.index, "vol"].to_numpy(), 10)
        )
        # Three names, values 3, 2, 1 → pct ranks 1, 2/3, 1/3. Not the four-name ranks.
        pd.testing.assert_series_equal(
            baked["vol"].reset_index(drop=True),
            pd.Series([1.0, 2.0 / 3.0, 1.0 / 3.0]),
            check_names=False,
        )

    def test_step_percentile_is_not_a_within_date_rank(self):
        train = _panel().iloc[:4].copy()
        test = _panel().iloc[4:8].copy()
        cs = recipe().step_cs_rank(columns=["mom"]).prep(train).bake(test)["mom"]
        pct = (
            recipe()
            .step_percentile(columns=["mom"], as_integer=False)
            .prep(train)
            .bake(test)["mom"]
        )
        cited = _qs_omega_cross_sectional_rank(test, ["mom"])["mom"]
        pd.testing.assert_series_equal(cs, cited)
        assert not np.allclose(pct.to_numpy(dtype=float), cs.to_numpy(dtype=float), equal_nan=True)


class TestColumnSelection:
    def test_formula_excludes_the_outcome(self):
        data = _panel()
        out = recipe("fwd_ret ~ .", data).step_cs_rank().prep(data).bake(data)
        pd.testing.assert_series_equal(out["fwd_ret"], data["fwd_ret"])
        assert not out["mom"].equals(data["mom"])
        assert out["mom"].max() <= 1.0

    def test_no_univariate_fallback_onto_the_outcome(self):
        data = pd.DataFrame(
            {
                "date": pd.to_datetime(["2020-01-01", "2020-01-01"]),
                "symbol": ["A", "B"],
                "y": [5.0, 9.0],
            }
        )
        with pytest.warns(UserWarning, match="zero numeric columns"):
            out = recipe("y ~ .", data).step_cs_rank().prep(data).bake(data)
        pd.testing.assert_series_equal(out["y"], data["y"])

    def test_grouping_column_is_not_ranked(self):
        data = _panel()
        data["date_id"] = pd.factorize(data["date"], use_na_sentinel=True)[0]
        with pytest.warns(UserWarning, match="does not rank grouping column"):
            out = (
                recipe("fwd_ret ~ .", data)
                .step_cs_rank(date_column="date_id")
                .prep(data)
                .bake(data)
            )
        pd.testing.assert_series_equal(out["date_id"], data["date_id"])
        assert out["mom"].max() <= 1.0

    def test_explicit_non_numeric_column_raises(self):
        data = _panel()
        with pytest.raises(ValueError, match="non-numeric"):
            recipe().step_cs_rank(columns=["symbol"]).prep(data)

    def test_missing_date_column_raises_at_prep_and_bake(self):
        data = _panel().drop(columns=["date"])
        with pytest.raises(ValueError, match="date_column"):
            recipe().step_cs_rank(columns=["mom"]).prep(data)

        train = _panel()
        prepared = recipe().step_cs_rank(columns=["mom"]).prep(train)
        with pytest.raises(ValueError, match="date_column"):
            prepared.bake(train.drop(columns=["date"]))

    def test_empty_date_column_name_raises(self):
        with pytest.raises(ValueError, match="date_column"):
            recipe().step_cs_rank(columns=["mom"], date_column="")

    def test_selector_callable_matches_a_column_list(self):
        data = _panel()
        listed = _ranked(data, ["mom"])
        selected = _ranked(data, one_of("mom"))
        pd.testing.assert_series_equal(listed["mom"], selected["mom"])

    def test_column_absent_at_bake_is_skipped(self):
        train = _panel()
        test = train.drop(columns=["vol"])
        out = recipe().step_cs_rank(columns=["mom", "vol"]).prep(train).bake(test)
        cited = _qs_omega_cross_sectional_rank(test, ["mom"])
        pd.testing.assert_series_equal(out["mom"], cited["mom"])
        assert "vol" not in out.columns
