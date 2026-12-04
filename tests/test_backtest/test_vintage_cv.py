"""
Tests for VintageCV class.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import timedelta

from py_backtest import VintageCV, vintage_cv, create_vintage_data


class TestVintageCV:
    """Tests for VintageCV class."""

    def setup_method(self):
        """Create test vintage data"""
        # Create final data
        final_data = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=100, freq="D"),
                "value": np.random.randn(100),
                "feature": np.random.randn(100),
            }
        )

        # Create vintages
        self.vintage_data = create_vintage_data(
            final_data, date_col="date", n_revisions=3, revision_std=0.05, revision_lag="7 days"
        )

    def test_create_basic_cv(self):
        """Test creating basic VintageCV"""
        cv = VintageCV(
            data=self.vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="30 days",
            assess="10 days",
            skip=0,
            lag=0,
        )

        # Should create splits
        assert len(cv) > 0

        # Should be iterable
        splits = list(cv)
        assert len(splits) > 0

    def test_split_date_ranges(self):
        """Test split date ranges are correct"""
        cv = VintageCV(
            data=self.vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="30 days",
            assess="10 days",
            skip="5 days",
            lag="3 days",
        )

        first_split = cv[0]
        info = first_split.get_vintage_info()

        # Check training period
        assert info["training_start"] <= info["training_end"]

        # Check test period
        assert info["test_start"] <= info["test_end"]

        # Check lag (gap between train end and test start)
        # Lag may be approximate based on actual date distribution
        assert info["forecast_horizon"] >= pd.Timedelta("3 days")

        # Check test period comes after training
        assert info["test_start"] > info["training_end"]

    def test_training_data_uses_vintage(self):
        """Test training data uses vintage from vintage_date"""
        cv = VintageCV(
            data=self.vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="30 days",
            assess="10 days",
        )

        first_split = cv[0]
        train = first_split.training()
        info = first_split.get_vintage_info()

        # Training data should not have as_of_date column (it's dropped)
        assert "as_of_date" not in train.columns

        # Should have date column
        assert "date" in train.columns

        # Dates should be within training period
        assert train["date"].min() >= info["training_start"]
        assert train["date"].max() <= info["training_end"]

    def test_testing_data_uses_final_vintage(self):
        """Test testing data uses final vintage"""
        cv = VintageCV(
            data=self.vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="30 days",
            assess="10 days",
        )

        first_split = cv[0]
        test = first_split.testing()
        info = first_split.get_vintage_info()

        # Test data should not have as_of_date column
        assert "as_of_date" not in test.columns

        # Dates should be within test period
        assert test["date"].min() >= info["test_start"]
        assert test["date"].max() <= info["test_end"]

    def test_multiple_splits(self):
        """Test creating multiple splits"""
        cv = VintageCV(
            data=self.vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="20 days",
            assess="5 days",
            skip="5 days",
        )

        # Should create multiple splits
        assert len(cv) >= 3

        # Splits should progress chronologically
        splits = list(cv)
        for i in range(len(splits) - 1):
            info1 = splits[i].get_vintage_info()
            info2 = splits[i + 1].get_vintage_info()

            # Later splits should have later dates
            assert info2["training_end"] > info1["training_end"]
            assert info2["test_start"] > info1["test_start"]

    def test_slice_limit(self):
        """Test limiting number of splits"""
        cv = VintageCV(
            data=self.vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="20 days",
            assess="5 days",
            skip="5 days",
            slice_limit=3,
        )

        # Should have exactly 3 splits
        assert len(cv) == 3

    def test_insufficient_data_error(self):
        """Test error when insufficient data for splits"""
        small_data = self.vintage_data.head(30)

        with pytest.raises(ValueError, match="Not enough data to create any splits"):
            VintageCV(
                data=small_data,
                as_of_col="as_of_date",
                date_col="date",
                initial="100 days",  # Too large
                assess="10 days",
            )

    def test_missing_columns_error(self):
        """Test error with missing columns"""
        with pytest.raises(ValueError, match="not found in data"):
            VintageCV(
                data=self.vintage_data,
                as_of_col="missing_col",
                date_col="date",
                initial="30 days",
                assess="10 days",
            )

    def test_integer_period_specification(self):
        """Test using integer period specification"""
        cv = VintageCV(
            data=self.vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial=30,  # 30 unique dates
            assess=10,  # 10 unique dates
            skip=5,
        )

        # Should create splits
        assert len(cv) > 0

        first_split = cv[0]
        info = first_split.get_vintage_info()

        # Check we have data
        assert info["n_train_obs"] > 0
        assert info["n_test_obs"] > 0

    def test_vintage_cv_function(self):
        """Test vintage_cv convenience function"""
        cv = vintage_cv(
            data=self.vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="30 days",
            assess="10 days",
        )

        # Should return VintageCV object
        assert isinstance(cv, VintageCV)
        assert len(cv) > 0

    def test_repr(self):
        """Test string representation"""
        cv = VintageCV(
            data=self.vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="30 days",
            assess="10 days",
        )

        repr_str = repr(cv)
        assert "VintageCV" in repr_str
        assert "splits" in repr_str


class TestVintageSplitDataRetrieval:
    """Tests for VintageSplit data retrieval."""

    def setup_method(self):
        """Create test vintage data with known revisions"""
        # Create data where vintages have different values
        dates = pd.date_range("2023-01-01", periods=10, freq="D")

        rows = []
        for i, date in enumerate(dates):
            # First vintage (same day): value = i
            rows.append(
                {"as_of_date": date, "date": date, "value": float(i), "feature": float(i * 10)}
            )
            # Second vintage (7 days later): value = i + 0.1
            rows.append(
                {
                    "as_of_date": date + timedelta(days=7),
                    "date": date,
                    "value": float(i) + 0.1,
                    "feature": float(i * 10) + 1.0,
                }
            )
            # Final vintage (14 days later): value = i + 0.2
            rows.append(
                {
                    "as_of_date": date + timedelta(days=14),
                    "date": date,
                    "value": float(i) + 0.2,
                    "feature": float(i * 10) + 2.0,
                }
            )

        self.vintage_data = pd.DataFrame(rows)

    def test_training_uses_correct_vintage(self):
        """Test training data uses vintage at vintage_date, not final"""
        cv = VintageCV(
            data=self.vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="5 days",
            assess="2 days",
            vintage_selection="latest",
        )

        first_split = cv[0]
        train = first_split.training()
        info = first_split.get_vintage_info()

        # Training end is 2023-01-05 (index 4, value 4.0 in final data)
        # Vintage date is also 2023-01-05
        # So we should get the first vintage (as_of_date = 2023-01-05)
        # For date 2023-01-05, value should be 4.0 (not 4.1 or 4.2)

        last_train_row = train[train["date"] == info["training_end"]]
        if len(last_train_row) > 0:
            # Value should be from first vintage (exact value)
            assert last_train_row.iloc[0]["value"] == 4.0

    def test_testing_uses_final_vintage(self):
        """Test testing data uses the final vintage for the OUTCOME column.

        After the R-011 leak fix, ``testing()`` only sources the outcome
        (target) column from the final revision; predictor columns come from
        the point-in-time vintage.  The outcome column is identified via
        ``outcome_col``, so we pass ``outcome_col='value'`` here and assert the
        outcome equals the final revision (original + 0.2).
        """
        cv = VintageCV(
            data=self.vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="5 days",
            assess="2 days",
            outcome_col="value",
        )

        first_split = cv[0]
        test = first_split.testing()

        # Outcome column should use final vintage (latest as_of_date):
        # for any date in test, value should be original + 0.2.

        # Get test start date
        info = first_split.get_vintage_info()
        test_start_idx = (info["test_start"] - pd.Timestamp("2023-01-01")).days

        # Check first test row's outcome uses the final (realized) vintage.
        first_test_row = test[test["date"] == info["test_start"]]
        if len(first_test_row) > 0:
            expected_value = float(test_start_idx) + 0.2
            assert abs(first_test_row.iloc[0]["value"] - expected_value) < 0.001

        # And the predictor column must NOT be the final revision (leak guard):
        # final feature for that date = i*10 + 2.0; point-in-time (first) = i*10.
        if len(first_test_row) > 0:
            final_feature = float(test_start_idx) * 10 + 2.0
            assert first_test_row.iloc[0]["feature"] != final_feature

    def test_get_vintage_info(self):
        """Test get_vintage_info returns correct metadata"""
        cv = VintageCV(
            data=self.vintage_data,
            as_of_col="as_of_date",
            date_col="date",
            initial="5 days",
            assess="2 days",
            lag="1 day",
        )

        first_split = cv[0]
        info = first_split.get_vintage_info()

        # Check all expected keys present
        assert "vintage_date" in info
        assert "training_start" in info
        assert "training_end" in info
        assert "test_start" in info
        assert "test_end" in info
        assert "n_train_obs" in info
        assert "n_test_obs" in info
        assert "forecast_horizon" in info

        # Check types
        assert isinstance(info["vintage_date"], pd.Timestamp)
        assert isinstance(info["n_train_obs"], (int, np.integer))
        assert isinstance(info["n_test_obs"], (int, np.integer))
        assert isinstance(info["forecast_horizon"], pd.Timedelta)

        # Check forecast horizon (may be approximate based on date distribution)
        assert info["forecast_horizon"] >= pd.Timedelta("1 day")


class TestVintageCVGroupBy:
    """Regression tests: VintageCV must not silently collapse panel groups.

    Two series that share observation dates and as-of dates (two countries)
    raise ValueError naming group_by when group_by is omitted. Passing
    group_by keeps every series.
    """

    def setup_method(self):
        """2-group panel vintage data sharing one date axis (as in the report)."""
        dates = pd.date_range("2023-01-01", periods=10, freq="D")
        self.panel_data = pd.DataFrame(
            [
                {"date": d, "as_of_date": d, "group": g, "value": (1.0 if g == "A" else 100.0)}
                for d in dates
                for g in ["A", "B"]
            ]
        )

    def test_training_without_group_by_raises(self):
        """Two countries sharing dates, no group_by: ValueError names group_by."""
        with pytest.raises(ValueError, match="group_by"):
            VintageCV(
                data=self.panel_data,
                as_of_col="as_of_date",
                date_column="date",
                initial=5,
                assess=3,
                vintage_selection="latest",
            )

    def test_training_with_group_by_keeps_both_groups(self):
        """The fix: VintageCV(..., group_by='group') keeps every group."""
        cv = VintageCV(
            data=self.panel_data,
            as_of_col="as_of_date",
            date_column="date",
            initial=5,
            assess=3,
            vintage_selection="latest",
            group_by="group",
        )
        train = cv[0].training()

        # 5 dates x 2 groups = 10 rows, both groups present
        assert len(train) == 10
        assert sorted(train["group"].unique()) == ["A", "B"]
        assert (train.loc[train["group"] == "A", "value"] == 1.0).all()
        assert (train.loc[train["group"] == "B", "value"] == 100.0).all()

    def test_testing_with_group_by_keeps_both_groups(self):
        """VintageRSplit.testing() has its own independent groupby(date_col)
        calls (final-vintage outcome selection and point-in-time predictor
        selection) that must also respect group_by."""
        cv = VintageCV(
            data=self.panel_data,
            as_of_col="as_of_date",
            date_column="date",
            initial=5,
            assess=3,
            vintage_selection="latest",
            group_by="group",
            outcome_col="value",
        )
        test = cv[0].testing()

        assert len(test) == 6  # 3 test dates x 2 groups
        assert sorted(test["group"].unique()) == ["A", "B"]
        assert (test.loc[test["group"] == "A", "value"] == 1.0).all()
        assert (test.loc[test["group"] == "B", "value"] == 100.0).all()

    def test_testing_outcome_not_cross_contaminated_between_groups(self):
        """The final-revision outcome overlay must match truth to its OWN
        group, not silently use another group's row that shares the date
        (the exact way an un-grouped Series.map(date -> outcome) would leak
        one group's realized value onto a different group's row)."""
        dates = pd.date_range("2023-01-01", periods=8, freq="D")
        rows = []
        for d in dates:
            for g, base in [("A", 1.0), ("B", 100.0)]:
                # First (point-in-time) release, and a later final revision
                rows.append({"date": d, "as_of_date": d, "group": g, "value": base + 0.5})
                rows.append(
                    {
                        "date": d,
                        "as_of_date": d + timedelta(days=3),
                        "group": g,
                        "value": base,
                    }
                )
        data = pd.DataFrame(rows)

        cv = VintageCV(
            data=data,
            as_of_col="as_of_date",
            date_column="date",
            initial=4,
            assess=2,
            vintage_selection="latest",
            group_by="group",
            outcome_col="value",
        )
        test = cv[0].testing()

        # Group A's realized outcome must be ~1.0 (not B's ~100.0) and vice versa
        assert np.allclose(test.loc[test["group"] == "A", "value"], 1.0)
        assert np.allclose(test.loc[test["group"] == "B", "value"], 100.0)

    def test_group_by_column_not_found_raises(self):
        """Constructor validates group_by columns exist (catches typos)."""
        with pytest.raises(ValueError, match="group_col column"):
            VintageCV(
                data=self.panel_data,
                as_of_col="as_of_date",
                date_column="date",
                initial=5,
                assess=3,
                group_by="nonexistent_column",
            )


class TestVintageCVStep:
    """VintageCV(step=): the origin stride, independent of skip + assess."""

    @staticmethod
    def _data():
        rng = np.random.default_rng(0)
        d = pd.date_range("2020-01-01", periods=24, freq="MS")
        x = rng.normal(size=24)
        return create_vintage_data(
            pd.DataFrame({"date": d, "x": x, "y": 2 * x}),
            date_column="date",
            n_revisions=2,
            revision_std=0.02,
            seed=1,
        )

    BASE = dict(as_of_col="as_of_date", date_column="date", initial=12, assess=3)

    def _vintage_dates(self, cv):
        return [pd.Timestamp(s.split.vintage_date) for s in cv]

    def test_default_keeps_legacy_stride(self):
        cv = VintageCV(self._data(), **self.BASE)
        assert cv.step == 3
        assert [str(v.date()) for v in self._vintage_dates(cv)] == [
            "2020-12-01",
            "2021-03-01",
            "2021-06-01",
            "2021-09-01",
        ]
        none = VintageCV(self._data(), step=None, **self.BASE)
        assert self._vintage_dates(none) == self._vintage_dates(cv)

    def test_legacy_stride_includes_skip(self):
        cv = VintageCV(self._data(), skip=1, **self.BASE)
        assert cv.step == 4

    def test_step_one_gives_overlapping_folds(self):
        cv = VintageCV(self._data(), step=1, **self.BASE)
        assert len(cv) == 10
        vd = self._vintage_dates(cv)
        assert all(0 < (b - a).days <= 31 for a, b in zip(vd, vd[1:]))
        starts = [s.split.training_start for s in cv]
        assert len(set(starts)) == len(starts)

    def test_period_string_matches_int(self):
        a = VintageCV(self._data(), step=2, **self.BASE)
        b = VintageCV(self._data(), step="2 months", **self.BASE)
        assert self._vintage_dates(a) == self._vintage_dates(b)
        assert b.step == 2

    def test_expanding_pins_start(self):
        cv = VintageCV(self._data(), step=1, expanding=True, **self.BASE)
        assert len({s.split.training_start for s in cv}) == 1
        assert len(cv) == 10

    def test_slice_limit_truncates(self):
        assert len(VintageCV(self._data(), step=1, slice_limit=3, **self.BASE)) == 3

    def test_invalid_step(self):
        with pytest.raises(ValueError, match="step"):
            VintageCV(self._data(), step=0, **self.BASE)
        with pytest.raises(ValueError, match="skip"):
            VintageCV(self._data(), step=1, skip=1, **self.BASE)

    def test_step_is_keyword_only_and_in_repr(self):
        import inspect

        param = inspect.signature(VintageCV.__init__).parameters["step"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert "step=1 dates" in repr(VintageCV(self._data(), step=1, **self.BASE))

    def test_vintage_cv_function_forwards_step(self):
        cv = vintage_cv(self._data(), step=1, **self.BASE)
        assert cv.step == 1 and len(cv) == 10
        assert len(vintage_cv(self._data(), **self.BASE)) == 4

    def test_docstring_documents_step_without_sliding_claim(self):
        for doc in (VintageCV.__init__.__doc__, vintage_cv.__doc__):
            assert "step" in doc and "sliding" not in doc
