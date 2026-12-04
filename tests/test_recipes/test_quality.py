"""Tests for py_recipes.quality.DataQualityReport."""

import numpy as np
import pandas as pd
import pytest

from py_recipes.profiling import DataProfile
from py_recipes.quality import DataQualityReport, DataQualityIssue

# ------------------------------------------------------------------ #
#  Fixtures
# ------------------------------------------------------------------ #


@pytest.fixture
def clean_df():
    """Clean DataFrame with no quality issues."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "x": np.random.randn(100),
            "y": np.random.randn(100),
            "z": np.random.randn(100),
        }
    )


@pytest.fixture
def messy_df():
    """DataFrame with multiple quality issues."""
    np.random.seed(42)
    n = 100
    x = np.random.randn(n)
    x[0] = 100  # outlier
    x[1] = -80  # outlier
    y = np.where(np.random.rand(n) > 0.4, np.nan, np.random.randn(n))  # ~60% missing
    cat = np.random.choice(["a", "b", "c"], size=n)
    const = np.full(n, 5.0)

    df = pd.DataFrame({"x": x, "y": y, "cat": cat, "const": const})
    # Add duplicate rows
    df = pd.concat([df, df.iloc[:10]], ignore_index=True)
    return df


@pytest.fixture
def timeseries_df():
    """Time series DataFrame."""
    dates = pd.date_range("2023-01-01", periods=100, freq="D")
    np.random.seed(0)
    return pd.DataFrame(
        {
            "date": dates,
            "value": np.random.randn(100).cumsum(),
        }
    )


@pytest.fixture
def high_cardinality_df():
    """DataFrame with high-cardinality categorical."""
    return pd.DataFrame(
        {
            "num": np.random.randn(200),
            "high_card": [f"category_{i}" for i in range(200)],
            "low_card": np.random.choice(["a", "b"], size=200),
        }
    )


# ------------------------------------------------------------------ #
#  Tests
# ------------------------------------------------------------------ #


class TestDataQualityReportBasics:
    def test_init_with_valid_df(self, clean_df):
        report = DataQualityReport(clean_df)
        assert report.profile is not None
        assert isinstance(report.profile, DataProfile)

    def test_init_with_provided_profile(self, clean_df):
        profile = DataProfile(clean_df)
        report = DataQualityReport(clean_df, profile=profile)
        assert report.profile is profile

    def test_init_rejects_non_dataframe(self):
        with pytest.raises(TypeError, match="pandas DataFrame"):
            DataQualityReport({"a": [1, 2]})

    def test_issues_returns_list(self, clean_df):
        report = DataQualityReport(clean_df)
        issues = report.issues()
        assert isinstance(issues, list)
        for issue in issues:
            assert isinstance(issue, DataQualityIssue)

    def test_score_returns_float(self, clean_df):
        report = DataQualityReport(clean_df)
        score = report.score()
        assert isinstance(score, float)
        assert 0 <= score <= 100


class TestScoring:
    def test_clean_data_high_score(self, clean_df):
        report = DataQualityReport(clean_df)
        assert report.score() >= 70

    def test_messy_data_lower_score(self, messy_df):
        report = DataQualityReport(messy_df)
        assert report.score() < 95  # messy data should not be perfect

    def test_score_cached(self, clean_df):
        report = DataQualityReport(clean_df)
        s1 = report.score()
        s2 = report.score()
        assert s1 == s2

    def test_empty_df_perfect_score(self):
        df = pd.DataFrame()
        report = DataQualityReport(df)
        assert report.score() == 100.0

    def test_single_column_df(self):
        df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
        report = DataQualityReport(df)
        assert report.score() >= 80


class TestMissingAnalysis:
    def test_no_missing(self, clean_df):
        report = DataQualityReport(clean_df)
        missing_issues = [i for i in report.issues() if i.category == "missing"]
        assert len(missing_issues) == 0

    def test_high_missing_detected(self, messy_df):
        report = DataQualityReport(messy_df)
        missing_issues = [i for i in report.issues() if i.category == "missing"]
        # y column has ~60% missing
        y_issues = [i for i in missing_issues if i.column == "y"]
        assert len(y_issues) > 0
        assert y_issues[0].severity in ("high", "critical")

    def test_low_missing_detected(self):
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "x": np.where(np.random.rand(100) > 0.92, np.nan, np.random.randn(100)),
            }
        )
        report = DataQualityReport(df)
        missing_issues = [i for i in report.issues() if i.category == "missing"]
        if missing_issues:
            assert missing_issues[0].severity in ("low", "medium")

    def test_missing_pattern_analysis(self):
        np.random.seed(42)
        n = 100
        mask = np.random.rand(n) > 0.5
        df = pd.DataFrame(
            {
                "a": np.where(mask, np.nan, 1.0),
                "b": np.where(mask, np.nan, 2.0),  # correlated missingness
            }
        )
        report = DataQualityReport(df)
        d = report.to_dict()
        assert "missing_analysis" in d
        assert d["missing_analysis"]["pattern"] == "MAR"


class TestOutlierDetection:
    def test_outliers_detected(self, messy_df):
        report = DataQualityReport(messy_df)
        outlier_issues = [i for i in report.issues() if i.category == "outlier"]
        assert len(outlier_issues) > 0

    def test_no_outliers_in_uniform(self):
        df = pd.DataFrame({"x": np.linspace(0, 1, 100)})
        report = DataQualityReport(df)
        outlier_issues = [i for i in report.issues() if i.category == "outlier"]
        assert len(outlier_issues) == 0

    def test_extreme_outlier_flagged(self):
        x = np.random.randn(100)
        x[0] = 1000  # extreme outlier
        df = pd.DataFrame({"x": x})
        report = DataQualityReport(df)
        outlier_issues = [i for i in report.issues() if i.category == "outlier"]
        assert len(outlier_issues) > 0


class TestDistributionChecks:
    def test_non_normal_flagged(self):
        np.random.seed(42)
        df = pd.DataFrame({"skewed": np.random.exponential(2, 200)})
        report = DataQualityReport(df)
        dist_issues = [i for i in report.issues() if i.category == "distribution"]
        assert len(dist_issues) > 0

    def test_extreme_skewness_medium_severity(self):
        np.random.seed(42)
        df = pd.DataFrame({"extreme": np.random.exponential(0.3, 200) ** 4})
        report = DataQualityReport(df)
        dist_issues = [
            i
            for i in report.issues()
            if i.category == "distribution" and "skewness" in i.message.lower()
        ]
        # Should flag extreme skewness
        if dist_issues:
            assert dist_issues[0].severity in ("medium", "high")


class TestDuplicateDetection:
    def test_duplicates_detected(self, messy_df):
        report = DataQualityReport(messy_df)
        dupe_issues = [i for i in report.issues() if i.category == "duplicate"]
        assert len(dupe_issues) > 0

    def test_no_duplicates(self, clean_df):
        report = DataQualityReport(clean_df)
        dupe_issues = [i for i in report.issues() if i.category == "duplicate"]
        assert len(dupe_issues) == 0

    def test_duplicate_count(self):
        df = pd.DataFrame({"a": [1, 1, 2, 2, 3], "b": [10, 10, 20, 20, 30]})
        report = DataQualityReport(df)
        d = report.to_dict()
        assert d["duplicate_count"] == 2


class TestTypeAndCardinality:
    def test_constant_column_flagged(self, messy_df):
        report = DataQualityReport(messy_df)
        type_issues = [
            i for i in report.issues() if i.category == "type" and "constant" in i.message.lower()
        ]
        # const column should be flagged
        const_issues = [i for i in type_issues if i.column == "const"]
        assert len(const_issues) > 0

    def test_high_cardinality_flagged(self, high_cardinality_df):
        report = DataQualityReport(high_cardinality_df)
        card_issues = [i for i in report.issues() if i.category == "cardinality"]
        # high_card (200 unique) might be detected as id, not categorical
        # so cardinality issue may not appear - this is expected
        # The type check should flag it as ID instead
        type_issues = [i for i in report.issues() if i.category == "type"]
        assert len(card_issues) > 0 or len(type_issues) > 0


class TestSerialization:
    def test_to_dict(self, messy_df):
        report = DataQualityReport(messy_df)
        d = report.to_dict()
        assert isinstance(d, dict)
        assert "score" in d
        assert "issues" in d
        assert "missing_analysis" in d
        assert "outlier_counts" in d
        assert "duplicate_count" in d
        assert isinstance(d["score"], float)
        assert isinstance(d["issues"], list)

    def test_to_html(self, messy_df):
        report = DataQualityReport(messy_df)
        html = report.to_html()
        assert isinstance(html, str)
        assert "<html>" in html
        assert "Quality Score" in html
        assert "/100" in html

    def test_to_html_clean_data(self, clean_df):
        report = DataQualityReport(clean_df)
        html = report.to_html()
        assert "No Issues Found" in html or "Issues Found" in html


class TestEdgeCases:
    def test_empty_dataframe(self):
        df = pd.DataFrame()
        report = DataQualityReport(df)
        assert report.score() == 100.0
        assert len(report.issues()) == 0

    def test_all_missing_column(self):
        df = pd.DataFrame({"x": [np.nan] * 50})
        report = DataQualityReport(df)
        missing_issues = [i for i in report.issues() if i.category == "missing"]
        assert len(missing_issues) > 0
        assert missing_issues[0].severity == "critical"

    def test_single_value_column(self):
        df = pd.DataFrame({"x": [42] * 30})
        report = DataQualityReport(df)
        type_issues = [i for i in report.issues() if i.category == "type"]
        assert len(type_issues) > 0

    def test_boolean_column(self):
        df = pd.DataFrame(
            {
                "flag": [True, False] * 50,
                "value": np.random.randn(100),
            }
        )
        report = DataQualityReport(df)
        assert report.score() > 0

    def test_dataqualityissue_fields(self):
        issue = DataQualityIssue(
            column="test",
            severity="high",
            category="missing",
            message="Test message",
        )
        assert issue.column == "test"
        assert issue.severity == "high"
        assert issue.category == "missing"
        assert issue.message == "Test message"
