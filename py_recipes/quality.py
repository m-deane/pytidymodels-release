"""
Data quality assessment for py-recipes.

Provides DataQualityReport for comprehensive quality analysis including
missing data patterns, outlier detection, distribution checks, and
duplicate detection. Produces a composite quality score.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from scipy import stats

from py_recipes.profiling import DataProfile


@dataclass
class DataQualityIssue:
    """A single data quality issue found during assessment.

    Attributes
    ----------
    column : str
        The column name affected (or "__dataset__" for row-level issues).
    severity : str
        One of "low", "medium", "high", "critical".
    category : str
        One of "missing", "outlier", "distribution", "duplicate", "type", "cardinality".
    message : str
        Human-readable description of the issue.
    """

    column: str
    severity: Literal["low", "medium", "high", "critical"]
    category: Literal["missing", "outlier", "distribution", "duplicate", "type", "cardinality"]
    message: str


class DataQualityReport:
    """Comprehensive data quality assessment.

    Analyzes a DataFrame for missing data patterns, outliers,
    distribution issues, duplicates, and produces a composite quality score.

    Parameters
    ----------
    data : pd.DataFrame
        The DataFrame to assess.
    profile : DataProfile, optional
        Pre-computed profile. If None, one is created internally.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({"x": [1, 2, 3, 100], "y": [1.0, None, 3.0, 4.0]})
    >>> report = DataQualityReport(df)
    >>> print(report.score())
    >>> print(len(report.issues()))
    """

    def __init__(self, data: pd.DataFrame, profile: Optional[DataProfile] = None):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")

        self._data = data
        self._profile = profile if profile is not None else DataProfile(data)
        self._issues: List[DataQualityIssue] = []
        self._missing_analysis: Dict[str, Any] = {}
        self._outlier_counts: Dict[str, int] = {}
        self._duplicate_count: int = 0
        self._score: Optional[float] = None

        self._analyze()

    @property
    def profile(self) -> DataProfile:
        """The DataProfile used by this report."""
        return self._profile

    def issues(self) -> List[DataQualityIssue]:
        """Return all detected data quality issues.

        Returns
        -------
        list of DataQualityIssue
        """
        return list(self._issues)

    def score(self) -> float:
        """Return the composite quality score (0-100).

        The score is computed from four components:
        - Completeness (30%): based on overall missing rate
        - Uniqueness (20%): based on duplicate row rate
        - Validity (30%): based on outlier rate and type issues
        - Consistency (20%): based on distribution issues and cardinality

        Returns
        -------
        float
            Quality score between 0 and 100.
        """
        if self._score is not None:
            return self._score

        completeness = self._compute_completeness_score()
        uniqueness = self._compute_uniqueness_score()
        validity = self._compute_validity_score()
        consistency = self._compute_consistency_score()

        self._score = round(
            completeness * 0.30 + uniqueness * 0.20 + validity * 0.30 + consistency * 0.20,
            1,
        )
        return self._score

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the report to a dictionary.

        Returns
        -------
        dict
            JSON-serializable dictionary.
        """
        return {
            "n_rows": self._profile.n_rows,
            "n_cols": self._profile.n_cols,
            "score": self.score(),
            "issues": [
                {
                    "column": i.column,
                    "severity": i.severity,
                    "category": i.category,
                    "message": i.message,
                }
                for i in self._issues
            ],
            "missing_analysis": self._missing_analysis,
            "outlier_counts": self._outlier_counts,
            "duplicate_count": self._duplicate_count,
        }

    def to_html(self) -> str:
        """Render the report as an HTML page.

        Returns
        -------
        str
            HTML string.
        """
        score = self.score()

        # Color the score
        if score >= 80:
            score_color = "#4CAF50"
        elif score >= 60:
            score_color = "#FF9800"
        else:
            score_color = "#d32f2f"

        severity_colors = {
            "critical": "#d32f2f",
            "high": "#FF5722",
            "medium": "#FF9800",
            "low": "#FFC107",
        }

        html_parts = [
            "<html><head><style>",
            "body { font-family: sans-serif; margin: 20px; }",
            "table { border-collapse: collapse; width: 100%; margin-bottom: 20px; }",
            "th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }",
            "th { background-color: #4CAF50; color: white; }",
            "tr:nth-child(even) { background-color: #f2f2f2; }",
            ".score { font-size: 48px; font-weight: bold; }",
            ".section { margin-top: 20px; }",
            "</style></head><body>",
            f"<h1>Data Quality Report</h1>",
            f"<p>Rows: {self._profile.n_rows} | Columns: {self._profile.n_cols}</p>",
            f"<div class='section'><h2>Quality Score</h2>",
            f"<p class='score' style='color: {score_color}'>{score}/100</p></div>",
        ]

        # Issues table
        if self._issues:
            html_parts.append("<div class='section'><h2>Issues Found</h2>")
            html_parts.append(
                "<table><tr><th>Column</th><th>Severity</th>"
                "<th>Category</th><th>Message</th></tr>"
            )
            for issue in sorted(
                self._issues,
                key=lambda i: (
                    {"critical": 0, "high": 1, "medium": 2, "low": 3}[i.severity],
                    i.column,
                ),
            ):
                color = severity_colors.get(issue.severity, "#000")
                html_parts.append(
                    f"<tr><td>{issue.column}</td>"
                    f"<td style='color: {color}'>{issue.severity}</td>"
                    f"<td>{issue.category}</td>"
                    f"<td>{issue.message}</td></tr>"
                )
            html_parts.append("</table></div>")
        else:
            html_parts.append("<div class='section'><h2>No Issues Found</h2></div>")

        # Outlier summary
        if self._outlier_counts:
            html_parts.append("<div class='section'><h2>Outlier Counts (IQR Method)</h2><ul>")
            for col, count in sorted(self._outlier_counts.items()):
                html_parts.append(f"<li><b>{col}</b>: {count} outliers</li>")
            html_parts.append("</ul></div>")

        html_parts.append("</body></html>")
        return "\n".join(html_parts)

    # ------------------------------------------------------------------ #
    #  Analysis methods
    # ------------------------------------------------------------------ #

    def _analyze(self):
        """Run the full quality assessment."""
        self._analyze_missing()
        self._analyze_outliers()
        self._analyze_distributions()
        self._analyze_duplicates()
        self._analyze_types()
        self._analyze_cardinality()

    def _analyze_missing(self):
        """Analyze missing data patterns."""
        if self._profile.n_rows == 0:
            return

        total_cells = self._profile.n_rows * self._profile.n_cols
        total_missing = sum(p.missing_count for p in self._profile.columns.values())
        overall_pct = (total_missing / total_cells * 100) if total_cells > 0 else 0.0

        self._missing_analysis["overall_missing_pct"] = round(overall_pct, 2)
        self._missing_analysis["columns_with_missing"] = sum(
            1 for p in self._profile.columns.values() if p.missing_count > 0
        )

        # Per-column missing issues
        for col, p in self._profile.columns.items():
            if p.missing_pct > 80:
                self._issues.append(
                    DataQualityIssue(
                        column=col,
                        severity="critical",
                        category="missing",
                        message=f"Very high missing rate: {p.missing_pct:.1f}%",
                    )
                )
            elif p.missing_pct > 50:
                self._issues.append(
                    DataQualityIssue(
                        column=col,
                        severity="high",
                        category="missing",
                        message=f"High missing rate: {p.missing_pct:.1f}%",
                    )
                )
            elif p.missing_pct > 20:
                self._issues.append(
                    DataQualityIssue(
                        column=col,
                        severity="medium",
                        category="missing",
                        message=f"Notable missing rate: {p.missing_pct:.1f}%",
                    )
                )
            elif p.missing_pct > 5:
                self._issues.append(
                    DataQualityIssue(
                        column=col,
                        severity="low",
                        category="missing",
                        message=f"Some missing values: {p.missing_pct:.1f}%",
                    )
                )

        # MCAR/MAR/MNAR heuristic
        missing_cols = [col for col, p in self._profile.columns.items() if p.missing_count > 0]
        if len(missing_cols) >= 2:
            missing_matrix = self._data[missing_cols].isna().astype(int)
            corr = missing_matrix.corr()
            # If missing patterns are correlated, likely MAR
            upper_tri = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
            max_corr = upper_tri.max().max() if upper_tri.size > 0 else 0.0
            if pd.notna(max_corr) and max_corr > 0.5:
                self._missing_analysis["pattern"] = "MAR"
                self._missing_analysis["pattern_detail"] = (
                    "Missing values appear correlated across columns (likely Missing At Random)"
                )
            else:
                self._missing_analysis["pattern"] = "MCAR"
                self._missing_analysis["pattern_detail"] = (
                    "Missing values appear independent (likely Missing Completely At Random)"
                )
        elif len(missing_cols) == 1:
            self._missing_analysis["pattern"] = "unknown"
            self._missing_analysis["pattern_detail"] = (
                "Only one column has missing values; cannot assess pattern"
            )
        else:
            self._missing_analysis["pattern"] = "none"
            self._missing_analysis["pattern_detail"] = "No missing values"

    def _analyze_outliers(self):
        """Detect outliers using the IQR method on numeric columns."""
        for col, p in self._profile.columns.items():
            if p.inferred_type != "numeric" or p.q25 is None or p.q75 is None:
                continue

            series = self._data[col].dropna()
            if len(series) == 0:
                continue

            iqr = p.q75 - p.q25
            if iqr == 0:
                continue

            lower_bound = p.q25 - 1.5 * iqr
            upper_bound = p.q75 + 1.5 * iqr
            outlier_mask = (series < lower_bound) | (series > upper_bound)
            n_outliers = int(outlier_mask.sum())

            if n_outliers > 0:
                self._outlier_counts[col] = n_outliers
                pct = n_outliers / len(series) * 100

                if pct > 10:
                    severity = "high"
                elif pct > 5:
                    severity = "medium"
                else:
                    severity = "low"

                self._issues.append(
                    DataQualityIssue(
                        column=col,
                        severity=severity,
                        category="outlier",
                        message=f"{n_outliers} outliers ({pct:.1f}%) detected via IQR method",
                    )
                )

    def _analyze_distributions(self):
        """Check normality of numeric columns."""
        for col, p in self._profile.columns.items():
            if p.inferred_type != "numeric":
                continue

            series = self._data[col].dropna()
            if len(series) < 8:
                continue

            try:
                if len(series) <= 5000:
                    stat, p_value = stats.shapiro(series.values[:5000])
                else:
                    stat, p_value = stats.normaltest(series.values)

                if p_value < 0.01:
                    self._issues.append(
                        DataQualityIssue(
                            column=col,
                            severity="low",
                            category="distribution",
                            message=f"Non-normal distribution (p={p_value:.4f})",
                        )
                    )
            except Exception:
                pass

            # Skewness warning
            if p.skewness is not None and abs(p.skewness) > 3:
                self._issues.append(
                    DataQualityIssue(
                        column=col,
                        severity="medium",
                        category="distribution",
                        message=f"Extreme skewness: {p.skewness:.2f}",
                    )
                )

    def _analyze_duplicates(self):
        """Detect exact row duplicates."""
        if self._profile.n_rows == 0:
            return

        n_dupes = int(self._data.duplicated().sum())
        self._duplicate_count = n_dupes

        if n_dupes > 0:
            pct = n_dupes / self._profile.n_rows * 100
            if pct > 20:
                severity = "high"
            elif pct > 5:
                severity = "medium"
            else:
                severity = "low"

            self._issues.append(
                DataQualityIssue(
                    column="__dataset__",
                    severity=severity,
                    category="duplicate",
                    message=f"{n_dupes} duplicate rows ({pct:.1f}%)",
                )
            )

    def _analyze_types(self):
        """Flag potential type issues."""
        for col, p in self._profile.columns.items():
            # Constant column
            if p.unique_count <= 1 and p.count > 0 and p.missing_count < p.count:
                self._issues.append(
                    DataQualityIssue(
                        column=col,
                        severity="medium",
                        category="type",
                        message="Constant column (zero variance)",
                    )
                )

            # ID column in dataset (usually shouldn't be used as predictor)
            if p.inferred_type == "id":
                self._issues.append(
                    DataQualityIssue(
                        column=col,
                        severity="low",
                        category="type",
                        message="Potential ID/key column (all unique values)",
                    )
                )

    def _analyze_cardinality(self):
        """Flag high-cardinality categoricals."""
        for col, p in self._profile.columns.items():
            if p.inferred_type != "categorical" or p.cardinality is None:
                continue

            if p.cardinality > 100:
                self._issues.append(
                    DataQualityIssue(
                        column=col,
                        severity="medium",
                        category="cardinality",
                        message=f"High cardinality: {p.cardinality} unique values",
                    )
                )
            elif p.cardinality > 50:
                self._issues.append(
                    DataQualityIssue(
                        column=col,
                        severity="low",
                        category="cardinality",
                        message=f"Moderate cardinality: {p.cardinality} unique values",
                    )
                )

    # ------------------------------------------------------------------ #
    #  Score components
    # ------------------------------------------------------------------ #

    def _compute_completeness_score(self) -> float:
        """Score based on missing data (100 = no missing)."""
        if self._profile.n_rows == 0 or self._profile.n_cols == 0:
            return 100.0

        total_cells = self._profile.n_rows * self._profile.n_cols
        total_missing = sum(p.missing_count for p in self._profile.columns.values())
        missing_rate = total_missing / total_cells
        return max(0.0, (1 - missing_rate) * 100)

    def _compute_uniqueness_score(self) -> float:
        """Score based on duplicate rows (100 = no duplicates)."""
        if self._profile.n_rows == 0:
            return 100.0
        dupe_rate = self._duplicate_count / self._profile.n_rows
        return max(0.0, (1 - dupe_rate) * 100)

    def _compute_validity_score(self) -> float:
        """Score based on outlier rate and type issues."""
        if self._profile.n_rows == 0:
            return 100.0

        # Outlier penalty: average outlier rate across numeric columns
        numeric_cols = [
            col for col, p in self._profile.columns.items() if p.inferred_type == "numeric"
        ]
        if numeric_cols:
            total_outliers = sum(self._outlier_counts.get(c, 0) for c in numeric_cols)
            total_values = sum(
                self._profile.columns[c].count - self._profile.columns[c].missing_count
                for c in numeric_cols
            )
            outlier_rate = total_outliers / max(total_values, 1)
        else:
            outlier_rate = 0.0

        # Type issue penalty
        type_issues = sum(1 for i in self._issues if i.category == "type")
        type_penalty = min(type_issues * 5, 20)

        return max(0.0, (1 - outlier_rate) * 100 - type_penalty)

    def _compute_consistency_score(self) -> float:
        """Score based on distribution and cardinality issues."""
        # Penalize for distribution and cardinality issues
        dist_issues = sum(
            1
            for i in self._issues
            if i.category in ("distribution", "cardinality") and i.severity in ("medium", "high")
        )
        penalty = min(dist_issues * 8, 40)
        return max(0.0, 100.0 - penalty)
