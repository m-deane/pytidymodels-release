"""
Data profiling for py-recipes.

Provides DataProfile for comprehensive DataFrame analysis including
per-column statistics, type inference, correlations, and warnings.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class ColumnProfile:
    """Profile for a single DataFrame column."""

    name: str
    dtype: str
    count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    unique_pct: float
    inferred_type: str

    # Numeric stats (None for non-numeric)
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    median: Optional[float] = None
    q25: Optional[float] = None
    q75: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None

    # Categorical stats (None for non-categorical)
    top_values: Optional[Dict[str, int]] = None
    cardinality: Optional[int] = None

    # Datetime stats (None for non-datetime)
    min_date: Optional[str] = None
    max_date: Optional[str] = None
    frequency_detected: Optional[str] = None


@dataclass
class ProfileWarning:
    """Warning generated during profiling."""

    column: str
    category: str
    message: str


class DataProfile:
    """Comprehensive data profiling for a DataFrame.

    Analyzes each column for statistics, type inference, correlations,
    and potential data quality warnings.

    Parameters
    ----------
    data : pd.DataFrame
        The DataFrame to profile.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]})
    >>> profile = DataProfile(df)
    >>> summary = profile.summary()
    >>> print(summary.columns.tolist())
    """

    def __init__(self, data: pd.DataFrame):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")

        self._data = data
        self._columns: Dict[str, ColumnProfile] = {}
        self._correlations: Optional[pd.DataFrame] = None
        self._warnings: List[ProfileWarning] = []
        self._n_rows = len(data)
        self._n_cols = len(data.columns)

        self._analyze()

    @property
    def n_rows(self) -> int:
        """Number of rows in the DataFrame."""
        return self._n_rows

    @property
    def n_cols(self) -> int:
        """Number of columns in the DataFrame."""
        return self._n_cols

    @property
    def columns(self) -> Dict[str, ColumnProfile]:
        """Per-column profile data."""
        return self._columns

    @property
    def correlations(self) -> Optional[pd.DataFrame]:
        """Pearson correlation matrix for numeric columns."""
        return self._correlations

    @property
    def warnings(self) -> List[ProfileWarning]:
        """List of profiling warnings."""
        return self._warnings

    def _analyze(self):
        """Run the full profiling analysis."""
        for col in self._data.columns:
            self._columns[col] = self._profile_column(col)

        self._compute_correlations()
        self._generate_warnings()

    def _infer_type(self, series: pd.Series, col_name: str) -> str:
        """Infer the logical type of a column.

        Returns one of: numeric, categorical, datetime, boolean, id
        """
        if pd.api.types.is_bool_dtype(series):
            return "boolean"

        if pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"

        if pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()
            n_unique = non_null.nunique()
            n_total = len(non_null)

            # Check for ID column: all unique integers
            if n_total > 0 and n_unique == n_total and pd.api.types.is_integer_dtype(series):
                # Heuristic: sequential or near-sequential integers are likely IDs
                if n_total > 10:
                    return "id"

            # Low-cardinality integer might be categorical
            if pd.api.types.is_integer_dtype(series) and n_total > 0:
                if n_unique <= 10 and n_unique / max(n_total, 1) < 0.05:
                    return "categorical"

            return "numeric"

        if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
            non_null = series.dropna()
            n_unique = non_null.nunique()
            n_total = len(non_null)

            # Try to detect datetime strings
            if n_total > 0 and n_total <= 1000:
                sample = non_null.head(min(20, n_total))
                try:
                    pd.to_datetime(sample)
                    return "datetime"
                except (ValueError, TypeError):
                    pass

            # Check for ID: all unique strings
            if n_total > 10 and n_unique == n_total:
                return "id"

            return "categorical"

        return "categorical"

    def _profile_column(self, col: str) -> ColumnProfile:
        """Build a ColumnProfile for a single column."""
        series = self._data[col]
        n = len(series)
        missing_count = int(series.isna().sum())
        missing_pct = (missing_count / n * 100) if n > 0 else 0.0
        non_null = series.dropna()
        unique_count = int(non_null.nunique())
        unique_pct = (unique_count / n * 100) if n > 0 else 0.0

        inferred_type = self._infer_type(series, col)

        profile = ColumnProfile(
            name=col,
            dtype=str(series.dtype),
            count=n,
            missing_count=missing_count,
            missing_pct=round(missing_pct, 2),
            unique_count=unique_count,
            unique_pct=round(unique_pct, 2),
            inferred_type=inferred_type,
        )

        # Numeric stats
        if pd.api.types.is_numeric_dtype(series) and inferred_type in ("numeric", "id"):
            if len(non_null) > 0:
                profile.mean = float(non_null.mean())
                profile.std = float(non_null.std()) if len(non_null) > 1 else 0.0
                profile.min = float(non_null.min())
                profile.max = float(non_null.max())
                profile.median = float(non_null.median())
                profile.q25 = float(non_null.quantile(0.25))
                profile.q75 = float(non_null.quantile(0.75))
                if len(non_null) > 2:
                    profile.skewness = float(non_null.skew())
                    profile.kurtosis = float(non_null.kurtosis())

        # Categorical stats
        if inferred_type == "categorical" or (
            pd.api.types.is_object_dtype(series) and inferred_type != "datetime"
        ):
            if len(non_null) > 0:
                vc = non_null.value_counts().head(10)
                profile.top_values = {str(k): int(v) for k, v in vc.items()}
                profile.cardinality = unique_count

        # Datetime stats
        if inferred_type == "datetime" or pd.api.types.is_datetime64_any_dtype(series):
            if pd.api.types.is_datetime64_any_dtype(series):
                dt_series = non_null
            else:
                try:
                    dt_series = pd.to_datetime(non_null)
                except (ValueError, TypeError):
                    dt_series = None

            if dt_series is not None and len(dt_series) > 0:
                profile.min_date = str(dt_series.min())
                profile.max_date = str(dt_series.max())
                if len(dt_series) > 2:
                    profile.frequency_detected = self._detect_frequency(dt_series)

        return profile

    def _detect_frequency(self, dt_series: pd.Series) -> Optional[str]:
        """Detect the frequency of a datetime series."""
        try:
            sorted_dt = dt_series.sort_values()
            diffs = sorted_dt.diff().dropna()
            if len(diffs) == 0:
                return None

            median_diff = diffs.median()
            days = median_diff.days

            if days == 0:
                seconds = median_diff.total_seconds()
                if seconds <= 60:
                    return "secondly"
                elif seconds <= 3600:
                    return "minutely"
                else:
                    return "hourly"
            elif days == 1:
                return "daily"
            elif 5 <= days <= 9:
                return "weekly"
            elif 25 <= days <= 35:
                return "monthly"
            elif 85 <= days <= 95:
                return "quarterly"
            elif 350 <= days <= 380:
                return "yearly"
            else:
                return f"{days}_days"
        except Exception:
            return None

    def _compute_correlations(self):
        """Compute Pearson correlations for numeric columns."""
        numeric_cols = [
            col
            for col, p in self._columns.items()
            if p.inferred_type == "numeric" and p.missing_count < p.count
        ]
        if len(numeric_cols) >= 2:
            self._correlations = self._data[numeric_cols].corr(method="pearson")

    def _generate_warnings(self):
        """Generate profiling warnings."""
        for col, p in self._columns.items():
            # High missing percentage
            if p.missing_pct > 50:
                self._warnings.append(
                    ProfileWarning(
                        column=col,
                        category="missing",
                        message=f"High missing rate: {p.missing_pct:.1f}%",
                    )
                )
            elif p.missing_pct > 20:
                self._warnings.append(
                    ProfileWarning(
                        column=col,
                        category="missing",
                        message=f"Notable missing rate: {p.missing_pct:.1f}%",
                    )
                )

            # Constant column
            if p.unique_count <= 1 and p.count > 0:
                self._warnings.append(
                    ProfileWarning(
                        column=col,
                        category="constant",
                        message="Column has zero variance (constant or all missing)",
                    )
                )

            # High cardinality categorical
            if p.inferred_type == "categorical" and p.cardinality is not None:
                if p.cardinality > 100:
                    self._warnings.append(
                        ProfileWarning(
                            column=col,
                            category="cardinality",
                            message=f"High cardinality categorical: {p.cardinality} unique values",
                        )
                    )

            # Potential ID column
            if p.inferred_type == "id":
                self._warnings.append(
                    ProfileWarning(
                        column=col,
                        category="id",
                        message="Potential ID/key column (all unique values)",
                    )
                )

            # High skewness
            if p.skewness is not None and abs(p.skewness) > 2:
                self._warnings.append(
                    ProfileWarning(
                        column=col,
                        category="distribution",
                        message=f"Highly skewed distribution: skewness={p.skewness:.2f}",
                    )
                )

    def summary(self) -> pd.DataFrame:
        """Return a summary DataFrame with one row per column.

        Returns
        -------
        pd.DataFrame
            Summary table with column statistics.
        """
        rows = []
        for col, p in self._columns.items():
            row = {
                "column": p.name,
                "dtype": p.dtype,
                "inferred_type": p.inferred_type,
                "count": p.count,
                "missing_count": p.missing_count,
                "missing_pct": p.missing_pct,
                "unique_count": p.unique_count,
                "unique_pct": p.unique_pct,
                "mean": p.mean,
                "std": p.std,
                "min": p.min,
                "max": p.max,
                "median": p.median,
                "q25": p.q25,
                "q75": p.q75,
                "skewness": p.skewness,
                "kurtosis": p.kurtosis,
            }
            rows.append(row)
        return pd.DataFrame(rows)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the profile to a dictionary.

        Returns
        -------
        dict
            JSON-serializable dictionary.
        """
        result = {
            "n_rows": self._n_rows,
            "n_cols": self._n_cols,
            "columns": {},
            "warnings": [
                {"column": w.column, "category": w.category, "message": w.message}
                for w in self._warnings
            ],
        }

        for col, p in self._columns.items():
            col_dict = {
                "name": p.name,
                "dtype": p.dtype,
                "inferred_type": p.inferred_type,
                "count": p.count,
                "missing_count": p.missing_count,
                "missing_pct": p.missing_pct,
                "unique_count": p.unique_count,
                "unique_pct": p.unique_pct,
            }
            if p.mean is not None:
                col_dict.update(
                    {
                        "mean": p.mean,
                        "std": p.std,
                        "min": p.min,
                        "max": p.max,
                        "median": p.median,
                        "q25": p.q25,
                        "q75": p.q75,
                        "skewness": p.skewness,
                        "kurtosis": p.kurtosis,
                    }
                )
            if p.top_values is not None:
                col_dict["top_values"] = p.top_values
                col_dict["cardinality"] = p.cardinality
            if p.min_date is not None:
                col_dict["min_date"] = p.min_date
                col_dict["max_date"] = p.max_date
                col_dict["frequency_detected"] = p.frequency_detected

            result["columns"][col] = col_dict

        if self._correlations is not None:
            result["correlations"] = self._correlations.to_dict()

        return result

    def to_html(self) -> str:
        """Render the profile as an HTML report.

        Returns
        -------
        str
            HTML string.
        """
        html_parts = [
            "<html><head><style>",
            "body { font-family: sans-serif; margin: 20px; }",
            "table { border-collapse: collapse; width: 100%; margin-bottom: 20px; }",
            "th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }",
            "th { background-color: #4CAF50; color: white; }",
            "tr:nth-child(even) { background-color: #f2f2f2; }",
            ".warning { color: #d32f2f; }",
            ".section { margin-top: 20px; }",
            "</style></head><body>",
            f"<h1>Data Profile</h1>",
            f"<p>Rows: {self._n_rows} | Columns: {self._n_cols}</p>",
        ]

        # Summary table
        summary_df = self.summary()
        html_parts.append("<div class='section'><h2>Column Summary</h2>")
        html_parts.append(summary_df.to_html(index=False, na_rep="-"))
        html_parts.append("</div>")

        # Warnings
        if self._warnings:
            html_parts.append("<div class='section'><h2>Warnings</h2><ul>")
            for w in self._warnings:
                html_parts.append(
                    f"<li class='warning'><b>{w.column}</b> [{w.category}]: {w.message}</li>"
                )
            html_parts.append("</ul></div>")

        # Correlations
        if self._correlations is not None:
            html_parts.append("<div class='section'><h2>Correlations</h2>")
            html_parts.append(self._correlations.round(3).to_html())
            html_parts.append("</div>")

        html_parts.append("</body></html>")
        return "\n".join(html_parts)
