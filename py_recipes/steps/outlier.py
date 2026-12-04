"""
Unified step for outlier detection and treatment.

Provides 5 detection methods (IQR, z-score, Isolation Forest, LOF, DBSCAN)
and 4 treatment strategies (flag, remove, cap, impute).
"""

from dataclasses import dataclass, field
from typing import List, Union, Optional, Any, Callable, Dict
import pandas as pd
import numpy as np

from py_recipes.selectors import resolve_selector, resolve_step_columns, all_numeric_predictors

VALID_METHODS = ("iqr", "zscore", "isolation_forest", "lof", "dbscan")
VALID_STRATEGIES = ("flag", "remove", "cap", "impute")


@dataclass
class StepOutlier:
    """
    Detect and treat outliers in numeric columns.

    Combines 5 detection methods with 4 treatment strategies into a single
    flexible step that learns boundaries from training data and applies
    them consistently to new data.

    Attributes:
        columns: Columns to check for outliers. Can be:
            - None: defaults to all_numeric_predictors() selector
            - str: single column name
            - List[str]: list of column names
            - Callable: selector function
        method: Detection method - one of "iqr", "zscore",
            "isolation_forest", "lof", "dbscan"
        strategy: Treatment strategy - one of "flag", "remove", "cap", "impute"
        factor: IQR multiplier for IQR method (default 1.5)
        threshold: Z-score threshold for zscore method (default 3.0)
        contamination: Expected proportion of outliers for isolation_forest
            (default 0.05)
        n_neighbors: Number of neighbors for LOF method (default 20)
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    method: str = "iqr"
    strategy: str = "flag"
    factor: float = 1.5
    threshold: float = 3.0
    contamination: float = 0.05
    n_neighbors: int = 20

    def __post_init__(self):
        if self.method not in VALID_METHODS:
            raise ValueError(f"Unknown method '{self.method}'. Must be one of {VALID_METHODS}")
        if self.strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{self.strategy}'. Must be one of {VALID_STRATEGIES}"
            )

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepOutlier":
        """
        Learn outlier boundaries/models from training data.

        For IQR: stores Q1, Q3, IQR per column.
        For zscore: stores mean, std per column.
        For isolation_forest/lof/dbscan: fits sklearn models.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepOutlier with fitted detection parameters
        """
        cols = resolve_step_columns(self.columns, data)

        # Exclude datetime columns
        datetime_cols = [c for c in data.columns if pd.api.types.is_datetime64_any_dtype(data[c])]
        cols = [c for c in cols if c not in datetime_cols]

        params: Dict[str, Any] = {}

        if self.method == "iqr":
            for col in cols:
                if col not in data.columns:
                    continue
                series = data[col].dropna()
                if len(series) == 0:
                    continue
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - self.factor * iqr
                upper = q3 + self.factor * iqr
                params[col] = {"lower": lower, "upper": upper}

        elif self.method == "zscore":
            for col in cols:
                if col not in data.columns:
                    continue
                series = data[col].dropna()
                if len(series) == 0:
                    continue
                mean = series.mean()
                std = series.std()
                if std == 0:
                    # No variation, no outliers possible
                    params[col] = {"mean": mean, "std": std, "lower": mean, "upper": mean}
                else:
                    lower = mean - self.threshold * std
                    upper = mean + self.threshold * std
                    params[col] = {"mean": mean, "std": std, "lower": lower, "upper": upper}

        elif self.method == "isolation_forest":
            from sklearn.ensemble import IsolationForest

            # Fit one model per column
            for col in cols:
                if col not in data.columns:
                    continue
                series = data[col].dropna()
                if len(series) < 2:
                    continue
                model = IsolationForest(
                    contamination=self.contamination,
                    random_state=42,
                    n_jobs=-1,
                )
                model.fit(series.values.reshape(-1, 1))
                params[col] = {"model": model}

        elif self.method == "lof":
            from sklearn.neighbors import LocalOutlierFactor

            # LOF novelty=True allows predict on new data
            for col in cols:
                if col not in data.columns:
                    continue
                series = data[col].dropna()
                if len(series) < 2:
                    continue
                model = LocalOutlierFactor(
                    n_neighbors=min(self.n_neighbors, len(series)),
                    contamination=self.contamination,
                    novelty=True,
                )
                model.fit(series.values.reshape(-1, 1))
                params[col] = {"model": model}

        elif self.method == "dbscan":
            from sklearn.cluster import DBSCAN

            # Learn eps from training data, store model info
            for col in cols:
                if col not in data.columns:
                    continue
                series = data[col].dropna()
                if len(series) < 2:
                    continue
                # Use IQR-based eps estimation for DBSCAN
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                eps = max(iqr * 0.5, 1e-8)  # fallback for zero-IQR
                model = DBSCAN(eps=eps, min_samples=max(2, int(len(series) * 0.02)))
                labels = model.fit_predict(series.values.reshape(-1, 1))
                # Determine the boundary of the largest cluster
                valid_labels = labels[labels >= 0]
                if len(valid_labels) > 0:
                    cluster_vals = series.values[labels >= 0]
                    lower = float(cluster_vals.min())
                    upper = float(cluster_vals.max())
                else:
                    lower = float(series.min())
                    upper = float(series.max())
                params[col] = {"eps": eps, "lower": lower, "upper": upper}

        # For impute strategy, also compute medians
        medians = {}
        if self.strategy == "impute":
            for col in cols:
                if col in data.columns:
                    medians[col] = data[col].median()

        return PreparedStepOutlier(
            columns=cols,
            method=self.method,
            strategy=self.strategy,
            params=params,
            medians=medians,
        )


@dataclass
class PreparedStepOutlier:
    """
    Fitted outlier detection and treatment step.

    Attributes:
        columns: Columns to process
        method: Detection method used
        strategy: Treatment strategy to apply
        params: Per-column detection parameters (boundaries or fitted models)
        medians: Per-column medians (used when strategy="impute")
    """

    columns: List[str]
    method: str
    strategy: str
    params: Dict[str, Any]
    medians: Dict[str, float] = field(default_factory=dict)

    def _detect_outliers(self, data: pd.DataFrame) -> Dict[str, pd.Series]:
        """
        Detect outliers in each column using the learned parameters.

        Returns a dict mapping column name to a boolean Series (True = outlier).
        """
        outlier_masks = {}

        for col in self.columns:
            if col not in data.columns or col not in self.params:
                continue

            col_params = self.params[col]
            series = data[col]

            if self.method in ("iqr", "zscore", "dbscan"):
                lower = col_params["lower"]
                upper = col_params["upper"]
                mask = (series < lower) | (series > upper)
                # NaN values are not outliers
                mask = mask & series.notna()
                outlier_masks[col] = mask

            elif self.method == "isolation_forest":
                model = col_params["model"]
                mask = pd.Series(False, index=data.index)
                non_null = series.notna()
                if non_null.any():
                    preds = model.predict(series[non_null].values.reshape(-1, 1))
                    # IsolationForest: -1 = outlier, 1 = inlier
                    mask.loc[non_null] = preds == -1
                outlier_masks[col] = mask

            elif self.method == "lof":
                model = col_params["model"]
                mask = pd.Series(False, index=data.index)
                non_null = series.notna()
                if non_null.any():
                    preds = model.predict(series[non_null].values.reshape(-1, 1))
                    # LOF: -1 = outlier, 1 = inlier
                    mask.loc[non_null] = preds == -1
                outlier_masks[col] = mask

        return outlier_masks

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply outlier detection and treatment to data.

        Uses boundaries/models learned during prep() to detect outliers,
        then applies the configured treatment strategy.

        Args:
            data: Data to transform

        Returns:
            DataFrame with outliers treated according to strategy
        """
        if len(self.columns) == 0 or len(self.params) == 0:
            return data.copy()

        result = data.copy()
        outlier_masks = self._detect_outliers(result)

        if self.strategy == "flag":
            for col, mask in outlier_masks.items():
                result[f"{col}_outlier"] = mask

        elif self.strategy == "remove":
            # Remove any row that has an outlier in any monitored column.
            # Preserve the original index labels so that downstream CV
            # truth/prediction alignment (align_truth_to_baked) can slice
            # the correct truth rows by index rather than by tail position.
            # Do NOT call reset_index() here — the caller is responsible for
            # resetting if a 0-based index is needed (e.g. for final output).
            combined_mask = pd.Series(False, index=result.index)
            for mask in outlier_masks.values():
                combined_mask = combined_mask | mask
            result = result.loc[~combined_mask]

        elif self.strategy == "cap":
            for col, mask in outlier_masks.items():
                if col not in self.params:
                    continue
                col_params = self.params[col]
                if "lower" in col_params and "upper" in col_params:
                    lower = col_params["lower"]
                    upper = col_params["upper"]
                    result.loc[mask & (result[col] < lower), col] = lower
                    result.loc[mask & (result[col] > upper), col] = upper
                elif self.method in ("isolation_forest", "lof"):
                    # For model-based methods without explicit bounds,
                    # cap at training data range via winsorization at detected points
                    series = result[col]
                    non_outlier = series[~mask & series.notna()]
                    if len(non_outlier) > 0:
                        lower = non_outlier.min()
                        upper = non_outlier.max()
                        result.loc[mask & (result[col] < lower), col] = lower
                        result.loc[mask & (result[col] > upper), col] = upper

        elif self.strategy == "impute":
            for col, mask in outlier_masks.items():
                median_val = self.medians.get(col)
                if median_val is not None and mask.any():
                    result.loc[mask, col] = median_val

        return result
