"""
Feature selection preprocessing steps

Provides correlation-based selection, PCA, and other dimensionality reduction methods.
"""

from dataclasses import dataclass
from typing import List, Optional, Any, Union, Callable
import pandas as pd
import numpy as np
from py_recipes.selectors import resolve_selector


@dataclass
class StepPCA:
    """
    Principal Component Analysis (PCA) transformation.

    Reduces dimensionality by projecting data onto principal components.

    Attributes:
        columns: Columns to apply PCA to (supports selectors; None = all numeric)
        num_comp: Number of components to keep
        threshold: Variance threshold (alternative to num_comp)
    """

    columns: Union[List[str], Callable, str, None] = None
    num_comp: Optional[int] = None
    threshold: Optional[float] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepPCA":
        """
        Fit PCA to training data.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepPCA with fitted PCA model
        """
        from sklearn.decomposition import PCA

        # Determine columns - resolve selectors
        # When columns=None, select all numeric columns except the outcome
        # to avoid dropping the target variable during PCA transformation
        if self.columns is None:
            cols = data.select_dtypes(include=[np.number]).columns.tolist()
            outcome = getattr(data, "_recipe_outcome", None)
            if outcome and outcome in cols:
                cols.remove(outcome)
        else:
            cols = resolve_selector(self.columns, data)

        if len(cols) == 0:
            return PreparedStepPCA(columns=[], pca=None, num_comp=0)

        # Determine number of components. A tuned grid can hand over 1.0.
        if self.num_comp is not None:
            n_components = self.num_comp
            if isinstance(n_components, (float, np.floating)) and float(n_components).is_integer():
                n_components = int(n_components)
            n_components = min(n_components, len(cols))
        elif self.threshold is not None:
            n_components = self.threshold  # Will be interpreted as variance threshold
        else:
            n_components = len(cols)  # Keep all components

        # Fit PCA
        pca = PCA(n_components=n_components)
        pca.fit(data[cols])

        return PreparedStepPCA(columns=cols, pca=pca, num_comp=pca.n_components_)


@dataclass
class PreparedStepPCA:
    """
    Fitted PCA step.

    Attributes:
        columns: Original columns
        pca: Fitted PCA model
        num_comp: Number of components
    """

    columns: List[str]
    pca: Optional[Any]
    num_comp: int

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply PCA transformation.

        Args:
            data: Data to transform

        Returns:
            DataFrame with PCA components
        """
        result = data.copy()

        if self.pca is None or len(self.columns) == 0:
            return result

        # Check which columns exist
        existing_cols = [col for col in self.columns if col in result.columns]

        if len(existing_cols) > 0:
            # Transform data
            pca_values = self.pca.transform(result[existing_cols])

            # Remove original columns
            result = result.drop(columns=existing_cols)

            # Add PCA components
            for i in range(self.num_comp):
                result[f"PC{i+1}"] = pca_values[:, i]

        return result


@dataclass
class StepSelectCorr:
    """
    Select features based on correlation with an outcome.

    Requires ``outcome``. This is the supervised filter. The unsupervised
    recipes filter is ``StepCorr`` / ``Recipe.step_corr``, which does not
    take an outcome and, when two predictors are equally redundant, removes
    the earlier column. ``drop_policy="lower_corr"`` here removes the
    predictor with the weaker absolute correlation to the outcome, and on a
    tie removes the later column.

    Attributes:
        outcome: Outcome column name
        threshold: Correlation threshold (default 0.9 for multicollinearity)
        method: 'multicollinearity' or 'outcome'
        corr_method: Correlation coefficient method.
            - ``'pearson'`` (default): Pearson product-moment correlation.
            - ``'spearman'``: Spearman rank correlation.
            - ``'kendall'``: Kendall tau rank correlation.
            - ``'spearman_ts'``: Spearman rank correlation on first-differenced
              series.  Each column (and the outcome) is differenced with
              ``.diff().dropna()`` before computing Spearman correlation,
              removing shared trends and making the measure suitable for
              autocorrelated time-series data.
        drop_policy: Which column to drop when a correlated pair exceeds the
            threshold (applies to ``method='multicollinearity'``).
            - ``'lower_corr'`` (default): drop the feature with lower absolute
              correlation to the outcome ``y``.  Falls back to dropping the
              higher-index column when the outcome is absent.
            - ``'higher_index'``: always drop the feature with the higher column
              index — deterministic and order-stable regardless of outcome.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    threshold: float = 0.9
    method: str = "multicollinearity"
    corr_method: str = "pearson"
    drop_policy: str = "lower_corr"

    def needs_outcome_for_prep(self) -> bool:
        """Multicollinearity mode with ``drop_policy='higher_index'`` never reads ``y``.

        With ``drop_policy='lower_corr'`` it uses the outcome when present and
        falls back to the higher-index rule when it is absent, so only the
        outcome-correlation method strictly needs it.
        """
        return self.method != "multicollinearity"

    def _compute_corr_matrix(self, df: pd.DataFrame, cols: list) -> pd.DataFrame:
        """Return absolute pairwise correlation matrix for *cols* using the
        chosen ``corr_method``.  For ``'spearman_ts'`` the series are
        first-differenced before correlation is computed."""
        if self.corr_method == "spearman_ts":
            # First-difference each column to remove common trends
            diff_df = df[cols].diff().dropna()
            if diff_df.shape[0] < 2:
                # Not enough rows after differencing — fall back to Spearman on raw
                return df[cols].corr(method="spearman").abs()
            return diff_df.corr(method="spearman").abs()
        elif self.corr_method in ("pearson", "spearman", "kendall"):
            return df[cols].corr(method=self.corr_method).abs()
        else:
            raise ValueError(
                f"corr_method must be 'pearson', 'spearman', 'kendall', or 'spearman_ts', "
                f"got '{self.corr_method}'"
            )

    def _outcome_corr(self, df: pd.DataFrame, cols: list) -> pd.Series:
        """Return absolute correlation of *cols* with the outcome."""
        if self.corr_method == "spearman_ts":
            diff_df = df[cols + [self.outcome]].diff().dropna()
            if diff_df.shape[0] < 2:
                return df[cols + [self.outcome]].corr(method="spearman")[self.outcome].abs()
            return diff_df.corr(method="spearman")[self.outcome].abs()
        elif self.corr_method in ("pearson", "spearman", "kendall"):
            return df[cols + [self.outcome]].corr(method=self.corr_method)[self.outcome].abs()
        else:
            raise ValueError(
                f"corr_method must be 'pearson', 'spearman', 'kendall', or 'spearman_ts', "
                f"got '{self.corr_method}'"
            )

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepSelectCorr":
        """
        Determine which features to keep based on correlation.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepSelectCorr with selected features
        """
        if self.drop_policy not in ("lower_corr", "higher_index"):
            raise ValueError(
                f"drop_policy must be 'lower_corr' or 'higher_index', " f"got '{self.drop_policy}'"
            )

        # Get numeric columns (excluding outcome)
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        predictor_cols = [col for col in numeric_cols if col != self.outcome]

        if len(predictor_cols) == 0:
            return PreparedStepSelectCorr(columns_to_keep=predictor_cols, outcome=self.outcome)

        if self.method == "multicollinearity":
            # Remove highly correlated predictors
            corr_matrix = self._compute_corr_matrix(data, predictor_cols)

            # Pre-compute outcome correlations once for 'lower_corr' policy
            if self.drop_policy == "lower_corr" and self.outcome in data.columns:
                outcome_corrs = self._outcome_corr(data, predictor_cols)
            else:
                outcome_corrs = None

            # Find pairs of highly correlated features and decide which to drop
            columns_to_drop = set()
            for i in range(len(corr_matrix.columns)):
                for j in range(i):
                    col_i = corr_matrix.columns[i]
                    col_j = corr_matrix.columns[j]
                    if corr_matrix.iloc[i, j] > self.threshold:
                        if self.drop_policy == "higher_index":
                            # Drop higher-index column (col_i, since i > j)
                            columns_to_drop.add(col_i)
                        else:  # 'lower_corr'
                            if outcome_corrs is not None:
                                corr_i = outcome_corrs.get(col_i, 0.0)
                                corr_j = outcome_corrs.get(col_j, 0.0)
                                # Drop the one with lower absolute correlation to outcome
                                columns_to_drop.add(col_i if corr_i <= corr_j else col_j)
                            else:
                                # No outcome available — fall back to higher-index
                                columns_to_drop.add(col_i)

            columns_to_keep = [col for col in predictor_cols if col not in columns_to_drop]

        elif self.method == "outcome":
            # Keep only features with sufficient correlation to outcome
            if self.outcome not in data.columns:
                raise ValueError(f"Outcome column '{self.outcome}' not found")

            correlations = self._outcome_corr(data, predictor_cols)
            columns_to_keep = correlations[correlations > self.threshold].index.tolist()
            columns_to_keep = [col for col in columns_to_keep if col != self.outcome]

        else:
            raise ValueError(f"Unknown method: {self.method}")

        return PreparedStepSelectCorr(columns_to_keep=columns_to_keep, outcome=self.outcome)


@dataclass
class PreparedStepSelectCorr:
    """
    Fitted correlation-based selection step.

    Attributes:
        columns_to_keep: Features to retain
        outcome: Outcome column name
    """

    columns_to_keep: List[str]
    outcome: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply feature selection.

        Args:
            data: Data to transform

        Returns:
            DataFrame with selected features
        """
        result = data.copy()

        # Keep only selected columns plus outcome and any non-numeric columns
        numeric_cols = result.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = result.select_dtypes(exclude=[np.number]).columns.tolist()

        # Columns to drop: numeric columns not in keep list and not the outcome
        columns_to_drop = [
            col for col in numeric_cols if col not in self.columns_to_keep and col != self.outcome
        ]

        result = result.drop(columns=columns_to_drop)

        return result
