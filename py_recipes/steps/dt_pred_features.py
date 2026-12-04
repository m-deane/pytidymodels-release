"""
Supervised feature generation using decision tree predictions on feature combinations.

Fits shallow decision trees on groups of input variables against the outcome, then
uses the tree's predictions as new features.  Captures nonlinear interactions
without explicit specification.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Any, Dict, Literal
import itertools
import pandas as pd
import numpy as np
from ..selectors import resolve_selector


@dataclass
class StepDtPredFeatures:
    """Generate new features from decision tree predictions.

    Fits a shallow decision tree on each specified group of input variables
    against the outcome, then uses the tree's predictions as a new feature.
    Captures nonlinear interactions without explicit specification.

    Parameters
    ----------
    outcome : str
        Name of the outcome variable (required -- supervised step)
    columns : list of str or selector, optional
        Columns to use as inputs. Default: all numeric predictors.
    variables_per_tree : int or 'all', default='all'
        Number of variables per tree. 'all' uses all columns in one tree.
        If int, creates one tree per sliding window of that size.
    max_depth : int, default=3
        Maximum depth of the decision trees
    min_samples_leaf : int, default=20
        Minimum samples in each leaf
    task : str, default='regression'
        'regression' uses DecisionTreeRegressor,
        'classification' uses DecisionTreeClassifier
    n_trees : int, default=1
        Number of trees. If >1, each tree uses a different random subset
        of features (of size ``variables_per_tree``).
    random_state : int, optional
        Random state for reproducibility
    drop_original : bool, default=False
        Whether to drop original columns
    skip : bool, default=False
        Skip this step during prep/bake
    id : str, optional
        Unique identifier for this step
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    columns: Union[None, str, List[str], Callable] = None
    variables_per_tree: Union[int, Literal["all"]] = "all"
    max_depth: int = 3
    min_samples_leaf: int = 20
    task: str = "regression"
    n_trees: int = 1
    random_state: Optional[int] = None
    drop_original: bool = False
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _resolved_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _trees: List[Any] = field(default_factory=list, init=False, repr=False)
    _tree_col_groups: List[List[str]] = field(default_factory=list, init=False, repr=False)
    _feature_names: List[str] = field(default_factory=list, init=False, repr=False)
    _col_means: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        """Validate parameters."""
        if self.task not in ("regression", "classification"):
            raise ValueError(f"task must be 'regression' or 'classification', got '{self.task}'")
        if isinstance(self.variables_per_tree, int) and self.variables_per_tree < 1:
            raise ValueError(
                f"variables_per_tree must be >= 1 or 'all', got {self.variables_per_tree}"
            )
        if self.max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {self.max_depth}")
        if self.min_samples_leaf < 1:
            raise ValueError(f"min_samples_leaf must be >= 1, got {self.min_samples_leaf}")
        if self.n_trees < 1:
            raise ValueError(f"n_trees must be >= 1, got {self.n_trees}")

    def _make_tree(self):
        """Instantiate an unfitted decision tree."""
        if self.task == "regression":
            from sklearn.tree import DecisionTreeRegressor

            return DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state,
            )
        else:
            from sklearn.tree import DecisionTreeClassifier

            return DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state,
            )

    def _build_col_groups(self, cols: List[str]) -> List[List[str]]:
        """Determine which column groups to create trees for."""
        if self.variables_per_tree == "all":
            # One tree using all columns
            if self.n_trees == 1:
                return [cols]
            else:
                # Multiple trees each using random subsets of all columns
                rng = np.random.default_rng(self.random_state)
                groups = []
                for _ in range(self.n_trees):
                    subset = list(rng.choice(cols, size=len(cols), replace=False))
                    groups.append(subset)
                return groups
        else:
            vpt = self.variables_per_tree
            if self.n_trees == 1:
                # Sliding window of size vpt over columns
                groups = []
                if vpt >= len(cols):
                    groups.append(cols)
                else:
                    for start in range(len(cols) - vpt + 1):
                        groups.append(cols[start : start + vpt])
                return groups
            else:
                # Random subsets of size vpt
                rng = np.random.default_rng(self.random_state)
                groups = []
                subset_size = min(vpt, len(cols))
                for _ in range(self.n_trees):
                    idx = rng.choice(len(cols), size=subset_size, replace=False)
                    groups.append([cols[i] for i in sorted(idx)])
                return groups

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Fit decision trees on (columns, outcome) groups.

        Parameters
        ----------
        data : DataFrame
            Training data
        training : bool
            Whether this is training data

        Returns
        -------
        self
            Prepared step with fitted trees
        """
        if self.skip or not training:
            return self

        # Validate outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome].values

        # Resolve columns
        if self.columns is None:
            resolved = [
                c
                for c in data.columns
                if c != self.outcome and pd.api.types.is_numeric_dtype(data[c])
            ]
        elif isinstance(self.columns, str):
            resolved = [self.columns]
        elif callable(self.columns):
            resolved = resolve_selector(self.columns, data)
        else:
            resolved = list(self.columns)

        # Exclude outcome
        resolved = [c for c in resolved if c != self.outcome]

        # Validate numeric
        non_numeric = [c for c in resolved if not pd.api.types.is_numeric_dtype(data[c])]
        if non_numeric:
            raise ValueError(f"Non-numeric columns: {non_numeric}")

        if len(resolved) == 0:
            raise ValueError("No numeric predictor columns found for decision tree features")

        # Build column groups
        col_groups = self._build_col_groups(resolved)

        # Fit trees
        trees = []
        feature_names = []
        for idx, group in enumerate(col_groups):
            X = data[group].values.astype(float)
            # Drop rows with NaN in X or y
            mask = ~np.any(np.isnan(X), axis=1) & ~np.isnan(y)
            if mask.sum() < self.min_samples_leaf:
                continue  # Skip if not enough data
            tree = self._make_tree()
            tree.fit(X[mask], y[mask])
            trees.append(tree)
            # Name: dt_pred_1, dt_pred_2, ... or dt_pred_{col1}_{col2}
            if len(col_groups) == 1 and self.n_trees == 1:
                name = "dt_pred_1"
            else:
                name = f"dt_pred_{idx + 1}"
            feature_names.append(name)

        # H-R4: store per-column training means for NaN fallback at bake-time.
        # Using 0.0 (as before) systematically biased tree predictions on
        # arbitrary features (month=0 is out-of-range, price=0 is sentinel).
        col_means: Dict[str, float] = {}
        for col in resolved:
            vals = data[col].values.astype(float)
            if np.all(np.isnan(vals)):
                col_means[col] = 0.0
            else:
                col_means[col] = float(np.nanmean(vals))

        prepared = replace(self)
        prepared._resolved_columns = resolved
        prepared._trees = trees
        prepared._tree_col_groups = col_groups[: len(trees)]  # Match fitted trees
        prepared._feature_names = feature_names
        prepared._col_means = col_means
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate predictions from fitted trees.

        Parameters
        ----------
        data : DataFrame
            Data to transform

        Returns
        -------
        DataFrame
            Data with new decision-tree prediction columns
        """
        if self.skip or not self._is_prepared:
            return data.copy()

        result = data.copy()

        for tree, group, name in zip(self._trees, self._tree_col_groups, self._feature_names):
            # Ensure all group columns exist
            missing_cols = [c for c in group if c not in result.columns]
            if missing_cols:
                continue

            X = result[group].values.astype(float)
            # H-R4: fill NaN with per-column training means instead of 0.0.
            # Zero was rarely the correct imputation for arbitrary features;
            # column means keep tree predictions consistent with training.
            nan_mask = np.isnan(X)
            if np.any(nan_mask):
                X = X.copy()
                col_means = getattr(self, "_col_means", {}) or {}
                for j, col in enumerate(group):
                    col_nan = nan_mask[:, j]
                    if np.any(col_nan):
                        X[col_nan, j] = col_means.get(col, 0.0)

            preds = tree.predict(X)
            result[name] = preds

        # Drop originals if requested
        if self.drop_original:
            cols_to_drop = [c for c in self._resolved_columns if c in result.columns]
            result = result.drop(columns=cols_to_drop)

        return result
