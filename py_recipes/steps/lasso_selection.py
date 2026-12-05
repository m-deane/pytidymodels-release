"""
Lasso-based feature selection step.

Uses LassoCV (automatic alpha selection via cross-validation) or fixed-alpha
Lasso to select features with non-zero coefficients.
"""

from dataclasses import dataclass, field, replace
import inspect
from typing import Optional, Union, List, Callable
import pandas as pd
import numpy as np
import warnings


def _lasso_cv_count_kwargs(lasso_cv_cls, n_alphas: int) -> dict:
    """Pass a path length to the parameter this sklearn release accepts.

    1.7+ takes an int count as ``alphas`` and dropped ``n_alphas``.
    1.6, the newest release that installs on Python 3.9, still takes the
    count as ``n_alphas`` and rejects an int ``alphas``.
    """
    params = inspect.signature(lasso_cv_cls).parameters
    if "n_alphas" in params:
        return {"n_alphas": n_alphas}
    return {"alphas": n_alphas}


@dataclass
class StepSelectLasso:
    """
    Select features using Lasso (L1 regularization) with optional CV-tuned alpha.

    Fits LassoCV (or Lasso with a fixed alpha) and keeps features whose
    coefficients survive regularization.  Supports threshold-based filtering
    via ``SelectFromModel`` with "mean", "median", or a numeric cutoff.

    Parameters
    ----------
    outcome : str
        Name of the outcome variable (supervised step).
    columns : list of str, str, callable, or None
        Candidate columns to consider.  Defaults to all numeric predictors.
    alpha : float or None
        Regularization strength.  When ``None`` (default), LassoCV is used to
        select the best alpha automatically via cross-validation.  When a float
        is provided, ``Lasso(alpha=alpha)`` is used directly.
    n_alphas : int
        Number of alphas along the regularisation path for LassoCV
        (default 100).  Ignored when ``alpha`` is not None.
    cv : int
        Number of cross-validation folds for LassoCV (default 5).
        Ignored when ``alpha`` is not None.
    cv_type : {"timeseries", "kfold"}
        Cross-validation strategy for LassoCV alpha selection.

        - ``"timeseries"`` (default): use ``TimeSeriesSplit(n_splits=cv)`` —
          forward-chaining, no shuffling. Required for time series data to
          prevent future observations leaking into alpha selection.
        - ``"kfold"``: use sklearn's default KFold. Only safe for i.i.d. data.

        Ignored when ``alpha`` is not None.
    max_iter : int
        Maximum number of iterations for the Lasso solver (default 10000).
    threshold : float, "mean", or "median"
        Feature-importance threshold passed to
        ``sklearn.feature_selection.SelectFromModel``.  Features whose
        absolute coefficient is below this value are dropped.

        - ``"mean"``   – keep features above the mean absolute coefficient (default)
        - ``"median"`` – keep features above the median absolute coefficient
        - float        – keep features with ``|coef| >= threshold``

        Note: when ``top_n`` is also provided ``top_n`` takes precedence.
    top_n : int or None
        Keep the top N features by absolute coefficient (default None).
        When provided overrides the ``threshold`` parameter.

        When the fit shrinks every coefficient to zero no column ranks above
        another, so neither ``threshold`` nor ``top_n`` is applied: the step
        warns and keeps every candidate.
    role : str
        Column role label (default ``"predictor"``).
    skip : bool
        When True the step is a no-op during bake (default False).
    id : str or None
        Optional unique identifier for this step.

    Attributes
    ----------
    selected_features_ : list of str
        Column names kept after fitting.  Available after ``prep()``.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> rec = recipe().step_select_lasso(outcome='target')
    >>> rec = recipe().step_select_lasso(outcome='target', alpha=0.1)
    >>> rec = recipe().step_select_lasso(outcome='target', threshold='median')
    >>> rec = recipe().step_select_lasso(outcome='target', alpha=0.1, top_n=5)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    columns: Union[None, str, List[str], Callable] = None
    alpha: Optional[float] = None
    n_alphas: int = 100
    cv: int = 5
    cv_type: str = "timeseries"
    # Time-series CV windowing (time_series_cv-style); see StepSelectShap.
    cv_initial: Optional[int] = None
    cv_assess: Optional[int] = None
    cv_skip: int = 0
    cv_slice_limit: Optional[int] = None
    cv_window: str = "expanding"
    max_iter: int = 10000
    threshold: Union[float, str] = "mean"
    top_n: Optional[int] = None
    role: str = "predictor"
    skip: bool = False
    id: Optional[str] = None

    # -----------------------------------------------------------------
    # Prepared state (not user-supplied)
    # -----------------------------------------------------------------
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _fitted_model: object = field(default=None, init=False, repr=False)
    _candidate_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _non_candidate_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    # ------------------------------------------------------------------
    # Public property exposed as selected_features_
    # ------------------------------------------------------------------
    @property
    def selected_features_(self) -> List[str]:
        """List of selected feature column names (available after prep)."""
        if not self._is_prepared:
            raise ValueError("Step has not been prepared yet.  Call prep() first.")
        return list(self._selected_features)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def __post_init__(self):
        if self.alpha is not None and self.alpha <= 0:
            raise ValueError(f"alpha must be > 0 when specified, got {self.alpha}")
        if not isinstance(self.n_alphas, int) or self.n_alphas < 1:
            raise ValueError(f"n_alphas must be a positive integer, got {self.n_alphas}")
        if not isinstance(self.cv, int) or self.cv < 2:
            raise ValueError(f"cv must be an integer >= 2, got {self.cv}")
        if self.cv_type not in ("timeseries", "kfold"):
            raise ValueError(f"cv_type must be 'timeseries' or 'kfold', got '{self.cv_type}'")
        if not isinstance(self.max_iter, int) or self.max_iter < 1:
            raise ValueError(f"max_iter must be a positive integer, got {self.max_iter}")
        if isinstance(self.threshold, str) and self.threshold not in ("mean", "median"):
            raise ValueError(
                f"threshold must be 'mean', 'median', or a float, " f"got '{self.threshold}'"
            )
        if isinstance(self.threshold, (int, float)) and float(self.threshold) < 0:
            raise ValueError(f"threshold float must be >= 0, got {self.threshold}")
        if self.top_n is not None and (not isinstance(self.top_n, int) or self.top_n < 1):
            raise ValueError(f"top_n must be a positive integer or None, got {self.top_n}")

    # ------------------------------------------------------------------
    # prep
    # ------------------------------------------------------------------
    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Fit the Lasso model on training data and record selected features.

        Parameters
        ----------
        data : DataFrame
            Training data (must contain outcome column).
        training : bool
            When False the step is skipped (returns self unchanged).

        Returns
        -------
        StepSelectLasso
            A new prepared instance with ``_is_prepared=True``.
        """
        if self.skip or not training:
            return self

        if self.outcome not in data.columns:
            raise ValueError(f"Outcome column '{self.outcome}' not found in data")

        # ---- resolve candidate columns --------------------------------
        candidate_cols = self._resolve_columns(data)

        if len(candidate_cols) == 0:
            warnings.warn("step_select_lasso: no candidate columns found; " "step will be a no-op.")
            prepared = replace(self)
            prepared._selected_features = []
            prepared._candidate_columns = []
            prepared._non_candidate_columns = [c for c in data.columns if c != self.outcome]
            prepared._is_prepared = True
            return prepared

        # Non-candidate columns are always kept in bake()
        non_candidate_cols = [
            c for c in data.columns if c not in candidate_cols and c != self.outcome
        ]

        # ---- build clean X / y ---------------------------------------
        subset = candidate_cols + [self.outcome]
        clean = data[subset].dropna()

        if len(clean) < max(3, self.cv):
            raise ValueError(
                f"Not enough complete rows for Lasso fitting "
                f"(need at least {max(3, self.cv)}, got {len(clean)})"
            )

        X = clean[candidate_cols].values.astype(float)
        y = clean[self.outcome].values.astype(float)

        # ---- fit Lasso -----------------------------------------------
        from sklearn.linear_model import LassoCV, Lasso
        from sklearn.feature_selection import SelectFromModel

        if self.alpha is None:
            if self.cv_type == "timeseries":
                from py_recipes.utils.cv_utils import resolve_cv_splitter

                cv_splitter = resolve_cv_splitter(
                    cv_type="timeseries",
                    n_splits=self.cv,
                    step_name="StepSelectLasso",
                    initial=getattr(self, "cv_initial", None),
                    assess=getattr(self, "cv_assess", None),
                    skip=getattr(self, "cv_skip", 0),
                    slice_limit=getattr(self, "cv_slice_limit", None),
                    cumulative=(getattr(self, "cv_window", "expanding") != "rolling"),
                )
            else:
                from py_recipes.utils.cv_utils import warn_non_timeseries_cv

                warn_non_timeseries_cv(
                    "StepSelectLasso",
                    detail="Use cv_type='timeseries' (default) to forward-chain "
                    "alpha selection without look-ahead on time-ordered data.",
                )
                cv_splitter = self.cv
            lasso = LassoCV(
                cv=cv_splitter,
                max_iter=self.max_iter,
                **_lasso_cv_count_kwargs(LassoCV, self.n_alphas),
            )
        else:
            lasso = Lasso(
                alpha=self.alpha,
                max_iter=self.max_iter,
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lasso.fit(X, y)

        # ---- select features -----------------------------------------
        coefs = np.abs(lasso.coef_)

        if not np.any(coefs > 0):
            # Every coefficient was shrunk to zero: the fit ranks no column above
            # another, so any threshold or top_n over these zeros would be an
            # arbitrary pick ("mean" of all-zero |coef| is 0 and passes every
            # column). Select nothing and keep every candidate, saying so.
            warnings.warn(
                "step_select_lasso: every Lasso coefficient is zero, so no feature "
                "was selected; keeping all {0} candidate columns.".format(len(candidate_cols))
            )
            prepared = replace(self)
            prepared._selected_features = list(candidate_cols)
            prepared._fitted_model = lasso
            prepared._candidate_columns = candidate_cols
            prepared._non_candidate_columns = non_candidate_cols
            prepared._is_prepared = True
            return prepared

        if self.top_n is not None:
            # top_n takes precedence over threshold
            n_select = min(self.top_n, len(candidate_cols))
            sorted_indices = np.argsort(coefs)[::-1][:n_select]
            selected = [candidate_cols[i] for i in sorted(sorted_indices)]
        else:
            # Use SelectFromModel with the supplied threshold
            selector = SelectFromModel(lasso, prefit=True, threshold=self.threshold)
            support_mask = selector.get_support()
            selected = [col for col, keep in zip(candidate_cols, support_mask) if keep]

            # Edge case: all features zeroed out – keep the one with highest |coef|
            if len(selected) == 0:
                best_idx = int(np.argmax(coefs))
                selected = [candidate_cols[best_idx]]
                warnings.warn(
                    "step_select_lasso: all coefficients were zero after "
                    "Lasso fit; keeping the feature with the highest |coef|."
                )

        # ---- store state ---------------------------------------------
        prepared = replace(self)
        prepared._selected_features = selected
        prepared._fitted_model = lasso
        prepared._candidate_columns = candidate_cols
        prepared._non_candidate_columns = non_candidate_cols
        prepared._is_prepared = True
        return prepared

    # ------------------------------------------------------------------
    # bake
    # ------------------------------------------------------------------
    def bake(self, data: pd.DataFrame, training: bool = False) -> pd.DataFrame:
        """
        Apply feature selection to a DataFrame.

        Keeps selected features, non-candidate columns, and the outcome (if
        present).

        Parameters
        ----------
        data : DataFrame
            Data to filter.
        training : bool
            Unused; present for API compatibility.

        Returns
        -------
        DataFrame
            Filtered DataFrame preserving original row order.
        """
        if self.skip or not self._is_prepared:
            return data.copy()

        keep = set(self._selected_features) | set(self._non_candidate_columns)
        if self.outcome in data.columns:
            keep.add(self.outcome)

        # Preserve original column order
        keep_ordered = [c for c in data.columns if c in keep]
        return data[keep_ordered].copy()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _resolve_columns(self, data: pd.DataFrame) -> List[str]:
        """Return the list of candidate predictor columns."""
        from py_recipes.selectors import resolve_selector

        if self.columns is None:
            cols = [
                c
                for c in data.columns
                if c != self.outcome and pd.api.types.is_numeric_dtype(data[c])
            ]
        elif isinstance(self.columns, str):
            cols = [self.columns]
        elif callable(self.columns):
            resolved = resolve_selector(self.columns, data)
            cols = [
                c for c in resolved if c != self.outcome and pd.api.types.is_numeric_dtype(data[c])
            ]
        else:
            cols = [c for c in list(self.columns) if c != self.outcome]

        return cols
