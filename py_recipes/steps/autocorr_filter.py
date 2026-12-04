"""
Autocorrelation-confounded feature filter.

StepSelectAutocorrFilter removes features whose apparent correlation with the
target is entirely attributable to shared autocorrelation (e.g. both series
trend upward).  The test is:

1. Fit AR(p) to each feature; collect residuals.
2. Fit AR(p) to the target; collect residuals (once, reused across features).
3. Compute the cross-correlation function (CCF) of the two residual series at
   lags 0..max_lag_ccf.
4. If max(|CCF|) >= threshold the feature is **kept** (genuine signal beyond
   shared autocorrelation); otherwise it is dropped.
"""

from dataclasses import dataclass, field, replace
from typing import List, Optional, Union, Callable
import warnings

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# AR order selection helper
# ---------------------------------------------------------------------------


def _fit_ar_residuals(series: np.ndarray, p: Optional[int], max_auto_p: int) -> np.ndarray:
    """
    Fit an AR(p) model to *series* and return the residuals.

    If *p* is None, the lag order is chosen by minimising AIC over
    lags 1..min(max_auto_p, n//4).  Falls back to p=1 if statsmodels
    raises any exception.

    Parameters
    ----------
    series : 1-D array-like of floats
    p : int or None
        Fixed lag order.  None ⇒ auto-select.
    max_auto_p : int
        Upper bound on auto-selected lag.

    Returns
    -------
    np.ndarray
        Residual array.  Length is n - p (the AR fit loses p leading
        observations).  NaNs are replaced with 0 before fitting.
    """
    from statsmodels.tsa.ar_model import AutoReg

    series = np.asarray(series, dtype=float)
    # Replace NaN with forward/backward fill; fall back to 0
    s = pd.Series(series).ffill().bfill().fillna(0.0).to_numpy()
    n = len(s)

    if p is None:
        max_p = max(1, min(max_auto_p, n // 4))
        best_p = 1
        best_aic = np.inf
        for lag in range(1, max_p + 1):
            try:
                res = AutoReg(s, lags=lag).fit()
                if res.aic < best_aic:
                    best_aic = res.aic
                    best_p = lag
            except Exception:  # noqa: BLE001 — statsmodels can raise various errors
                continue
        chosen_p = best_p
    else:
        chosen_p = max(1, int(p))

    try:
        result = AutoReg(s, lags=chosen_p).fit()
        resid = result.resid
        # resid has length n - chosen_p; replace any remaining NaN with 0
        resid = np.where(np.isfinite(resid), resid, 0.0)
        return resid
    except Exception:  # noqa: BLE001
        warnings.warn(
            f"AR({chosen_p}) fitting failed; using raw series as residuals.",
            UserWarning,
            stacklevel=4,
        )
        return s


# ---------------------------------------------------------------------------
# Cross-correlation helper
# ---------------------------------------------------------------------------


def _max_abs_ccf(resid_x: np.ndarray, resid_y: np.ndarray, max_lag: int) -> float:
    """
    Return max(|CCF(resid_x, resid_y, lag)|) for lag in 0..max_lag.

    Both arrays are trimmed to the same length (shortest wins) and
    normalised so that the zero-lag CCF equals the Pearson correlation.
    Returns 0.0 if either array is constant (zero variance).
    """
    # Align to the same length
    n = min(len(resid_x), len(resid_y))
    if n < 2:
        return 0.0
    rx = resid_x[-n:]
    ry = resid_y[-n:]

    # Check variance
    std_x = np.std(rx)
    std_y = np.std(ry)
    if std_x < 1e-14 or std_y < 1e-14:
        return 0.0

    # Normalise
    rx = (rx - np.mean(rx)) / std_x
    ry = (ry - np.mean(ry)) / std_y

    max_ccf = 0.0
    for lag in range(0, max_lag + 1):
        if lag == 0:
            ccf_val = np.mean(rx * ry)
        else:
            if lag >= n:
                break
            ccf_val = np.mean(rx[lag:] * ry[:-lag])
        max_ccf = max(max_ccf, abs(ccf_val))

    return float(max_ccf)


# ---------------------------------------------------------------------------
# Main step class
# ---------------------------------------------------------------------------


@dataclass
class StepSelectAutocorrFilter:
    """
    Remove features whose correlation with the target is purely
    autocorrelation-confounded.

    For each feature column:

    1. Fit AR(p) to the feature series; get residuals.
    2. Fit AR(p) to the target series; get residuals (fitted once, reused).
    3. Compute the cross-correlation of the two residual series at lags
       0..``max_lag_ccf``.
    4. If ``max(|CCF|) >= threshold`` the feature is **kept**; otherwise
       it is **dropped**.

    A low threshold (default 0.1) means a feature is only dropped if
    there is virtually no signal in the AR residuals — i.e. the raw
    correlation was entirely driven by shared trend/seasonality structure
    already captured by the AR models.

    Parameters
    ----------
    outcome : str
        Name of the target column (required).
    p : int or None
        AR lag order.  ``None`` (default) triggers AIC-based auto-selection
        over lags 1..min(12, n//4).  Falls back to ``p=1`` on failure.
    threshold : float
        Minimum residual CCF to **retain** a feature (default 0.1).
        Deliberately low so only wholly spurious features are removed.
    max_lag_ccf : int
        Number of lags (including lag-0) to check in the CCF (default 5).
    columns : list, str, callable, or None
        Columns to consider.  Default: all numeric predictor columns
        (everything except *outcome* and datetime columns).
    skip : bool
        When True, ``bake()`` is a no-op (default False).
    id : str or None
        Optional unique identifier for this step.
    random_state : int or None
        Unused; reserved for API consistency with other selection steps.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> rec = recipe("y ~ .", train_df)
    >>> rec = rec.step_select_autocorr_filter(outcome="y", threshold=0.1)
    >>> prepped = rec.prep(train_df)
    >>> baked = prepped.bake(train_df)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    p: Optional[int] = None
    threshold: float = 0.1
    max_lag_ccf: int = 5
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None
    random_state: Optional[int] = None  # reserved; not currently used

    # Internal fitted state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _ccf_scores: dict = field(default_factory=dict, init=False, repr=False)
    _is_fitted: bool = field(default=False, init=False, repr=False)

    # Short series threshold: skip AR fitting and keep all features
    _MIN_SERIES_LENGTH: int = field(default=20, init=False, repr=False)

    def _resolve_columns(self, data: pd.DataFrame) -> List[str]:
        """Return the list of candidate columns, excluding outcome and datetimes."""
        if self.columns is None:
            candidates = (
                data.select_dtypes(exclude=["datetime64", "datetimetz"])
                .select_dtypes(include=[np.number])
                .columns.tolist()
            )
            if self.outcome in candidates:
                candidates.remove(self.outcome)
            return candidates
        elif callable(self.columns):
            return self.columns(data)
        elif isinstance(self.columns, str):
            return [self.columns]
        else:
            return list(self.columns)

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepSelectAutocorrFilter":
        """
        Fit the autocorrelation filter on *data*.

        Parameters
        ----------
        data : pd.DataFrame
            Training data containing both predictor and outcome columns.
        training : bool
            When False this is a no-op (returns self unchanged).

        Returns
        -------
        StepSelectAutocorrFilter
            A new fitted instance (dataclass replace pattern).
        """
        if not training:
            return self

        if self.outcome not in data.columns:
            raise ValueError(
                f"StepSelectAutocorrFilter: outcome column '{self.outcome}' "
                f"not found in data columns: {list(data.columns)}"
            )

        columns = self._resolve_columns(data)

        if not columns:
            warnings.warn(
                "StepSelectAutocorrFilter: no candidate columns found; " "keeping all columns.",
                UserWarning,
                stacklevel=2,
            )
            prepared = replace(self)
            object.__setattr__(prepared, "_selected_features", [])
            object.__setattr__(prepared, "_ccf_scores", {})
            object.__setattr__(prepared, "_is_fitted", True)
            return prepared

        y_series = data[self.outcome].to_numpy()
        n = len(y_series)

        # --- Short series guard -------------------------------------------------
        if n < self._MIN_SERIES_LENGTH:
            warnings.warn(
                f"StepSelectAutocorrFilter: series too short (n={n} < "
                f"{self._MIN_SERIES_LENGTH}); keeping all {len(columns)} features "
                f"without AR filtering.",
                UserWarning,
                stacklevel=2,
            )
            prepared = replace(self)
            object.__setattr__(prepared, "_selected_features", list(columns))
            object.__setattr__(prepared, "_ccf_scores", {c: np.nan for c in columns})
            object.__setattr__(prepared, "_is_fitted", True)
            return prepared

        # --- Fit AR to target (once) -------------------------------------------
        max_auto_p = 12
        y_resid = _fit_ar_residuals(y_series, self.p, max_auto_p)

        # --- Per-feature CCF test -----------------------------------------------
        selected: List[str] = []
        scores: dict = {}

        for col in columns:
            x_series = data[col].to_numpy()
            x_resid = _fit_ar_residuals(x_series, self.p, max_auto_p)

            score = _max_abs_ccf(x_resid, y_resid, self.max_lag_ccf)
            scores[col] = score

            if score >= self.threshold:
                selected.append(col)

        prepared = replace(self)
        object.__setattr__(prepared, "_selected_features", selected)
        object.__setattr__(prepared, "_ccf_scores", scores)
        object.__setattr__(prepared, "_is_fitted", True)
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted filter to *data*.

        Drops columns that were filtered out during ``prep``.  The outcome
        column is always retained if present.

        Parameters
        ----------
        data : pd.DataFrame

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If called before ``prep``.
        """
        from sklearn.exceptions import NotFittedError

        if self.skip:
            return data

        if not self._is_fitted:
            raise NotFittedError(
                "StepSelectAutocorrFilter has not been fitted. " "Call prep() before bake()."
            )

        # Determine columns to keep: selected features + outcome + any non-candidates
        result = data.copy()

        # All columns originally considered
        candidates = self._resolve_columns(data)

        # Columns to drop = candidates that are NOT in _selected_features
        cols_to_drop = [
            c for c in candidates if c not in self._selected_features and c in result.columns
        ]
        if cols_to_drop:
            result = result.drop(columns=cols_to_drop)

        return result
