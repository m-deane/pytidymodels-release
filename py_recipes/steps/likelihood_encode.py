"""Likelihood encodings that are not ``step_target_encode``.

Three supervised encoders, each a different shrinkage of the per-level
outcome mean toward the grand mean:

* ``step_lencode_bayes`` — empirical-Bayes / James-Stein weight
  ``n / (n + prior_count)``.
* ``step_lencode_glm`` — a ridge regression of the numeric outcome on a
  one-hot of the category. A 0/1 outcome is still ridge on that scale, not
  a binomial GLM.
* ``step_lencode_mixed`` — method-of-moments partial pooling. This is not a
  ``MixedLM`` / lme4 fit.

Unseen levels bake to the training grand mean. These steps do not replace
``step_target_encode`` (sklearn ``TargetEncoder``).
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Union

import numpy as np
import pandas as pd

from py_recipes.selectors import resolve_selector


def _resolve_columns(columns, data: pd.DataFrame, outcome: str) -> List[str]:
    """Columns to encode, never including the outcome."""
    if columns is None:
        cols = []
        for name in data.columns:
            if name == outcome:
                continue
            series = data[name]
            if (
                pd.api.types.is_object_dtype(series)
                or pd.api.types.is_categorical_dtype(series)
                or pd.api.types.is_string_dtype(series)
            ):
                cols.append(name)
        return cols
    resolved = list(resolve_selector(columns, data))
    return [name for name in resolved if name != outcome]


def _level_table(series: pd.Series, outcome: pd.Series):
    """Return (counts, means, grand_mean) after dropping missing pairs."""
    frame = pd.DataFrame({"level": series.to_numpy(), "y": np.asarray(outcome, dtype=float)})
    frame = frame.dropna()
    if len(frame) == 0:
        raise ValueError("likelihood encoding found no non-missing outcome rows")
    grouped = frame.groupby("level", sort=False)["y"]
    counts = grouped.count().astype(float)
    means = grouped.mean().astype(float)
    grand = float(frame["y"].mean())
    return counts, means, grand


def _as_mapping(encoded: pd.Series) -> Dict[Any, float]:
    return {level: float(encoded.loc[level]) for level in encoded.index}


@dataclass
class PreparedStepLencode:
    """Fitted likelihood encoding. Unseen non-missing levels use ``global_mean``."""

    columns: List[str]
    mappings: Dict[str, Dict[Any, float]]
    global_mean: float
    outcome: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Replace each encoded column with its training map."""
        result = data.copy()
        for col in self.columns:
            if col not in result.columns:
                continue
            mapped = result[col].map(self.mappings.get(col, {}))
            unseen = result[col].notna() & mapped.isna()
            result[col] = mapped.mask(unseen, self.global_mean)
        return result


def _check_outcome(data: pd.DataFrame, outcome: str, step_name: str) -> pd.Series:
    if not outcome:
        raise ValueError("{0} requires outcome=".format(step_name))
    if outcome not in data.columns:
        raise ValueError(
            "{0}: outcome column '{1}' not found. Available: {2}".format(
                step_name, outcome, list(data.columns)
            )
        )
    y = data[outcome]
    if not pd.api.types.is_numeric_dtype(y):
        raise ValueError("{0} outcome '{1}' must be numeric".format(step_name, outcome))
    return y


@dataclass
class StepLencodeBayes:
    """Shrink each level mean toward the grand mean with a fixed prior count.

    ``is_supervised`` is a class attribute, not a constructor field.
    """

    columns: Union[str, List[str], Callable, None] = None
    outcome: str = ""
    prior_count: float = 5.0
    is_supervised = True

    def prep(self, data: pd.DataFrame, training: bool = True) -> PreparedStepLencode:
        """Fit empirical-Bayes encodings."""
        if self.prior_count <= 0:
            raise ValueError(
                "step_lencode_bayes prior_count must be > 0, got {0}".format(self.prior_count)
            )
        y = _check_outcome(data, self.outcome, "step_lencode_bayes")
        cols = _resolve_columns(self.columns, data, self.outcome)
        mappings: Dict[str, Dict[Any, float]] = {}
        grand = float(np.nanmean(np.asarray(y, dtype=float))) if len(y) else 0.0
        for col in cols:
            counts, means, grand = _level_table(data[col], y)
            weight = counts / (counts + float(self.prior_count))
            encoded = weight * means + (1.0 - weight) * grand
            mappings[col] = _as_mapping(encoded)
        return PreparedStepLencode(
            columns=cols, mappings=mappings, global_mean=grand, outcome=self.outcome
        )


@dataclass
class StepLencodeGLM:
    """Encode levels by a ridge fit of the outcome on that column's one-hot.

    Numeric outcome only. A binary 0/1 target is ridge on the observed
    scale, not a binomial GLM. ``is_supervised`` is a class attribute.
    """

    columns: Union[str, List[str], Callable, None] = None
    outcome: str = ""
    alpha: float = 1.0
    is_supervised = True

    def prep(self, data: pd.DataFrame, training: bool = True) -> PreparedStepLencode:
        """Fit one ridge per column."""
        from sklearn.linear_model import Ridge

        if self.alpha < 0:
            raise ValueError("step_lencode_glm alpha must be >= 0, got {0}".format(self.alpha))
        y = _check_outcome(data, self.outcome, "step_lencode_glm")
        cols = _resolve_columns(self.columns, data, self.outcome)
        mappings: Dict[str, Dict[Any, float]] = {}
        grand = float(np.nanmean(np.asarray(y, dtype=float))) if len(y) else 0.0
        for col in cols:
            frame = pd.DataFrame({"level": data[col].to_numpy(), "y": np.asarray(y, dtype=float)})
            frame = frame.dropna()
            if len(frame) == 0:
                mappings[col] = {}
                continue
            grand = float(frame["y"].mean())
            dummies = pd.get_dummies(frame["level"])
            model = Ridge(alpha=float(self.alpha))
            model.fit(dummies.to_numpy(dtype=float), frame["y"].to_numpy(dtype=float))
            predicted = model.predict(np.eye(dummies.shape[1]))
            mappings[col] = {
                level: float(value) for level, value in zip(dummies.columns, predicted)
            }
        return PreparedStepLencode(
            columns=cols, mappings=mappings, global_mean=grand, outcome=self.outcome
        )


@dataclass
class StepLencodeMixed:
    """Method-of-moments partial pool between the level mean and the grand mean.

    Between-group variance is the moment estimate of the random-intercept
    variance. When that estimate is zero, every level uses the grand mean.
    This is not a full mixed-model fit. ``is_supervised`` is a class attribute.
    """

    columns: Union[str, List[str], Callable, None] = None
    outcome: str = ""
    is_supervised = True

    def prep(self, data: pd.DataFrame, training: bool = True) -> PreparedStepLencode:
        """Fit method-of-moments encodings."""
        y = _check_outcome(data, self.outcome, "step_lencode_mixed")
        cols = _resolve_columns(self.columns, data, self.outcome)
        mappings: Dict[str, Dict[Any, float]] = {}
        grand = float(np.nanmean(np.asarray(y, dtype=float))) if len(y) else 0.0
        for col in cols:
            counts, means, grand = _level_table(data[col], y)
            frame = pd.DataFrame({"level": data[col].to_numpy(), "y": np.asarray(y, dtype=float)})
            frame = frame.dropna()
            within = frame.groupby("level", sort=False)["y"].var(ddof=1)
            n_minus = counts - 1.0
            denom = float(n_minus.sum())
            if denom <= 0:
                within_var = 0.0
            else:
                aligned = within.reindex(counts.index).fillna(0.0)
                within_var = float((n_minus * aligned).sum() / denom)
            k = int(len(counts))
            if k <= 1:
                between_var = 0.0
            else:
                between_var = float((counts * (means - grand) ** 2).sum() / (k - 1))
            mean_n = float(counts.mean()) if k else 1.0
            tau2 = max(0.0, (between_var - within_var) / max(mean_n, 1.0))
            if tau2 <= 1e-12:
                encoded = pd.Series(grand, index=means.index, dtype=float)
            else:
                shrink = within_var / tau2
                weight = counts / (counts + shrink)
                encoded = weight * means + (1.0 - weight) * grand
            mappings[col] = _as_mapping(encoded)
        return PreparedStepLencode(
            columns=cols, mappings=mappings, global_mean=grand, outcome=self.outcome
        )
