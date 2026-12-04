"""Broom-style ``tidy()`` for fitted models.

Scope is the coefficient frame from ``extract_outputs()``: ``linear_reg``,
``glm``, and tree importances (stored in the coefficient column) map onto
``term`` / ``estimate`` / ``std_error`` / ``statistic`` / ``p_value``.

A ``tidy`` method on every engine is out of scope. Engines that do not return
a coefficient frame still tidy to an empty table with those columns.
"""

from typing import Any

import numpy as np
import pandas as pd

_TIDY_COLUMNS = ["term", "estimate", "std_error", "statistic", "p_value"]


def tidy_coefficients(coefficients: pd.DataFrame) -> pd.DataFrame:
    """Map an ``extract_outputs()`` coefficient frame onto broom column names.

    ``variable`` becomes ``term``. ``coefficient`` becomes ``estimate``.
    ``t_stat`` is preferred over ``z_stat`` when both are present; either
    becomes ``statistic``.
    """
    if not isinstance(coefficients, pd.DataFrame):
        raise TypeError(
            "tidy_coefficients() expected a DataFrame, got {0}".format(type(coefficients).__name__)
        )
    if len(coefficients) == 0 or "variable" not in coefficients.columns:
        if "term" in coefficients.columns and "estimate" in coefficients.columns:
            out = coefficients.copy()
            for column in _TIDY_COLUMNS:
                if column not in out.columns:
                    out[column] = pd.NA
            return out[_TIDY_COLUMNS].reset_index(drop=True)
        return pd.DataFrame(columns=_TIDY_COLUMNS)

    statistic = pd.Series(pd.NA, index=coefficients.index, dtype="Float64")
    if "t_stat" in coefficients.columns:
        statistic = coefficients["t_stat"]
    elif "z_stat" in coefficients.columns:
        statistic = coefficients["z_stat"]
    elif "statistic" in coefficients.columns:
        statistic = coefficients["statistic"]

    if "coefficient" in coefficients.columns:
        estimate = coefficients["coefficient"].to_numpy()
    elif "estimate" in coefficients.columns:
        estimate = coefficients["estimate"].to_numpy()
    else:
        estimate = np.full(len(coefficients), np.nan)

    std_error = (
        coefficients["std_error"].to_numpy()
        if "std_error" in coefficients.columns
        else np.full(len(coefficients), np.nan)
    )
    p_value = (
        coefficients["p_value"].to_numpy()
        if "p_value" in coefficients.columns
        else np.full(len(coefficients), np.nan)
    )
    if isinstance(statistic, pd.Series):
        statistic = statistic.to_numpy()
    return pd.DataFrame(
        {
            "term": coefficients["variable"].to_numpy(),
            "estimate": estimate,
            "std_error": std_error,
            "statistic": statistic,
            "p_value": p_value,
        }
    )


def tidy(fit: Any) -> pd.DataFrame:
    """Tidy a fitted model that implements ``extract_outputs()``.

    Parameters
    ----------
    fit:
        A ``ModelFit`` (or any object whose ``extract_outputs()`` returns
        ``(outputs, coefficients, stats)``).
    """
    if not hasattr(fit, "extract_outputs"):
        raise TypeError(
            "tidy() supports fitted models with extract_outputs() "
            "(linear_reg, glm, and tree importances). Got {0}.".format(type(fit).__name__)
        )
    _outputs, coefficients, _stats = fit.extract_outputs()
    return tidy_coefficients(coefficients)
