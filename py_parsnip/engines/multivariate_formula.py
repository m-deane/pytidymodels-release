"""Formula parsing shared by multivariate raw-path engines."""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from py_parsnip.utils import _expand_dot_notation, _parse_ts_formula


def parse_multivariate_endog(
    data: pd.DataFrame,
    formula: str,
    date_col: Optional[str],
    min_outcomes: int = 2,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], List[str], List[str], np.ndarray]:
    """Split ``y1 + y2 ~ x`` into an outcome frame, optional exog, and dates.

    The date column is an index, not a predictor. ``.`` on the right-hand side
    expands to the remaining numeric columns and then drops the outcomes.
    """
    parts = formula.split("~")
    if len(parts) != 2:
        raise ValueError("Invalid formula: {0}".format(formula))

    outcome_names = [name.strip() for name in parts[0].split("+") if name.strip()]
    if len(outcome_names) < min_outcomes:
        raise ValueError(
            "This model requires at least {0} outcome variables. Got {1}. "
            "Use a 'y1 + y2 ~ ...' formula.".format(min_outcomes, outcome_names)
        )

    missing = [name for name in outcome_names if name not in data.columns]
    if missing:
        raise ValueError("Outcomes {0} not found in data".format(missing))

    _, exog_vars = _parse_ts_formula(
        "{0} ~ {1}".format(outcome_names[0], parts[1].strip()),
        date_col,  # type: ignore[arg-type]
    )
    exog_vars = _expand_dot_notation(exog_vars, data, outcome_names[0], date_col)  # type: ignore[arg-type]
    exclude = set(outcome_names)
    if date_col and date_col != "__index__":
        exclude.add(date_col)
    exog_vars = [col for col in exog_vars if col not in exclude]

    missing_x = [col for col in exog_vars if col not in data.columns]
    if missing_x:
        raise ValueError("Exogenous variables {0} not found in data".format(missing_x))

    if date_col == "__index__":
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("date_col is '__index__' but data has no DatetimeIndex")
        y = data[outcome_names]
        exog = data[exog_vars] if exog_vars else None
        dates = np.asarray(data.index.values)
    elif date_col is not None:
        indexed = data.set_index(date_col)
        y = indexed[outcome_names]
        exog = indexed[exog_vars] if exog_vars else None
        dates = np.asarray(data[date_col].values)
    else:
        y = data[outcome_names]
        exog = data[exog_vars] if exog_vars else None
        dates = np.arange(len(y))

    return y, exog, outcome_names, exog_vars, dates
