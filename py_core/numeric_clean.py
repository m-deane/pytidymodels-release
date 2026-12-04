"""One cleaner for stringified numeric cells.

``ShapEngine._clean_numeric_data`` and
``RelationshipAnalyzer._clean_numeric_data`` both call
``clean_numeric_frame``. This module is not imported from ``py_core``'s
package init, so ``import py_core`` does not load pandas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def clean_numeric_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Convert stringified arrays and scientific-notation cells to floats.

    ``[1.5210751E2]`` becomes 152.10751. A one-element list or array becomes
    its only value. A column of plain text is left unchanged when the sample
    does not look numeric. The input frame is not modified.

    Args:
        data: DataFrame to clean.

    Returns:
        A copy with numeric-looking object columns coerced.
    """

    def clean_value(val):
        """Convert stringified array values to float."""
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float, np.integer, np.floating)):
            return float(val)
        if isinstance(val, str):
            # Remove brackets and whitespace
            cleaned = val.strip().strip("[]").strip()
            try:
                return float(cleaned)
            except (ValueError, TypeError):
                return np.nan
        if isinstance(val, (list, np.ndarray)):
            # Extract first element from single-element arrays
            if len(val) == 1:
                return float(val[0])
            return np.nan
        return val

    result = data.copy()
    for col in result.columns:
        # Pandas 2 keeps these cells as object. Pandas 3 stores the text
        # column as StringDtype, which the old ``dtype == "object"`` check
        # skipped, so "[1.5210751E2]" stayed a string.
        string_dtype = pd.api.types.is_string_dtype(result[col].dtype)
        if result[col].dtype == "object" or string_dtype:
            # Check if column contains stringified numbers
            sample_vals = result[col].dropna().head(10).tolist()
            if sample_vals:
                # Check if values look like stringified numbers/arrays
                looks_numeric = all(
                    isinstance(v, str)
                    and (
                        v.strip().startswith("[")
                        or v.replace(".", "", 1)
                        .replace("-", "", 1)
                        .replace("E", "", 1)
                        .replace("e", "", 1)
                        .replace("+", "", 1)
                        .isdigit()
                    )
                    for v in sample_vals
                    if isinstance(v, str)
                )
                if looks_numeric:
                    result[col] = result[col].apply(clean_value)

    return result
