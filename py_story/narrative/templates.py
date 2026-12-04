"""
Formatting helpers and natural-language template functions for narrative generation.

Provides reusable utilities for constructing grammatically correct, quantitatively
precise sentences about model features and performance metrics.
"""

import math
import numbers
import pandas as pd


def format_number(value: float, precision: int = 2) -> str:
    """
    Format a number with commas and fixed decimal places.

    Very small values are represented with a less-than prefix to avoid
    misleading zeros.

    Parameters
    ----------
    value : float
        Numeric value to format
    precision : int
        Number of decimal places

    Returns
    -------
    str
        Formatted string, e.g. '1,234.50' or '<0.001'

    Examples
    --------
    >>> format_number(1234.5)
    '1,234.50'
    >>> format_number(0.0001)
    '<0.01'
    >>> format_number(-0.0001)
    '>-0.01'
    >>> format_number(-42.7, precision=1)
    '-42.7'
    """
    if not isinstance(value, (int, float)) or math.isnan(value):
        return "N/A"

    # Handle values whose magnitude would round to a misleading zero at this
    # precision. The comparison direction must track the sign of `value` --
    # positive values are "less than" the threshold, negative values are
    # "greater than" the negated threshold -- otherwise the sign is lost.
    threshold = 10 ** (-precision)
    if abs(value) > 0 and abs(value) < threshold:
        if value < 0:
            return f">-{threshold:g}"
        return f"<{threshold:g}"

    fmt = f"{{:,.{precision}f}}"
    return fmt.format(value)


def format_percentage(value: float, precision: int = 0) -> str:
    """
    Format a fraction (0-1) or a raw percentage as a percentage string.

    If value is in [0, 1] it is treated as a fraction and multiplied by 100.
    Values outside that range are assumed to already be percentages.

    Parameters
    ----------
    value : float
        Fraction (0-1) or percentage value
    precision : int
        Decimal places

    Returns
    -------
    str
        Formatted percentage string, e.g. '87%' or '12.5%'

    Examples
    --------
    >>> format_percentage(0.87)
    '87%'
    >>> format_percentage(42.3, precision=1)
    '42.3%'
    """
    # numbers.Real covers numpy scalars: np.float32 is not a ``float`` subclass.
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or math.isnan(value):
        return "N/A"

    pct = value * 100 if 0.0 <= abs(value) <= 1.0 else value
    if precision == 0:
        return f"{pct:.0f}%"
    return f"{pct:.{precision}f}%"


def format_pvalue(p: float) -> str:
    """
    Format a p-value with appropriate precision.

    Very small p-values are shown as less-than thresholds to avoid
    implying false precision.

    Parameters
    ----------
    p : float
        P-value in [0, 1]

    Returns
    -------
    str
        Formatted string, e.g. 'p < 0.001', 'p = 0.03'

    Examples
    --------
    >>> format_pvalue(0.0001)
    'p < 0.001'
    >>> format_pvalue(0.03)
    'p = 0.030'
    >>> format_pvalue(0.1234)
    'p = 0.123'
    """
    if not isinstance(p, (int, float)) or math.isnan(p):
        return "p = N/A"

    if p < 0.001:
        return "p < 0.001"
    if p < 0.01:
        return f"p = {p:.3f}"
    if p < 0.05:
        return f"p = {p:.3f}"
    return f"p = {p:.3f}"


def describe_r_squared(r2: float) -> str:
    """
    Produce a qualitative description of an R-squared value.

    Parameters
    ----------
    r2 : float
        R-squared value, typically in [0, 1]

    Returns
    -------
    str
        Description string, e.g. 'excellent (R² = 0.92)'

    Examples
    --------
    >>> describe_r_squared(0.92)
    'excellent (R² = 0.92)'
    >>> describe_r_squared(0.60)
    'moderate (R² = 0.60)'
    >>> describe_r_squared(0.30)
    'limited (R² = 0.30)'
    """
    if not isinstance(r2, (int, float)) or math.isnan(r2):
        return "unknown fit quality"

    if r2 >= 0.9:
        quality = "excellent"
    elif r2 >= 0.75:
        quality = "good"
    elif r2 >= 0.5:
        quality = "moderate"
    else:
        quality = "limited"

    return f"{quality} (R\u00b2 = {r2:.2f})"


def describe_accuracy(accuracy: float) -> str:
    """
    Produce a qualitative description of a classification accuracy value.

    Parameters
    ----------
    accuracy : float
        Accuracy value, typically in [0, 1] (values outside that range are
        assumed to already be a percentage, matching :func:`format_percentage`).

    Returns
    -------
    str
        Description string, e.g. 'excellent (99% accuracy)'

    Examples
    --------
    >>> describe_accuracy(0.99)
    'excellent (99% accuracy)'
    >>> describe_accuracy(0.80)
    'good (80% accuracy)'
    >>> describe_accuracy(0.60)
    'moderate (60% accuracy)'
    >>> describe_accuracy(0.30)
    'limited (30% accuracy)'
    """
    if not isinstance(accuracy, (int, float)) or math.isnan(accuracy):
        return "unknown classification quality"

    frac = accuracy / 100 if abs(accuracy) > 1.0 else accuracy

    if frac >= 0.9:
        quality = "excellent"
    elif frac >= 0.75:
        quality = "good"
    elif frac >= 0.5:
        quality = "moderate"
    else:
        quality = "limited"

    return f"{quality} ({format_percentage(accuracy)} accuracy)"


def describe_direction(direction: str, feature: str, target: str) -> str:
    """
    Convert a direction label into a natural-language relationship sentence.

    Parameters
    ----------
    direction : str
        'positive', 'negative', 'flat', or 'nonmonotonic'
    feature : str
        Feature variable name
    target : str
        Target variable name

    Returns
    -------
    str
        Human-readable sentence fragment, e.g.
        'As temperature increases, sales tend to increase.'

    Examples
    --------
    >>> describe_direction('positive', 'temperature', 'sales')
    'As temperature increases, sales tend to increase.'
    >>> describe_direction('negative', 'price', 'demand')
    'As price increases, demand tends to decrease.'
    """
    direction = (direction or "").lower()

    if direction == "positive":
        return f"As {feature} increases, {target} tends to increase."
    elif direction == "negative":
        return f"As {feature} increases, {target} tends to decrease."
    elif direction in ("flat", "none"):
        return f"Changes in {feature} have little net effect on {target}."
    else:  # nonmonotonic, unknown, etc.
        return (
            f"The relationship between {feature} and {target} is nonmonotonic "
            f"— the direction of effect reverses at certain values."
        )


def describe_magnitude(
    slope: float,
    feature: str,
    target: str,
    feature_unit: str = "unit",
) -> str:
    """
    Construct a magnitude sentence from a linear PDP slope.

    Parameters
    ----------
    slope : float
        Change in target per 1-unit change in feature (PDP slope)
    feature : str
        Feature variable name
    target : str
        Target variable name
    feature_unit : str
        Unit label for the feature (default 'unit')

    Returns
    -------
    str
        Magnitude sentence, e.g.
        'For every 1-unit increase in temperature, sales change by approximately 240.00.'

    Examples
    --------
    >>> describe_magnitude(240.0, 'temperature', 'sales')
    'For every 1-unit increase in temperature, sales change by approximately 240.00.'
    """
    if not isinstance(slope, (int, float)) or math.isnan(slope):
        return ""

    direction_word = "increase" if slope >= 0 else "decrease"
    abs_slope = abs(slope)
    return (
        f"For every 1-{feature_unit} increase in {feature}, "
        f"{target} changes by approximately {format_number(abs_slope)} "
        f"(a {direction_word})."
    )


def ordinal(n: int) -> str:
    """
    Convert an integer to its ordinal string representation.

    Parameters
    ----------
    n : int
        Positive integer

    Returns
    -------
    str
        Ordinal string, e.g. '1st', '2nd', '3rd', '4th'

    Examples
    --------
    >>> ordinal(1)
    '1st'
    >>> ordinal(11)
    '11th'
    >>> ordinal(22)
    '22nd'
    """
    if not isinstance(n, int) or n < 1:
        return str(n)

    # Special cases for 11th, 12th, 13th
    if 11 <= n % 100 <= 13:
        suffix = "th"
    elif n % 10 == 1:
        suffix = "st"
    elif n % 10 == 2:
        suffix = "nd"
    elif n % 10 == 3:
        suffix = "rd"
    else:
        suffix = "th"

    return f"{n}{suffix}"


def importance_comparison(
    feature_importance: float,
    all_importances: "pd.Series",
) -> str:
    """
    Generate relative importance context for a feature.

    Compares the feature's importance to the median and to the next-ranked
    feature (if the series is sorted descending).

    Parameters
    ----------
    feature_importance : float
        The importance score of the target feature
    all_importances : pd.Series
        All importance scores (need not be sorted)

    Returns
    -------
    str
        Comparison string, e.g. '3.2x more influential than the median feature'

    Examples
    --------
    >>> import pandas as pd
    >>> scores = pd.Series([0.42, 0.14, 0.10, 0.08, 0.05])
    >>> importance_comparison(0.42, scores)
    '3.0x more influential than the median feature'
    """
    if all_importances is None or len(all_importances) == 0:
        return ""

    valid = all_importances.dropna()
    if len(valid) == 0:
        return ""

    median_imp = float(valid.median())
    if median_imp <= 0:
        return ""

    ratio = feature_importance / median_imp
    if ratio >= 1.1:
        return f"{ratio:.1f}x more influential than the median feature"
    elif ratio < 0.9:
        return f"{1/ratio:.1f}x less influential than the median feature"
    else:
        # Near-median — check if far below the top feature
        top_imp = float(valid.max())
        if top_imp > 0 and feature_importance < top_imp * 0.5:
            return "ranks near the median importance level, well below " "the dominant feature"
        return "similar in influence to the median feature"


def _pluralise(word: str, n: int) -> str:
    """Return word with 's' appended if n != 1."""
    return word if n == 1 else word + "s"
