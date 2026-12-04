"""
Serialization helpers for converting between DataFrames and MCP-friendly formats.
"""

import io
from typing import Optional

import numpy as np
import pandas as pd

from py_mcp.config import settings

# Client-supplied previews. Defaults in the tools sit inside these bounds.
MAX_FRAME_ROWS = 2000
MIN_PLOT_EDGE = 64
MAX_PLOT_EDGE = 1600
MAX_IMAGE_BYTES = 2_000_000


def check_max_rows(max_rows: int, *, limit: int = MAX_FRAME_ROWS) -> int:
    """Reject a preview length that ``DataFrame.head`` would misread.

    ``head(-1)`` drops the last row and ``head(0)`` returns nothing. A very
    large value would paste the whole frame into the tool reply.
    """
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or not 1 <= max_rows <= limit:
        raise ValueError(f"max_rows must be an integer from 1 to {limit}")
    return max_rows


def check_plot_edge(value: int, name: str) -> int:
    """Reject a plot edge that would ask the renderer for a tiny or huge image."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not MIN_PLOT_EDGE <= value <= MAX_PLOT_EDGE
    ):
        raise ValueError(f"{name} must be an integer from {MIN_PLOT_EDGE} to {MAX_PLOT_EDGE}")
    return value


def dataframe_to_markdown(
    df: pd.DataFrame,
    max_rows: Optional[int] = None,
    title: Optional[str] = None,
    float_format: str = ".4f",
) -> str:
    """Convert a DataFrame to a markdown table, truncated to max_rows.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to convert.
    max_rows : int, optional
        Maximum rows to include. Defaults to settings.max_dataframe_rows.
    title : str, optional
        Optional title to prepend.
    float_format : str
        Format string for float columns.

    Returns
    -------
    str
        Markdown-formatted table string.
    """
    if max_rows is None:
        max_rows = settings.max_dataframe_rows

    parts = []
    if title:
        parts.append(f"### {title}\n")

    truncated = len(df) > max_rows
    display_df = df.head(max_rows) if truncated else df

    # Format floats
    formatted = display_df.copy()
    for col in formatted.select_dtypes(include=[np.floating]).columns:
        formatted[col] = formatted[col].map(
            lambda x: f"{x:{float_format}}" if pd.notna(x) else "NaN"
        )

    try:
        # disable_numparse=True is required: tabulate (pandas.to_markdown's
        # backend) auto-detects numeric-looking strings and RE-formats them
        # with its own default float rules, silently overriding the
        # float_format string built above (e.g. collapsing "0.0000" to a
        # bare "0", or switching large values to scientific notation).
        parts.append(formatted.to_markdown(index=False, disable_numparse=True))
    except ImportError:
        # pandas.to_markdown requires optional ``tabulate``; fall back so MCP
        # tools still succeed under a minimal [mcp] install.
        parts.append(formatted.to_string(index=False))

    if truncated:
        parts.append(f"\n*Showing {max_rows} of {len(df)} rows*")

    return "\n".join(parts)


def dataframe_to_dict(df: pd.DataFrame, max_rows: Optional[int] = None) -> dict:
    """Convert a DataFrame to a JSON-serializable dict.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to convert.
    max_rows : int, optional
        Maximum rows to include.

    Returns
    -------
    dict
        Dictionary with 'columns', 'data', 'shape', and 'truncated' keys.
    """
    if max_rows is None:
        max_rows = settings.max_dataframe_rows

    truncated = len(df) > max_rows
    display_df = df.head(max_rows) if truncated else df

    # Convert to records, handling NaN/datetime
    records = display_df.where(pd.notna(display_df), None).to_dict(orient="records")

    return {
        "columns": list(df.columns),
        "data": records,
        "shape": list(df.shape),
        "truncated": truncated,
    }


def csv_string_to_dataframe(
    csv_data: str,
    date_columns: Optional[list] = None,
) -> pd.DataFrame:
    """Parse a CSV string into a DataFrame.

    Parameters
    ----------
    csv_data : str
        CSV content as a string.
    date_columns : list, optional
        Column names to parse as dates.

    Returns
    -------
    pd.DataFrame
    """
    parse_dates = date_columns or False
    return pd.read_csv(io.StringIO(csv_data), parse_dates=parse_dates)


def summarize_dataframe(df: pd.DataFrame) -> dict:
    """Generate a summary dict for a DataFrame.

    Returns
    -------
    dict
        Keys: shape, columns, dtypes, null_counts, numeric_summary
    """
    summary = {
        "shape": {"rows": len(df), "columns": len(df.columns)},
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "null_counts": df.isnull().sum().to_dict(),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
    }

    # Numeric summary
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        desc = df[numeric_cols].describe()
        summary["numeric_summary"] = desc.to_dict()

    return summary


def image_result(text: str, png_bytes: bytes) -> list | str:
    """Build an MCP tool result with a short text part plus a real image block.

    Returning the PNG as image content (instead of base64 inside the text)
    lets the client show the image to the model without spending ~100k
    characters of context on an opaque string. Tools returning this must be
    registered with ``@mcp.tool(output_schema=None)``.

    A PNG over ``MAX_IMAGE_BYTES`` is left out. The text is still returned,
    with a sentence that names the size.
    """
    if len(png_bytes) > MAX_IMAGE_BYTES:
        return (
            f"{text}\n\nImage omitted: PNG is {len(png_bytes)} bytes, "
            f"above the {MAX_IMAGE_BYTES} byte limit."
        )
    from fastmcp.utilities.types import Image

    return [text, Image(data=png_bytes, format="png")]
