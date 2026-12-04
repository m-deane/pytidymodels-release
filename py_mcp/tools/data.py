"""
Data management tools - load, explore, transform, and profile datasets.

Provides load_dataset (from CSV string or file path), explore_dataset
(summary statistics, dtypes, nulls, optional correlations), transform_dataset
(cleaning/transformation), and profile_for_modeling (structured recommendations).
"""

import ast as _ast
import io
import logging
import os
import re

import numpy as np
import pandas as pd

from py_mcp.recommend_engine import _is_text_or_category
from fastmcp import Context

from py_mcp.config import settings
from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.serialization import (
    csv_string_to_dataframe,
    dataframe_to_markdown,
    summarize_dataframe,
)
from py_mcp.server import mcp

logger = logging.getLogger("py_mcp.tools.data")


def _resolve_data_path(file_path: str) -> str:
    """Resolve ``file_path`` to a real path inside ``settings.data_root``.

    Symlinks and ``..`` segments are resolved before the containment check.
    Anything outside the root is rejected with one fixed message that does not
    reveal whether the path exists.
    """
    root = os.path.realpath(settings.data_root)
    candidate = file_path.strip()
    if not os.path.isabs(candidate):
        candidate = os.path.join(root, candidate)
    real = os.path.realpath(candidate)
    try:
        inside = os.path.commonpath([root, real]) == root
    except ValueError:  # different drives on Windows
        inside = False
    if not inside:
        raise MCPToolError(
            "file_path is not permitted",
            "The path is outside the directory this server may read from (MCP_DATA_ROOT)",
            "Use a path under the configured data root, or pass the data as csv_data",
        )
    return real


@mcp.tool()
@handle_tool_error
def list_registered_datasets(ctx: Context) -> str:
    """List all datasets currently stored in the dataset registry.

    Shows dataset_id, name, shape, and age for each dataset.
    Use the dataset_id with modeling, evaluation, and other tools.

    Returns
    -------
    str
        Markdown table of registered datasets, or a message if empty.
    """
    datasets = ctx.lifespan_context.datasets.list_datasets()
    if not datasets:
        return "No datasets registered. Use `load_dataset` to load a CSV file."

    rows = []
    for d in datasets:
        shape = d.get("shape", [0, 0])
        rows.append(
            {
                "dataset_id": d["dataset_id"],
                "name": d.get("name", ""),
                "rows": shape[0],
                "columns": shape[1],
                "age_seconds": d.get("age_seconds", 0),
            }
        )

    import pandas as pd

    df = pd.DataFrame(rows)
    parts = [
        f"### Registered Datasets ({len(rows)})",
        "",
        dataframe_to_markdown(df, title="Datasets"),
    ]
    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def list_datasets_info(ctx: Context) -> str:
    """Show detailed information for all registered datasets.

    For each dataset shows: ID, name, shape, column names with dtypes,
    approximate memory usage, NaN counts per column, and date range
    for any datetime columns.

    Returns
    -------
    str
        Markdown with detailed info per dataset, or a message if empty.
    """
    datasets_meta = ctx.lifespan_context.datasets.list_datasets()
    if not datasets_meta:
        return "No datasets registered. Use `load_dataset` to load a CSV file."

    parts = [f"## Registered Datasets ({len(datasets_meta)})", ""]

    for meta in datasets_meta:
        dataset_id = meta["dataset_id"]
        name = meta.get("name", "")
        df = ctx.lifespan_context.datasets.get(dataset_id)
        rows, cols = df.shape
        mem_mb = round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2)

        parts.append(f"### `{dataset_id}`")
        parts.append(f"**Name**: {name}  ")
        parts.append(f"**Shape**: {rows} rows x {cols} columns  ")
        parts.append(f"**Memory**: {mem_mb} MB")
        parts.append("")

        # Column table with dtypes and NaN counts
        parts.append("| Column | Type | NaN |")
        parts.append("|--------|------|-----|")
        nan_counts = df.isnull().sum()
        for col in df.columns:
            dtype = str(df[col].dtype)
            n_nan = int(nan_counts[col])
            nan_str = str(n_nan) if n_nan > 0 else "0"
            parts.append(f"| {col} | {dtype} | {nan_str} |")

        # Date ranges for datetime columns
        dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        if dt_cols:
            parts.append("")
            for dc in dt_cols:
                valid = df[dc].dropna()
                if len(valid) > 0:
                    parts.append(f"**Date range** (`{dc}`): {valid.min()} to {valid.max()}")

        parts.append("")
        parts.append("---")
        parts.append("")

    return "\n".join(parts)


# --- transform_dataset filter safety ---------------------------------------
# DataFrame.query evaluates its string: pandas 2.3.3 accepts attribute access and
# method calls on columns, so a filter such as ``x.to_csv('/path') == 'z'``
# writes a file before the comparison even runs (verified 2026-10-02). Only a
# small, side-effect-free expression subset is therefore allowed: column names,
# literals, comparisons, boolean/bitwise logic and arithmetic. No attribute
# access, calls, subscripts, lambdas, comprehensions or ``@`` local variables.

_ALLOWED_FILTER_NODES = (
    _ast.Expression,
    _ast.BoolOp,
    _ast.And,
    _ast.Or,
    _ast.UnaryOp,
    _ast.Not,
    _ast.USub,
    _ast.UAdd,
    _ast.Invert,
    _ast.BinOp,
    _ast.Add,
    _ast.Sub,
    _ast.Mult,
    _ast.Div,
    _ast.FloorDiv,
    _ast.Mod,
    _ast.Pow,
    _ast.BitAnd,
    _ast.BitOr,
    _ast.BitXor,
    _ast.Compare,
    _ast.Eq,
    _ast.NotEq,
    _ast.Lt,
    _ast.LtE,
    _ast.Gt,
    _ast.GtE,
    _ast.In,
    _ast.NotIn,
    _ast.Name,
    _ast.Load,
    _ast.Constant,
    _ast.List,
    _ast.Tuple,
)
_BACKTICK_RE = re.compile(r"`([^`]*)`")


def _filter_error(expr: str, why: str) -> MCPToolError:
    return MCPToolError(
        f"Unsupported filter_expr: '{expr}'",
        why,
        "filter_expr allows column names (backtick-quote names with spaces), literals, "
        "comparisons (== != < <= > >= in, not in), and/or/not, & | ~ and arithmetic. "
        "Function calls, attribute access (e.g. col.str..., col.abs()) and indexing are not allowed",
    )


def _validate_filter_expr(expr: str, columns) -> None:
    """Reject anything outside the safe filter subset before pandas evaluates it."""
    col_names = {str(c) for c in columns}
    placeholders = {}

    def _swap(match):
        name = match.group(1)
        if name not in col_names:
            raise _filter_error(expr, f"Unknown column `{name}`")
        key = f"_bt{len(placeholders)}_"
        placeholders[key] = name
        return key

    rewritten = _BACKTICK_RE.sub(_swap, expr)
    try:
        tree = _ast.parse(rewritten, mode="eval")
    except SyntaxError as exc:
        raise _filter_error(expr, f"Not a valid expression ({exc.msg})") from None

    for node in _ast.walk(tree):
        if not isinstance(node, _ALLOWED_FILTER_NODES):
            raise _filter_error(expr, f"{type(node).__name__} is not allowed")
        if isinstance(node, _ast.Name):
            if node.id in placeholders:
                continue
            if node.id not in col_names and node.id != "index":
                raise _filter_error(
                    expr, f"Unknown column '{node.id}'. Available: {sorted(col_names)}"
                )
        if isinstance(node, _ast.Constant) and not isinstance(
            node.value, (int, float, complex, str, bool, type(None))
        ):
            raise _filter_error(expr, "Only numeric, string, boolean and None literals are allowed")


def _check_date_columns(columns, date_columns) -> None:
    """Raise a cause-specific error when a requested date column is absent."""
    available = [str(c) for c in columns]
    missing = [c for c in date_columns if c not in available]
    if missing:
        raise MCPToolError(
            f"date_columns not found in the CSV: {missing}",
            f"Available columns: {available}",
            "Pass date_columns names exactly as they appear in the CSV header, "
            "or omit date_columns and cast later with transform_dataset(cast_types=...)",
        )


@mcp.tool()
@handle_tool_error
def load_dataset(
    ctx: Context,
    csv_data: str = "",
    file_path: str = "",
    name: str = "dataset",
    date_columns: list[str] | None = None,
) -> str:
    """Load a dataset from inline CSV text or a file path.

    Exactly one of csv_data or file_path must be provided.

    Parameters
    ----------
    csv_data : str
        Inline CSV content as a string.
    file_path : str
        Path to a CSV file on disk. Must resolve (after symlinks) to a location
        under the server's MCP_DATA_ROOT (default: the working directory at start-up).
    name : str
        Human-readable name for the dataset (used in the generated ID).
    date_columns : list[str], optional
        Column names to parse as datetime.

    Returns
    -------
    str
        Markdown summary with dataset_id, shape, column info, and first rows.
    """
    # Validate exactly one source is provided
    has_csv = bool(csv_data.strip()) if csv_data else False
    has_file = bool(file_path.strip()) if file_path else False

    if has_csv and has_file:
        raise MCPToolError(
            "Provide either csv_data or file_path, not both",
            "Both csv_data and file_path were provided",
            "Remove one of the two parameters and try again",
        )
    if not has_csv and not has_file:
        raise MCPToolError(
            "No data source provided",
            "Either csv_data (inline CSV string) or file_path (path to CSV file) is required",
            "Provide exactly one of csv_data or file_path",
        )

    # Parse data
    if has_csv:
        if date_columns:
            _check_date_columns(pd.read_csv(io.StringIO(csv_data), nrows=0).columns, date_columns)
        df = csv_string_to_dataframe(csv_data, date_columns=date_columns)
    else:
        real_path = _resolve_data_path(file_path)
        if not os.path.isfile(real_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        if date_columns:
            _check_date_columns(pd.read_csv(real_path, nrows=0).columns, date_columns)
        parse_dates = date_columns or False
        try:
            df = pd.read_csv(real_path, parse_dates=parse_dates)
        except pd.errors.ParserError as exc:
            raise MCPToolError(
                f"CSV parsing failed: {exc}",
                "The file does not appear to be valid CSV",
                "Check for consistent delimiters, proper quoting, and UTF-8 encoding",
            ) from exc

    # Guard: warn about columns with spaces or special characters
    bad_cols = [c for c in df.columns if " " in str(c) or any(ch in str(c) for ch in "#@!$%^&")]
    if bad_cols:
        logger.warning(
            f"Columns with spaces or special characters: {bad_cols}. "
            "These may cause formula parsing issues. "
            "Use transform_dataset(rename_columns=...) to fix."
        )

    # Register in dataset registry
    datasets = ctx.lifespan_context.datasets
    dataset_id = datasets.register(df, name=name)

    # Build response
    rows, cols = df.shape
    col_info = ", ".join(f"{c} ({df[c].dtype})" for c in df.columns)

    parts = [
        f"**Dataset loaded**: `{dataset_id}`",
        f"**Shape**: {rows} rows x {cols} columns",
        f"**Columns**: {col_info}",
        "",
        dataframe_to_markdown(df, max_rows=10, title="Preview"),
    ]

    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def explore_dataset(
    ctx: Context,
    dataset_id: str,
    include_correlations: bool = False,
    corr_threshold: float = 0.0,
) -> str:
    """Explore a loaded dataset with summary statistics.

    Parameters
    ----------
    dataset_id : str
        ID of a previously loaded dataset (from load_dataset).
    include_correlations : bool
        If True, include correlation matrix for numeric columns.
    corr_threshold : float
        When > 0, identify predictor pairs whose absolute correlation
        exceeds this threshold and list them in a separate section.
        Automatically enables include_correlations internally.

    Returns
    -------
    str
        Markdown summary with shape, dtypes, null counts, statistics
        (including skew and kurtosis), optional correlation matrix, and
        optional highly-correlated pair list.
    """
    datasets = ctx.lifespan_context.datasets
    df = datasets.get(dataset_id)

    # Automatically enable correlations when a threshold is requested
    if corr_threshold > 0:
        include_correlations = True

    summary = summarize_dataframe(df)

    parts = [
        f"## Dataset: `{dataset_id}`",
        f"**Shape**: {summary['shape']['rows']} rows x {summary['shape']['columns']} columns",
        f"**Memory**: {summary['memory_mb']} MB",
        "",
        "### Column Types",
    ]

    # Dtypes table
    dtype_rows = []
    for col in summary["columns"]:
        dtype = summary["dtypes"][col]
        nulls = summary["null_counts"].get(col, 0)
        dtype_rows.append(f"| {col} | {dtype} | {nulls} |")

    parts.append("| Column | Type | Nulls |")
    parts.append("|--------|------|-------|")
    parts.extend(dtype_rows)

    # Numeric summary with skew and kurtosis appended
    if "numeric_summary" in summary:
        parts.append("")
        parts.append("### Numeric Summary")

        num_summary = summary["numeric_summary"]
        stats_df = pd.DataFrame(num_summary)

        # Add skew and kurtosis rows
        numeric_cols_for_stats = list(num_summary.keys())
        if numeric_cols_for_stats:
            skew_vals = df[numeric_cols_for_stats].skew()
            kurt_vals = df[numeric_cols_for_stats].kurtosis()
            skew_row = pd.DataFrame(
                {col: [round(skew_vals[col], 4)] for col in numeric_cols_for_stats},
                index=["skew"],
            )
            kurt_row = pd.DataFrame(
                {col: [round(kurt_vals[col], 4)] for col in numeric_cols_for_stats},
                index=["kurtosis"],
            )
            stats_df = pd.concat([stats_df, skew_row, kurt_row])

        parts.append(
            dataframe_to_markdown(stats_df.reset_index().rename(columns={"index": "stat"}))
        )

    # Guard: detect all-NaN numeric columns
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    valid_numeric = [c for c in numeric_cols if df[c].notna().any()]
    all_nan_cols = [c for c in numeric_cols if not df[c].notna().any()]
    if all_nan_cols:
        parts.append(
            f"\n**Warning**: Columns with all NaN values excluded from summary: {all_nan_cols}"
        )

    # Correlations
    corr = None
    if include_correlations:
        if len(valid_numeric) >= 2:
            corr = df[valid_numeric].corr()
            parts.append("")
            parts.append("### Correlation Matrix")
            parts.append(dataframe_to_markdown(corr.reset_index().rename(columns={"index": ""})))
        else:
            parts.append("")
            parts.append("*Not enough numeric columns for correlation matrix.*")

    # Highly-correlated pairs
    if corr_threshold > 0:
        if corr is not None and len(valid_numeric) >= 2:
            pair_rows = []
            cols = corr.columns.tolist()
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    val = corr.iloc[i, j]
                    if abs(val) > corr_threshold:
                        pair_rows.append(
                            {
                                "column_1": cols[i],
                                "column_2": cols[j],
                                "correlation": round(val, 4),
                            }
                        )

            parts.append("")
            parts.append(f"### Highly Correlated Pairs (|r| > {corr_threshold})")
            if pair_rows:
                pairs_df = pd.DataFrame(pair_rows)
                pairs_df = pairs_df.sort_values(
                    "correlation", key=lambda s: s.abs(), ascending=False
                )
                parts.append(dataframe_to_markdown(pairs_df.reset_index(drop=True)))
            else:
                parts.append(f"*No pairs found with |correlation| > {corr_threshold}.*")

    return "\n".join(parts)


def transform_dataset(
    ctx: Context,
    dataset_id: str,
    rename_columns: dict | None = None,
    drop_columns: list[str] | None = None,
    cast_types: dict | None = None,
    filter_expr: str | None = None,
    drop_na_columns: list[str] | None = None,
    fill_na: dict | None = None,
    sort_by: list[str] | None = None,
    name: str = "transformed",
) -> str:
    """Apply cleaning/transformation to a dataset copy and register the result.

    Transforms are applied in order: rename → drop_columns → cast_types →
    filter → drop_na → fill_na → sort. The original dataset is unchanged.

    This sync function contains the core transform logic. When called through
    the MCP server, elicitation is handled by the async wrapper registered
    as the MCP tool (``_transform_dataset_tool``).

    Parameters
    ----------
    dataset_id : str
        ID of a previously loaded dataset.
    rename_columns : dict, optional
        Mapping of old column names to new, e.g. {"old_name": "new_name"}.
    drop_columns : list[str], optional
        Column names to drop.
    cast_types : dict, optional
        Column type casts, e.g. {"col": "float64"} or {"col": "datetime"}.
        Use "datetime" for date parsing via pd.to_datetime().
    filter_expr : str, optional
        Pandas query string, e.g. "year >= 2020".
    drop_na_columns : list[str], optional
        Drop rows where any of these columns have NaN.
    fill_na : dict, optional
        Fill NaN values. Value can be a scalar, "ffill", or "bfill".
        Example: {"col": 0} or {"col": "ffill"}.
    sort_by : list[str], optional
        Columns to sort by.
    name : str
        Name for the new registered dataset (default "transformed").

    Returns
    -------
    str
        Summary with rows before/after, columns before/after, transforms applied.
    """
    return _transform_dataset_core(
        ctx,
        dataset_id,
        rename_columns,
        drop_columns,
        cast_types,
        filter_expr,
        drop_na_columns,
        fill_na,
        sort_by,
        name,
    )


@mcp.tool(name="transform_dataset")
async def _transform_dataset_tool(
    ctx: Context,
    dataset_id: str,
    rename_columns: dict | None = None,
    drop_columns: list[str] | None = None,
    cast_types: dict | None = None,
    filter_expr: str | None = None,
    drop_na_columns: list[str] | None = None,
    fill_na: dict | None = None,
    sort_by: list[str] | None = None,
    name: str = "transformed",
) -> str:
    """Apply cleaning/transformation to a dataset copy and register the result.

    Transforms are applied in order: rename → drop_columns → cast_types →
    filter → drop_na → fill_na → sort. The original dataset is unchanged.

    For destructive operations (drop_columns, filter_expr, drop_na_columns),
    user confirmation is requested via MCP elicitation if the client supports it.

    Parameters
    ----------
    dataset_id : str
        ID of a previously loaded dataset.
    rename_columns : dict, optional
        Mapping of old column names to new, e.g. {"old_name": "new_name"}.
    drop_columns : list[str], optional
        Column names to drop.
    cast_types : dict, optional
        Column type casts, e.g. {"col": "float64"} or {"col": "datetime"}.
        Use "datetime" for date parsing via pd.to_datetime().
    filter_expr : str, optional
        Pandas query string, e.g. "year >= 2020".
    drop_na_columns : list[str], optional
        Drop rows where any of these columns have NaN.
    fill_na : dict, optional
        Fill NaN values. Value can be a scalar, "ffill", or "bfill".
        Example: {"col": 0} or {"col": "ffill"}.
    sort_by : list[str], optional
        Columns to sort by.
    name : str
        Name for the new registered dataset (default "transformed").

    Returns
    -------
    str
        Summary with rows before/after, columns before/after, transforms applied.
    """
    try:
        datasets = ctx.lifespan_context.datasets
        df = datasets.get(dataset_id)
        rows_before, cols_before = df.shape

        # --- Elicitation for destructive operations ---
        destructive_ops = []
        if drop_columns:
            destructive_ops.append(f"Drop {len(drop_columns)} columns: {drop_columns}")
        if filter_expr:
            destructive_ops.append(f"Filter rows with expression: '{filter_expr}'")
        if drop_na_columns:
            destructive_ops.append(f"Drop rows with NaN in columns: {drop_na_columns}")

        if destructive_ops:
            summary = "; ".join(destructive_ops)
            try:
                from fastmcp.server.context import AcceptedElicitation

                response = await ctx.elicit(
                    message=(
                        f"The following destructive operations will modify dataset "
                        f"'{dataset_id}' ({rows_before} rows x {cols_before} cols):\n"
                        f"{summary}\n\n"
                        f"The original dataset is preserved. A new dataset will be "
                        f"created. Proceed?"
                    ),
                    response_type=bool,
                )
                if not isinstance(response, AcceptedElicitation):
                    return "Operation cancelled by user."
                if not response.data:
                    return "Operation cancelled by user."
            except Exception:
                # Client does not support elicitation — proceed without confirmation
                logger.debug("Elicitation not supported by client; proceeding with transform")

        return _transform_dataset_core(
            ctx,
            dataset_id,
            rename_columns,
            drop_columns,
            cast_types,
            filter_expr,
            drop_na_columns,
            fill_na,
            sort_by,
            name,
        )
    except MCPToolError:
        raise  # preserve formatted errors
    except Exception as e:
        raise MCPToolError(
            str(e),
            "Transform operation failed",
            "Check operation parameters and dataset_id",
        ) from e


@handle_tool_error
def _transform_dataset_core(
    ctx: Context,
    dataset_id: str,
    rename_columns: dict | None,
    drop_columns: list[str] | None,
    cast_types: dict | None,
    filter_expr: str | None,
    drop_na_columns: list[str] | None,
    fill_na: dict | None,
    sort_by: list[str] | None,
    name: str,
) -> str:
    """Core sync implementation of transform_dataset."""
    datasets = ctx.lifespan_context.datasets
    df = datasets.get(dataset_id).copy()
    rows_before, cols_before = df.shape
    transforms_applied = []

    # 1. Rename columns
    if rename_columns:
        missing = [c for c in rename_columns if c not in df.columns]
        if missing:
            raise MCPToolError(
                f"Columns to rename not found: {missing}",
                f"Available columns: {list(df.columns)}",
                "Check the column name spelling",
            )
        df = df.rename(columns=rename_columns)
        transforms_applied.append(f"Renamed {len(rename_columns)} columns")

    # 2. Drop columns
    if drop_columns:
        missing = [c for c in drop_columns if c not in df.columns]
        if missing:
            raise MCPToolError(
                f"Columns to drop not found: {missing}",
                f"Available columns: {list(df.columns)}",
                "Check the column name spelling",
            )
        df = df.drop(columns=drop_columns)
        transforms_applied.append(f"Dropped {len(drop_columns)} columns")

    # 3. Cast types
    if cast_types:
        VALID_DTYPES = {
            "int",
            "int32",
            "int64",
            "float",
            "float32",
            "float64",
            "str",
            "object",
            "bool",
            "boolean",
            "datetime",
            "datetime64",
            "category",
            "string",
        }
        for col, dtype in cast_types.items():
            if col not in df.columns:
                raise MCPToolError(
                    f"Column '{col}' not found for cast_types",
                    f"Available columns: {list(df.columns)}",
                    "Check column names using explore_dataset",
                )
            if dtype.lower() not in VALID_DTYPES:
                raise MCPToolError(
                    f"Invalid dtype '{dtype}' for column '{col}'",
                    f"Valid dtypes: {sorted(VALID_DTYPES)}",
                    "Use standard pandas dtype names like 'float64', 'int64', 'str', 'bool', 'datetime'",
                )
            if dtype.lower() == "datetime":
                df[col] = pd.to_datetime(df[col])
            else:
                df[col] = df[col].astype(dtype)
        transforms_applied.append(f"Cast {len(cast_types)} columns")

    # 4. Filter rows
    if filter_expr:
        before_count = len(df)
        _validate_filter_expr(filter_expr, df.columns)
        df = df.query(filter_expr, engine="python", local_dict={}, global_dict={})
        if len(df) == 0:
            raise MCPToolError(
                f"Filter expression removed all rows: '{filter_expr}'",
                f"All {before_count} rows were filtered out",
                "Check your filter expression. Use explore_dataset to see data values first",
            )
        dropped = before_count - len(df)
        transforms_applied.append(f"Filtered: {dropped} rows removed")

    # 5. Drop NA
    if drop_na_columns:
        missing = [c for c in drop_na_columns if c not in df.columns]
        if missing:
            raise MCPToolError(
                f"drop_na columns not found: {missing}",
                f"Available columns: {list(df.columns)}",
                "Check the column name spelling",
            )
        before_count = len(df)
        df = df.dropna(subset=drop_na_columns)
        dropped = before_count - len(df)
        transforms_applied.append(f"Dropped {dropped} rows with NaN")

    # 6. Fill NA
    if fill_na:
        for col, val in fill_na.items():
            if col not in df.columns:
                raise MCPToolError(
                    f"fill_na column not found: '{col}'",
                    f"Available columns: {list(df.columns)}",
                    "Check the column name spelling",
                )
            if isinstance(val, str) and val == "ffill":
                df[col] = df[col].ffill()
            elif isinstance(val, str) and val == "bfill":
                df[col] = df[col].bfill()
            else:
                df[col] = df[col].fillna(val)
        transforms_applied.append(f"Filled NaN in {len(fill_na)} columns")

    # 7. Sort
    if sort_by:
        missing = [c for c in sort_by if c not in df.columns]
        if missing:
            raise MCPToolError(
                f"sort_by columns not found: {missing}",
                f"Available columns: {list(df.columns)}",
                "Check the column name spelling",
            )
        df = df.sort_values(sort_by).reset_index(drop=True)
        transforms_applied.append(f"Sorted by {sort_by}")

    # Register result
    new_id = datasets.register(df, name=name)
    rows_after, cols_after = df.shape

    parts = [
        f"**Transformed dataset**: `{new_id}`",
        f"**Shape**: {rows_before}→{rows_after} rows, {cols_before}→{cols_after} columns",
        f"**Transforms applied** ({len(transforms_applied)}):",
    ]
    for t in transforms_applied:
        parts.append(f"  - {t}")

    if rows_after == 0:
        parts.append("")
        parts.append("**Warning**: Result has 0 rows. Check filter/drop_na criteria.")

    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def profile_for_modeling(
    ctx: Context,
    dataset_id: str,
    target: str = "",
) -> str:
    """Analyze a dataset and return structured modeling recommendations.

    Use immediately after load_dataset to understand data characteristics
    and get modeling recommendations.

    Detects data type (time_series, panel, cross_sectional), identifies
    date/group/target columns, checks for NaN patterns, and recommends
    models, recipe steps, CV strategy, and formulas.

    Parameters
    ----------
    dataset_id : str
        ID of a previously loaded dataset.
    target : str, optional
        Target/outcome column name. If empty, auto-detected from column
        names or position.

    Returns
    -------
    str
        Structured markdown with Data Profile, Recommendations sections.
    """
    datasets = ctx.lifespan_context.datasets
    df = datasets.get(dataset_id)

    # Guard: empty dataset
    if len(df) == 0:
        raise MCPToolError(
            "Dataset has 0 rows",
            "Cannot profile an empty dataset",
            "Check that your data loaded correctly with explore_dataset",
        )
    if len(df) == 1:
        return (
            "## Data Profile\n\n"
            f"**Shape**: 1 row x {len(df.columns)} columns\n\n"
            "**Warning**: Dataset has only 1 row. Cannot compute meaningful statistics.\n"
            "Load a dataset with at least 10 rows for reliable modeling recommendations."
        )

    rows, cols = df.shape

    # 1. Detect date columns
    date_cols = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            date_cols.append(col)
        elif any(hint in col.lower() for hint in ("date", "time", "timestamp")):
            try:
                pd.to_datetime(df[col].dropna().head(20))
                date_cols.append(col)
            except (ValueError, TypeError):
                pass

    # 2. Detect group columns (low cardinality categoricals)
    group_cols = []
    for col in df.columns:
        if col in date_cols:
            continue
        if _is_text_or_category(df[col]):
            nunique = df[col].nunique()
            if 2 <= nunique <= 20:
                group_cols.append(col)

    # 3. Detect target
    if target:
        if target not in df.columns:
            raise MCPToolError(
                f"Target column '{target}' not found",
                f"Available columns: {list(df.columns)}",
                "Check the column name spelling",
            )
    else:
        # Heuristics: named "y"/"target"/"value", or last numeric column
        for name_hint in ("y", "target", "value"):
            if name_hint in df.columns:
                target = name_hint
                break
        if not target:
            numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
            non_group = [c for c in numeric_cols if c not in group_cols and c not in date_cols]
            if non_group:
                target = non_group[-1]
        if not target:
            raise MCPToolError(
                "Could not auto-detect target column",
                "No column named 'y', 'target', or 'value' found, and no numeric columns available",
                "Specify target explicitly using the target parameter",
            )

    # 4. Classify data type
    if date_cols and group_cols:
        data_type = "panel"
    elif date_cols:
        data_type = "time_series"
    else:
        data_type = "cross_sectional"

    # 5. Identify predictors (exclude target, date, group)
    exclude = set(date_cols + group_cols + [target])
    numeric_predictors = [
        c for c in df.select_dtypes(include=["number"]).columns if c not in exclude
    ]
    categorical_predictors = [
        c for c in df.columns if c not in exclude and _is_text_or_category(df[c])
    ]
    all_predictors = numeric_predictors + categorical_predictors

    # 6. NaN analysis
    nan_info = {}
    total_nans = 0
    for col in df.columns:
        n = int(df[col].isna().sum())
        if n > 0:
            nan_info[col] = n
            total_nans += n

    # Detect trailing NaN pattern in target
    trailing_nans = 0
    if target in df.columns and df[target].isna().any():
        for i in range(len(df) - 1, -1, -1):
            if pd.isna(df[target].iloc[i]):
                trailing_nans += 1
            else:
                break

    # 7. Recommend models
    if data_type == "time_series":
        recommended_models = ["linear_reg", "boost_tree", "arima_reg"]
    elif data_type == "panel":
        recommended_models = ["linear_reg", "boost_tree"]
    else:
        recommended_models = ["linear_reg", "boost_tree", "rand_forest"]

    # 8. Recommend recipe steps
    recommended_steps = []
    if nan_info:
        recommended_steps.append("step_impute_median (for numeric NaN)")
    if categorical_predictors:
        recommended_steps.append("step_dummy (for categoricals)")
    if data_type in ("time_series", "panel"):
        recommended_steps.append("step_lag (lags=[1,7,14])")
        recommended_steps.append("step_rolling (window=7, stats=['mean'])")
    # Check for wide-range numerics
    for col in numeric_predictors[:5]:
        col_std = df[col].std()
        col_mean = abs(df[col].mean())
        if col_mean > 0 and col_std / col_mean > 3:
            recommended_steps.append("step_normalize (wide-range numerics)")
            break

    # 9. Recommend CV
    if data_type in ("time_series", "panel"):
        recommended_cv = "time_series_cv"
    else:
        recommended_cv = "vfold_cv"

    # 10. Suggest formulas
    dot_formula = f"{target} ~ ."
    if len(all_predictors) <= 10:
        explicit_formula = (
            f"{target} ~ {' + '.join(all_predictors)}" if all_predictors else dot_formula
        )
    else:
        top_preds = all_predictors[:8]
        explicit_formula = f"{target} ~ {' + '.join(top_preds)}"

    # Build output
    parts = [
        "## Data Profile",
        "",
        f"**Shape**: {rows} rows x {cols} columns",
        f"**Data type**: {data_type}",
        f"**Target**: `{target}` ({df[target].dtype})",
    ]

    if date_cols:
        parts.append(f"**Date columns**: {', '.join(date_cols)}")
    if group_cols:
        groups_info = ", ".join(f"{c} ({df[c].nunique()} levels)" for c in group_cols)
        parts.append(f"**Group columns**: {groups_info}")

    parts.append(
        f"**Numeric predictors** ({len(numeric_predictors)}): {', '.join(numeric_predictors[:10])}"
    )
    if categorical_predictors:
        parts.append(
            f"**Categorical predictors** ({len(categorical_predictors)}): {', '.join(categorical_predictors[:10])}"
        )

    # NaN section
    if nan_info:
        parts.append("")
        parts.append("### NaN Analysis")
        parts.append(f"**Total NaN values**: {total_nans}")
        for col, count in sorted(nan_info.items(), key=lambda x: -x[1])[:10]:
            pct = count / rows * 100
            parts.append(f"  - `{col}`: {count} ({pct:.1f}%)")
        if trailing_nans > 0:
            parts.append(
                f"**Trailing NaN in target**: {trailing_nans} rows (likely forecast horizon)"
            )

    # Target correlation ranking (numeric predictors only)
    if numeric_predictors and pd.api.types.is_numeric_dtype(df[target]):
        valid_preds = [
            c for c in numeric_predictors if df[c].notna().any() and df[target].notna().any()
        ]
        if valid_preds:
            corr_with_target = df[valid_preds + [target]].corr()[target].drop(labels=[target])
            target_corr_rows = [
                {
                    "predictor": col,
                    "correlation": round(float(corr_with_target[col]), 4),
                    "abs_correlation": round(abs(float(corr_with_target[col])), 4),
                }
                for col in valid_preds
                if not np.isnan(corr_with_target[col])
            ]
            if target_corr_rows:
                target_corr_df = (
                    pd.DataFrame(target_corr_rows)
                    .sort_values("abs_correlation", ascending=False)
                    .reset_index(drop=True)
                )
                parts.append("")
                parts.append(f"### Predictor Correlations with Target (`{target}`)")
                parts.append(dataframe_to_markdown(target_corr_df))

    # Recommendations
    parts.append("")
    parts.append("## Recommendations")
    parts.append("")
    parts.append("### Suggested Formulas")
    parts.append(f"1. `{dot_formula}`")
    parts.append(f"2. `{explicit_formula}`")

    parts.append("")
    parts.append("### Suggested Recipe Steps")
    for step in recommended_steps:
        parts.append(f"- {step}")
    if not recommended_steps:
        parts.append("- No preprocessing needed (clean numeric data)")

    parts.append("")
    parts.append("### Suggested Models")
    for model in recommended_models:
        parts.append(f"- `{model}`")
    if data_type == "panel":
        parts.append("- Consider `fit_nested_workflow` for per-group models")

    parts.append("")
    parts.append(f"### Suggested CV: `{recommended_cv}`")

    return "\n".join(parts)
