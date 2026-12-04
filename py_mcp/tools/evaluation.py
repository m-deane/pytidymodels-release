"""
Advanced evaluation tools - conformal intervals, what-if analysis, forecast comparison, result export.
"""

import logging
from typing import Literal

import numpy as np
import pandas as pd
from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.serialization import check_max_rows, dataframe_to_markdown
from py_mcp.server import mcp

logger = logging.getLogger("py_mcp.tools.evaluation")


@mcp.tool()
@handle_tool_error
def export_results(
    ctx: Context,
    model_id: str,
    content: Literal["outputs", "coefficients", "stats", "forecast"] = "outputs",
    output_format: Literal["csv", "markdown"] = "csv",
    max_rows: int = 500,
    format: str = "",  # noqa: A002 — backward-compatible alias for output_format
) -> str:
    """Export model outputs, coefficients, stats, or forecasts as CSV or markdown.

    Useful for passing model results downstream to other tools or for
    the LLM to analyze in detail.

    Parameters
    ----------
    model_id : str
        ID of a fitted model from build_and_fit_workflow.
    content : str
        What to export: "outputs", "coefficients", "stats", or "forecast".
    output_format : str
        Output format: "csv" or "markdown".
    max_rows : int
        Maximum rows to include (default 500). Prevents huge outputs.
    format : str
        Deprecated alias for output_format. Use output_format instead.

    Returns
    -------
    str
        The exported data in the requested format.
    """
    check_max_rows(max_rows)
    # Resolve backward-compatible 'format' alias
    if format:
        output_format = format  # type: ignore[assignment]

    valid_contents = {"outputs", "coefficients", "stats", "forecast"}
    if content not in valid_contents:
        raise MCPToolError(
            f"Invalid content '{content}'",
            f"Must be one of: {', '.join(sorted(valid_contents))}",
            "Use 'outputs' for observation-level data, 'coefficients' for model parameters, "
            "'stats' for summary metrics, or 'forecast' for future predictions",
        )

    valid_formats = {"csv", "markdown"}
    if output_format not in valid_formats:
        raise MCPToolError(
            f"Invalid format '{output_format}'",
            f"Must be one of: {', '.join(sorted(valid_formats))}",
        )

    wf_fit = ctx.lifespan_context.models.get(model_id)

    if content == "forecast":
        if not hasattr(wf_fit, "forecast"):
            raise MCPToolError(
                "This model does not support forecast()",
                "forecast() is only available for time series WorkflowFit objects",
                "Use content='outputs' instead, or fit a time series model",
            )
        try:
            df = wf_fit.forecast(horizon=30)
        except Exception as exc:
            raise MCPToolError(
                "Forecast generation failed",
                str(exc),
                "Ensure the model is a fitted time series workflow",
            ) from exc
    else:
        # Extract outputs (use cache if available)
        cached = ctx.lifespan_context.results.get(model_id)
        if cached is not None:
            outputs, coefficients, stats = cached
        else:
            try:
                outputs, coefficients, stats = wf_fit.extract_outputs()
            except Exception as exc:
                raise MCPToolError(
                    "extract_outputs() failed",
                    str(exc),
                    "The model may not support output extraction",
                ) from exc
            ctx.lifespan_context.results.store(model_id, outputs, coefficients, stats)

        content_map = {
            "outputs": outputs,
            "coefficients": coefficients,
            "stats": stats,
        }
        df = content_map[content]

    if df is None or len(df) == 0:
        return f"No {content} data available for model `{model_id}`."

    # Truncate to max_rows
    truncated = len(df) > max_rows
    export_df = df.head(max_rows) if truncated else df

    if output_format == "csv":
        result = export_df.to_csv(index=False)
        if truncated:
            result += f"\n# Showing {max_rows} of {len(df)} rows"
        return result
    else:
        return dataframe_to_markdown(df, max_rows=max_rows, title=f"Export: {content}")


@mcp.tool()
@handle_tool_error
def compute_conformal_intervals(
    ctx: Context,
    model_id: str,
    dataset_id: str,
    alpha: float = 0.05,
    method: Literal["auto", "split", "cv+", "jackknife+", "enbpi"] = "auto",
) -> str:
    """Generate prediction intervals using conformal prediction.

    Use to add prediction intervals to a fitted model. For comparing
    interval quality across all methods at once, use compare_conformal_methods.

    Conformal prediction provides distribution-free coverage guarantees.
    Returns predictions with lower and upper bounds at the specified
    confidence level.

    Parameters
    ----------
    model_id : str
        ID of a fitted model from build_and_fit_workflow.
    dataset_id : str
        ID of a dataset to generate intervals for.
    alpha : float
        Significance level (default 0.05 for 95% intervals).
        Must be between 0 and 1.
    method : str
        Conformal method: "auto", "split", "cv+", "jackknife+", or "enbpi".
        "auto" selects the best method based on model type.

    Returns
    -------
    str
        Markdown table with predictions and confidence intervals,
        plus coverage statistics.
    """
    if not 0 < alpha < 1:
        raise MCPToolError(
            f"Invalid alpha={alpha}",
            "alpha must be between 0 and 1 (exclusive)",
            "Common values: 0.05 (95% CI), 0.10 (90% CI), 0.01 (99% CI)",
        )

    valid_methods = {"auto", "split", "cv+", "jackknife+", "enbpi"}
    if method not in valid_methods:
        raise MCPToolError(
            f"Invalid method '{method}'",
            f"Must be one of: {', '.join(sorted(valid_methods))}",
            "Use 'auto' to let the system choose the best method",
        )

    wf_fit = ctx.lifespan_context.models.get(model_id)
    data = ctx.lifespan_context.datasets.get(dataset_id)

    if not hasattr(wf_fit, "conformal_predict"):
        raise MCPToolError(
            "This model does not support conformal prediction",
            "conformal_predict() is available on WorkflowFit objects",
            "Ensure the model was built with build_and_fit_workflow",
        )

    try:
        preds = wf_fit.conformal_predict(data, alpha=alpha, method=method)
    except Exception as exc:
        raise MCPToolError(
            "Conformal prediction failed",
            str(exc),
            "Try method='split' if 'auto' fails, or check that the model supports conformal intervals",
        ) from exc

    # Build result DataFrame
    result = pd.DataFrame()
    if ".pred" in preds.columns:
        result[".pred"] = preds[".pred"]
    if ".pred_lower" in preds.columns:
        result[".pred_lower"] = preds[".pred_lower"]
    if ".pred_upper" in preds.columns:
        result[".pred_upper"] = preds[".pred_upper"]

    # Compute interval width statistics
    stats_parts = []
    if ".pred_lower" in result.columns and ".pred_upper" in result.columns:
        widths = result[".pred_upper"] - result[".pred_lower"]
        stats_parts.extend(
            [
                f"**Mean interval width**: {widths.mean():.4f}",
                f"**Median interval width**: {widths.median():.4f}",
                f"**Min / Max width**: {widths.min():.4f} / {widths.max():.4f}",
            ]
        )

    # Check empirical coverage if outcome is available
    metadata = ctx.lifespan_context.models.get_metadata(model_id)
    formula = metadata.get("formula", "")
    outcome_col = formula.split("~")[0].strip()

    if outcome_col in data.columns and ".pred_lower" in result.columns:
        truth = data[outcome_col].values
        lower = result[".pred_lower"].values
        upper = result[".pred_upper"].values
        # Align lengths when recipe drops rows (e.g., step_lag/step_naomit).
        # M-4 (ultra review 2026-06-10): rows are dropped from the HEAD of
        # the data, so surviving predictions correspond to the LAST rows --
        # truth must be tail-aligned, otherwise the reported empirical
        # coverage is computed on mismatched (truth, interval) pairs.
        min_len = min(len(truth), len(lower), len(upper))
        truth = truth[-min_len:]
        lower = lower[-min_len:]
        upper = upper[-min_len:]
        covered = np.sum((truth >= lower) & (truth <= upper))
        coverage = covered / len(truth) * 100
        stats_parts.append(
            f"**Empirical coverage**: {coverage:.1f}% (target: {(1 - alpha) * 100:.0f}%)"
        )

    confidence_pct = (1 - alpha) * 100
    parts = [
        f"### Conformal Prediction Intervals",
        f"**Model**: `{model_id}`",
        f"**Dataset**: `{dataset_id}`",
        f"**Method**: {method} | **Confidence**: {confidence_pct:.0f}%",
        f"**Rows**: {len(result)}",
    ]
    if stats_parts:
        parts.append("")
        parts.extend(stats_parts)

    parts.append("")
    parts.append(dataframe_to_markdown(result, max_rows=50, title="Intervals"))
    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def what_if_predict(
    ctx: Context,
    model_id: str,
    dataset_id: str,
    feature_changes: dict,
    row_indices: list[int] | None = None,
) -> str:
    """What-if analysis: predict with modified feature values.

    Modifies specified features in the dataset and compares predictions
    against the original values. Useful for understanding how changing
    inputs affects model predictions.

    Parameters
    ----------
    model_id : str
        ID of a fitted model from build_and_fit_workflow.
    dataset_id : str
        ID of a dataset to use as the baseline.
    feature_changes : dict
        Feature modifications to apply, e.g. {"temperature": 25.0, "price": 9.99}.
        Each key is a column name, each value is the new value to set.
    row_indices : list[int], optional
        Specific row indices to modify. If None, all rows are modified.

    Returns
    -------
    str
        Side-by-side comparison of original vs modified predictions
        with change summary statistics.
    """
    if not feature_changes:
        raise MCPToolError(
            "No feature changes specified",
            "feature_changes must be a non-empty dict",
            'Example: {"temperature": 25.0, "price": 9.99}',
        )

    wf_fit = ctx.lifespan_context.models.get(model_id)
    data = ctx.lifespan_context.datasets.get(dataset_id)

    # Validate feature names exist
    missing = [col for col in feature_changes if col not in data.columns]
    if missing:
        raise MCPToolError(
            f"Features not found in dataset: {missing}",
            f"Available columns: {list(data.columns)}",
            "Check feature names match the dataset columns",
        )

    # Validate row indices
    if row_indices is not None:
        max_idx = len(data) - 1
        invalid = [i for i in row_indices if i < 0 or i > max_idx]
        if invalid:
            raise MCPToolError(
                f"Invalid row indices: {invalid}",
                f"Dataset has {len(data)} rows (valid indices: 0 to {max_idx})",
                "Ensure all row_indices are within the valid range",
            )

    # Get original predictions
    try:
        orig_preds = wf_fit.predict(data)
    except Exception as exc:
        raise MCPToolError(
            "Original prediction failed",
            str(exc),
            "Check that the data is compatible with the model",
        ) from exc

    # Create modified data
    modified = data.copy()
    if row_indices is not None:
        for col, val in feature_changes.items():
            modified.loc[modified.index[row_indices], col] = val
    else:
        for col, val in feature_changes.items():
            modified[col] = val

    # Get modified predictions
    try:
        mod_preds = wf_fit.predict(modified)
    except Exception as exc:
        raise MCPToolError(
            "Modified prediction failed",
            str(exc),
            "Check that the modified feature values are compatible with the model",
        ) from exc

    # Align predictions
    min_len = min(len(orig_preds), len(mod_preds))
    orig_vals = orig_preds[".pred"].iloc[:min_len].reset_index(drop=True)
    mod_vals = mod_preds[".pred"].iloc[:min_len].reset_index(drop=True)

    # Build comparison DataFrame
    comparison = pd.DataFrame(
        {
            "original_pred": orig_vals,
            "modified_pred": mod_vals,
            "change": mod_vals - orig_vals,
            "pct_change": ((mod_vals - orig_vals) / orig_vals.abs().replace(0, np.nan) * 100),
        }
    )

    if row_indices is not None:
        # Only show the modified rows in the comparison
        valid_indices = [i for i in row_indices if i < min_len]
        comparison = comparison.iloc[valid_indices].copy()

    # Summary stats
    changes = comparison["change"]
    parts = [
        f"### What-If Analysis",
        f"**Model**: `{model_id}`",
        f"**Dataset**: `{dataset_id}`",
        f"**Feature changes**: {feature_changes}",
        f"**Rows modified**: {len(comparison)}",
        "",
        f"**Mean prediction change**: {changes.mean():.4f}",
        f"**Median prediction change**: {changes.median():.4f}",
        f"**Min / Max change**: {changes.min():.4f} / {changes.max():.4f}",
        f"**Std of change**: {changes.std():.4f}",
        "",
        dataframe_to_markdown(comparison, max_rows=50, title="Comparison"),
    ]
    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def compare_forecasts(
    ctx: Context,
    model_ids: list[str],
    horizon: int = 30,
    include_summary_stats: bool = True,
) -> str:
    """Compare forecasts side-by-side across multiple fitted time series models.

    Generates forecasts from each model and presents them in a unified
    comparison table with optional summary statistics per model.

    Parameters
    ----------
    model_ids : list[str]
        List of fitted model IDs (at least 2) from build_and_fit_workflow.
    horizon : int
        Number of steps to forecast ahead (default 30).
    include_summary_stats : bool
        Whether to include mean/std/min/max of forecast values per model
        (default True).

    Returns
    -------
    str
        Markdown with per-model forecast summaries and a side-by-side
        comparison table.
    """
    if len(model_ids) < 2:
        raise MCPToolError(
            "Need at least 2 model IDs for comparison",
            f"Got {len(model_ids)} model ID(s)",
            "Provide a list of 2 or more fitted model IDs",
        )

    forecasts: dict[str, pd.DataFrame] = {}
    warnings: list[str] = []

    for mid in model_ids:
        wf_fit = ctx.lifespan_context.models.get(mid)

        if not hasattr(wf_fit, "forecast"):
            warnings.append(f"- `{mid}`: skipped (does not support forecast())")
            continue

        try:
            fc = wf_fit.forecast(horizon=horizon)
            forecasts[mid] = fc
        except Exception as exc:
            warnings.append(f"- `{mid}`: forecast failed ({exc})")

    if not forecasts:
        raise MCPToolError(
            "No models produced forecasts",
            "None of the provided models support forecast() or all failed",
            "Ensure you pass fitted time series models "
            "(e.g., arima_reg, prophet_reg, exp_smoothing)",
        )

    # --- Build per-model summary table ---
    summary_rows = []
    for mid, fc in forecasts.items():
        pred_col = ".pred" if ".pred" in fc.columns else None
        if pred_col is None:
            continue
        vals = fc[pred_col].dropna()
        row = {
            "model": mid,
            "mean": vals.mean(),
            "std": vals.std(),
            "min": vals.min(),
            "max": vals.max(),
            "rows": len(fc),
        }
        if "date" in fc.columns and not fc["date"].isna().all():
            row["start_date"] = fc["date"].min()
            row["end_date"] = fc["date"].max()
        summary_rows.append(row)

    # --- Build side-by-side comparison DataFrame ---
    # Forecasts are aligned on their actual `date` column (as documented by
    # WorkflowFit.forecast(), not on ordinal step number. Two models with
    # different last-observed training dates (or upstream recipes that drop
    # different numbers of warm-up rows) produce forecasts for entirely
    # different calendar periods; aligning by step alone would silently pair
    # up unrelated periods in the same row. See CLAUDE.md forecast() contract.
    date_mismatch_warning = None
    has_dates = all("date" in fc.columns for fc in forecasts.values()) and bool(forecasts)

    if has_dates:
        comparison = None
        for mid, fc in forecasts.items():
            pred_col = ".pred" if ".pred" in fc.columns else None
            if pred_col is None:
                continue
            # reset_index: forecast() output commonly carries a DatetimeIndex
            # ALSO named "date" alongside the "date" column itself (e.g. the
            # statsmodels-backed engines) -- left as-is, that makes "date"
            # ambiguous as both an index level and a column label for the
            # merge/sort_values calls below.
            model_df = (
                fc[["date", pred_col]]
                .reset_index(drop=True)
                .iloc[:horizon]
                .rename(columns={pred_col: mid})
            )
            comparison = (
                model_df
                if comparison is None
                else comparison.merge(model_df, on="date", how="outer")
            )

        if comparison is not None:
            comparison = comparison.sort_values("date").reset_index(drop=True)
            if pd.api.types.is_datetime64_any_dtype(comparison["date"]):
                comparison["date"] = comparison["date"].dt.strftime("%Y-%m-%d")

            model_cols = [c for c in comparison.columns if c != "date"]
            if model_cols and comparison[model_cols].isna().any().any():
                ranges = "; ".join(
                    f"`{mid}` {fc['date'].min()} to {fc['date'].max()}"
                    for mid, fc in forecasts.items()
                    if "date" in fc.columns and not fc["date"].isna().all()
                )
                date_mismatch_warning = (
                    "**Warning: forecast calendar periods do not fully align across "
                    f"models** ({ranges}). Rows are aligned by actual forecast `date`, "
                    "not step number — a blank cell means that model produced no "
                    "forecast for that calendar date. Do not assume same-row values "
                    "across models refer to the same forecast period without checking "
                    "the `date` column."
                )
        else:
            comparison = pd.DataFrame({"date": []})
    else:
        # At least one model's forecast() output has no `date` column, so
        # calendar alignment can't be verified — fall back to step-based
        # rows but warn explicitly rather than silently implying alignment.
        comparison = pd.DataFrame({"step": range(1, horizon + 1)})
        for mid, fc in forecasts.items():
            pred_col = ".pred" if ".pred" in fc.columns else None
            if pred_col is None:
                continue
            vals = fc[pred_col].reset_index(drop=True)
            comparison[mid] = vals.iloc[:horizon] if len(vals) >= horizon else vals
        date_mismatch_warning = (
            "**Warning: one or more models' forecast() output has no `date` "
            "column** — rows below are aligned purely by step number (1..N) "
            "and are NOT verified to refer to the same calendar period across "
            "models."
        )

    # --- Assemble markdown ---
    parts = [
        "### Forecast Comparison",
        f"**Models**: {len(forecasts)} of {len(model_ids)} produced forecasts",
        f"**Horizon**: {horizon} steps",
    ]

    if date_mismatch_warning:
        parts.append("")
        parts.append(date_mismatch_warning)

    if warnings:
        parts.append("")
        parts.append("**Notes:**")
        parts.extend(warnings)

    if include_summary_stats and summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        for col in ["mean", "std", "min", "max"]:
            if col in summary_df.columns:
                summary_df[col] = summary_df[col].map(lambda x: f"{x:.4f}")
        parts.append("")
        parts.append(dataframe_to_markdown(summary_df, max_rows=50, title="Summary Statistics"))

    parts.append("")
    parts.append(dataframe_to_markdown(comparison, max_rows=60, title="Side-by-Side Forecasts"))

    return "\n".join(parts)
