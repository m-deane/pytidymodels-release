"""
Visualization tools - generate plots as MCP image content or text summaries.
"""

import base64
import logging
from typing import Literal

import numpy as np
import pandas as pd
from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.serialization import check_plot_edge, image_result
from py_mcp.server import mcp

logger = logging.getLogger("py_mcp.tools.visualization")


def _fig_to_png(fig, width: int = 800, height: int = 500) -> bytes | None:
    """Render a Plotly figure to PNG bytes. Returns None if kaleido is unavailable."""
    try:
        return fig.to_image(format="png", width=width, height=height)
    except Exception:
        logger.debug("Error converting figure to PNG", exc_info=True)
        return None


def _fig_to_base64(fig, width: int = 800, height: int = 500) -> str | None:
    """Try to convert a Plotly figure to base64 PNG. Returns None if kaleido unavailable."""
    try:
        img_bytes = fig.to_image(format="png", width=width, height=height)
        return base64.b64encode(img_bytes).decode("utf-8")
    except Exception:
        logger.debug("Error converting figure to base64 PNG", exc_info=True)
        return None


def _residuals_text_summary(wf_fit, data: pd.DataFrame, metadata: dict) -> str:
    """Generate text summary of residuals when plotting is unavailable."""
    formula = metadata.get("formula", "")
    outcome_col = formula.split("~")[0].strip()

    try:
        preds = wf_fit.predict(data)
    except Exception:
        logger.debug("Error generating residual summary", exc_info=True)
        return "Could not generate residual summary: prediction failed."

    min_len = min(len(data), len(preds))
    truth = data[outcome_col].iloc[-min_len:].reset_index(drop=True)
    pred_vals = preds[".pred"].iloc[-min_len:].reset_index(drop=True)
    residuals = truth - pred_vals

    parts = [
        f"**Residual Statistics** ({len(residuals)} observations)",
        f"- Mean: {residuals.mean():.4f}",
        f"- Std: {residuals.std():.4f}",
        f"- Min: {residuals.min():.4f}",
        f"- Max: {residuals.max():.4f}",
        f"- Median: {residuals.median():.4f}",
        f"- Skew: {residuals.skew():.4f}",
        f"- Kurtosis: {residuals.kurtosis():.4f}",
    ]
    return "\n".join(parts)


def _acf_text_summary(wf_fit, data: pd.DataFrame, metadata: dict, partial: bool = False) -> str:
    """Generate text summary of ACF/PACF values when plotting is unavailable."""
    from statsmodels.tsa.stattools import acf, pacf

    formula = metadata.get("formula", "")
    outcome_col = formula.split("~")[0].strip()

    try:
        preds = wf_fit.predict(data)
    except Exception:
        logger.debug("Error generating ACF/PACF summary", exc_info=True)
        return "Could not generate ACF summary: prediction failed."

    min_len = min(len(data), len(preds))
    truth = data[outcome_col].iloc[-min_len:].reset_index(drop=True)
    pred_vals = preds[".pred"].iloc[-min_len:].reset_index(drop=True)
    residuals = (truth - pred_vals).dropna()

    nlags = min(20, len(residuals) // 2 - 1)
    if nlags < 1:
        return "Insufficient data for ACF/PACF analysis."

    label = "PACF" if partial else "ACF"
    try:
        if partial:
            values = pacf(residuals, nlags=nlags)
        else:
            values = acf(residuals, nlags=nlags)
    except Exception:
        logger.debug("Error computing %s values", label, exc_info=True)
        return f"Could not compute {label} values."

    lines = [f"**{label} Values** (lags 0-{nlags})"]
    for i, v in enumerate(values):
        sig = " *" if abs(v) > 1.96 / np.sqrt(len(residuals)) and i > 0 else ""
        lines.append(f"- Lag {i}: {v:.4f}{sig}")
    lines.append("\n*Asterisks indicate values exceeding the 95% significance threshold.*")
    return "\n".join(lines)


def _chart_facts(plot_type: str, wf_fit) -> str:
    """Alt text + key statistics for the chart as a fenced JSON block ('' if unavailable)."""
    import json

    try:
        from py_visualize import chart_fact_sheet

        outputs, _, _ = wf_fit.extract_outputs()
        sheet = chart_fact_sheet(plot_type, outputs)
    except Exception as exc:  # not every plot type/model has facts; the chart still stands
        logger.debug("chart facts unavailable for %s: %s", plot_type, exc)
        return ""
    return "\n\n#### Chart facts (JSON)\n```json\n" + json.dumps(sheet, indent=2) + "\n```"


def _normalize_residual_column(df: "pd.DataFrame") -> "pd.DataFrame":
    """extract_outputs() names the column ``residuals``; accept either spelling."""
    if "residual" not in df.columns and "residuals" in df.columns:
        return df.rename(columns={"residuals": "residual"})
    return df


def _diagnostics_matplotlib(outputs: "pd.DataFrame", model_id: str) -> bytes | None:
    """Build a 2x2 residual diagnostics figure and return PNG bytes.

    Returns None when matplotlib or scipy is unavailable.
    """
    try:
        import io

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy import stats
    except ImportError:
        logger.debug("matplotlib or scipy not available for diagnostics plot")
        return None

    train_outputs = outputs[outputs["split"] == "train"] if "split" in outputs.columns else outputs
    train_outputs = _normalize_residual_column(train_outputs)
    if "residual" not in train_outputs.columns:
        logger.debug("No 'residual' column in outputs for diagnostics plot")
        return None

    residuals = train_outputs["residual"].dropna()
    if len(residuals) < 4:
        logger.debug("Too few residuals for diagnostics plot")
        return None

    fitted = train_outputs["fitted"].dropna() if "fitted" in train_outputs.columns else None

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle(f"Residual Diagnostics — {model_id}", fontsize=13, fontweight="bold")

    # Top-left: Residuals vs Fitted
    ax_rv = axes[0, 0]
    if fitted is not None and len(fitted) == len(residuals):
        ax_rv.scatter(fitted, residuals, alpha=0.5, s=20, color="steelblue")
        ax_rv.axhline(0, color="red", linestyle="--", linewidth=1)
        ax_rv.set_xlabel("Fitted Values")
    else:
        idx = np.arange(len(residuals))
        ax_rv.scatter(idx, residuals, alpha=0.5, s=20, color="steelblue")
        ax_rv.axhline(0, color="red", linestyle="--", linewidth=1)
        ax_rv.set_xlabel("Index")
    ax_rv.set_ylabel("Residuals")
    ax_rv.set_title("Residuals vs Fitted")

    # Top-right: Residual histogram
    ax_hist = axes[0, 1]
    bins = min(40, max(30, len(residuals) // 10))
    ax_hist.hist(residuals, bins=bins, color="steelblue", edgecolor="white", alpha=0.8)
    ax_hist.set_xlabel("Residual")
    ax_hist.set_ylabel("Count")
    ax_hist.set_title("Residual Histogram")

    # Bottom-left: QQ plot
    ax_qq = axes[1, 0]
    (osm, osr), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
    ax_qq.scatter(osm, osr, alpha=0.5, s=20, color="steelblue")
    line_x = np.array([min(osm), max(osm)])
    ax_qq.plot(line_x, slope * line_x + intercept, color="red", linestyle="--", linewidth=1)
    ax_qq.set_xlabel("Theoretical Quantiles")
    ax_qq.set_ylabel("Sample Quantiles")
    ax_qq.set_title("Normal Q-Q Plot")

    # Bottom-right: Residuals over time / sequential index
    ax_time = axes[1, 1]
    date_col = None
    for col in ("date", "Date", "ds", "time", "index"):
        if col in train_outputs.columns:
            date_col = col
            break

    if date_col is not None:
        date_vals = (
            train_outputs.loc[residuals.index, date_col]
            if residuals.index.isin(train_outputs.index).all()
            else train_outputs[date_col].iloc[: len(residuals)]
        )
        try:
            ax_time.plot(
                pd.to_datetime(date_vals).values,
                residuals.values,
                color="steelblue",
                linewidth=0.8,
                alpha=0.8,
            )
            ax_time.set_xlabel("Date")
        except Exception:
            ax_time.plot(residuals.values, color="steelblue", linewidth=0.8, alpha=0.8)
            ax_time.set_xlabel("Index")
    else:
        ax_time.plot(residuals.values, color="steelblue", linewidth=0.8, alpha=0.8)
        ax_time.set_xlabel("Index")

    ax_time.axhline(0, color="red", linestyle="--", linewidth=1)
    ax_time.set_ylabel("Residuals")
    ax_time.set_title("Residuals Over Time")

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _diagnostics_text_fallback(outputs: "pd.DataFrame", model_id: str) -> str:
    """Return a text-based residual statistics summary when matplotlib is unavailable."""
    train_outputs = outputs[outputs["split"] == "train"] if "split" in outputs.columns else outputs
    train_outputs = _normalize_residual_column(train_outputs)
    if "residual" not in train_outputs.columns:
        return "No 'residual' column found in model outputs."

    residuals = train_outputs["residual"].dropna()
    if len(residuals) == 0:
        return "No residuals available for diagnostics."

    try:
        from scipy.stats import kurtosis, skew

        skew_val = skew(residuals)
        kurt_val = kurtosis(residuals)
    except ImportError:
        skew_val = float(residuals.skew())
        kurt_val = float(residuals.kurtosis())

    parts = [
        f"**Residual Diagnostics — {model_id}**",
        f"*(matplotlib/scipy not available; text summary shown)*",
        "",
        f"- **N observations**: {len(residuals)}",
        f"- **Mean**: {residuals.mean():.6f}",
        f"- **Std**: {residuals.std():.6f}",
        f"- **Min**: {residuals.min():.6f}",
        f"- **Max**: {residuals.max():.6f}",
        f"- **Skewness**: {skew_val:.4f}",
        f"- **Kurtosis**: {kurt_val:.4f}",
    ]
    return "\n".join(parts)


@mcp.tool(output_schema=None)
@handle_tool_error
def get_plot(
    ctx: Context,
    model_id: str,
    plot_type: Literal[
        "residuals", "forecast", "acf", "pacf", "comparison", "diagnostics"
    ] = "residuals",
    dataset_id: str = "",
    width: int = 800,
    height: int = 500,
) -> str | list:
    """Generate a diagnostic plot for a fitted model.

    Returns a short text part plus an MCP image content block (PNG) when a
    plot can be rendered (Plotly needs kaleido; "diagnostics" needs matplotlib
    and scipy), or a text-based statistical summary as fallback.

    Parameters
    ----------
    model_id : str
        ID of a fitted model from build_and_fit_workflow.
    plot_type : str
        Type of plot to generate:
        - "residuals": Residual diagnostic plots (histogram, QQ, fitted, time)
        - "forecast": Time series forecast plot with actuals
        - "acf": Autocorrelation function of residuals
        - "pacf": Partial autocorrelation function of residuals
        - "comparison": Model comparison (requires extract_outputs first)
        - "diagnostics": 2x2 matplotlib residual diagnostics panel
          (residuals vs fitted, histogram, QQ plot, residuals over time)
    dataset_id : str, optional
        ID of a dataset for plots that need data (forecast, acf, pacf).
        If empty, uses the training dataset from model metadata.
    width : int
        Plot width in pixels (default 800).
    height : int
        Plot height in pixels (default 500).

    Returns
    -------
    str
        Base64-encoded PNG image or text summary of the plot data.
    """
    check_plot_edge(width, "width")
    check_plot_edge(height, "height")
    valid_types = {"residuals", "forecast", "acf", "pacf", "comparison", "diagnostics"}
    if plot_type not in valid_types:
        raise MCPToolError(
            f"Invalid plot_type '{plot_type}'",
            f"Valid plot types: {', '.join(sorted(valid_types))}",
            "Use 'residuals' for diagnostics, 'forecast' for time series, 'acf'/'pacf' for autocorrelation",
        )

    wf_fit = ctx.lifespan_context.models.get(model_id)
    metadata = ctx.lifespan_context.models.get_metadata(model_id)

    # Get data if needed
    data = None
    if dataset_id:
        data = ctx.lifespan_context.datasets.get(dataset_id)
    elif metadata.get("dataset_id"):
        try:
            data = ctx.lifespan_context.datasets.get(metadata["dataset_id"])
        except KeyError:
            pass

    fig = None

    if plot_type == "residuals":
        try:
            from py_visualize.residuals import plot_residuals

            fig = plot_residuals(wf_fit, plot_type="hist")
        except Exception as exc:
            logger.debug(f"plot_residuals failed: {exc}")

    elif plot_type == "forecast":
        if data is None:
            raise MCPToolError(
                "Forecast plot requires data",
                "No dataset_id was provided and the training dataset is not available",
                "Provide a dataset_id parameter. Use list_registered_datasets to see available dataset IDs",
            )
        try:
            from py_visualize.forecast import plot_forecast

            fig = plot_forecast(wf_fit)
        except Exception as exc:
            logger.debug(f"plot_forecast failed: {exc}")

    elif plot_type == "acf":
        if data is None:
            raise MCPToolError(
                "ACF plot requires data",
                "No dataset_id was provided and the training dataset is not available",
                "Provide a dataset_id parameter. Use list_registered_datasets to see available dataset IDs",
            )
        try:
            from py_visualize.residuals import plot_acf

            outputs, _, _ = wf_fit.extract_outputs()
            if "residual" in outputs.columns:
                residuals = outputs["residual"].dropna()
            else:
                formula = metadata.get("formula", "")
                outcome_col = formula.split("~")[0].strip()
                preds = wf_fit.predict(data)
                min_len = min(len(data), len(preds))
                truth = data[outcome_col].iloc[-min_len:].reset_index(drop=True)
                pred_vals = preds[".pred"].iloc[-min_len:].reset_index(drop=True)
                residuals = (truth - pred_vals).dropna()
            fig = plot_acf(residuals)
        except Exception as exc:
            logger.debug(f"plot_acf failed: {exc}")

    elif plot_type == "pacf":
        if data is None:
            raise MCPToolError(
                "PACF plot requires data",
                "No dataset_id was provided and the training dataset is not available",
                "Provide a dataset_id parameter. Use list_registered_datasets to see available dataset IDs",
            )
        try:
            from py_visualize.residuals import plot_pacf

            outputs, _, _ = wf_fit.extract_outputs()
            if "residual" in outputs.columns:
                residuals = outputs["residual"].dropna()
            else:
                formula = metadata.get("formula", "")
                outcome_col = formula.split("~")[0].strip()
                preds = wf_fit.predict(data)
                min_len = min(len(data), len(preds))
                truth = data[outcome_col].iloc[-min_len:].reset_index(drop=True)
                pred_vals = preds[".pred"].iloc[-min_len:].reset_index(drop=True)
                residuals = (truth - pred_vals).dropna()
            fig = plot_pacf(residuals)
        except Exception as exc:
            logger.debug(f"plot_pacf failed: {exc}")

    elif plot_type == "comparison":
        try:
            _, _, stats = wf_fit.extract_outputs()
            from py_visualize.comparison import plot_model_comparison

            fig = plot_model_comparison([stats])
        except Exception as exc:
            logger.debug(f"plot_model_comparison failed: {exc}")

    elif plot_type == "diagnostics":
        # matplotlib-based 2x2 panel — handled separately below (not a Plotly fig)
        try:
            outputs, _, _ = wf_fit.extract_outputs()
        except Exception as exc:
            raise MCPToolError(
                "extract_outputs() failed for diagnostics plot",
                str(exc),
                "The model may not support output extraction. Try predict() instead",
            ) from exc

        png = _diagnostics_matplotlib(outputs, model_id)
        if png is not None:
            parts = [
                "### Diagnostics Plot",
                f"**Model**: `{model_id}`",
                "",
                "Residual diagnostics panel attached as an image.",
            ]
            return image_result("\n".join(parts) + _chart_facts("diagnostics", wf_fit), png)

        # Matplotlib unavailable — text fallback
        parts = [
            "### Diagnostics Summary",
            f"**Model**: `{model_id}`",
            "",
            _diagnostics_text_fallback(outputs, model_id),
        ]
        return "\n".join(parts) + _chart_facts("diagnostics", wf_fit)

    # Try to render as PNG
    if fig is not None:
        png = _fig_to_png(fig, width=width, height=height)
        if png is not None:
            parts = [
                f"### {plot_type.title()} Plot",
                f"**Model**: `{model_id}`",
                "",
                f"{plot_type.title()} plot attached as an image.",
            ]
            return image_result("\n".join(parts) + _chart_facts(plot_type, wf_fit), png)

    # Fallback to text summary
    parts = [
        f"### {plot_type.title()} Summary",
        f"**Model**: `{model_id}`",
        "",
    ]

    if plot_type == "residuals" and data is not None:
        parts.append(_residuals_text_summary(wf_fit, data, metadata))
    elif plot_type in ("acf", "pacf") and data is not None:
        parts.append(_acf_text_summary(wf_fit, data, metadata, partial=(plot_type == "pacf")))
    elif plot_type == "forecast":
        parts.append("Install kaleido (`pip install kaleido`) to render forecast plots as images.")
        parts.append("Alternatively, use extract_outputs to view the forecast data directly.")
    elif plot_type == "comparison":
        parts.append(
            "Install kaleido (`pip install kaleido`) to render comparison plots as images."
        )
        parts.append("Alternatively, use extract_outputs or evaluate to view metrics directly.")
    else:
        if fig is not None:
            parts.append("Plot generated but kaleido is not installed for PNG rendering.")
            parts.append("Install with: `pip install kaleido`")
        else:
            parts.append("Could not generate plot. Check that the model and data are compatible.")
            if data is None:
                parts.append("Provide a dataset_id for plots that require data.")

    return "\n".join(parts) + _chart_facts(plot_type, wf_fit)
