"""
Model interpretation tools - SHAP explanations.
"""

import json
import logging

import numpy as np
import pandas as pd
from fastmcp import Context

from py_interpret import partial_effects
from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.serialization import check_max_rows, dataframe_to_markdown, image_result
from py_mcp.server import mcp

logger = logging.getLogger("py_mcp.tools.interpretation")


@mcp.tool(output_schema=None)
@handle_tool_error
def explain_with_shap(
    ctx: Context,
    model_id: str,
    dataset_id: str = "",
    top_n: int = 10,
    method: str = "auto",
    plot: bool = False,
) -> str | list:
    """Explain model predictions using SHAP values.

    Use to understand feature importance for a fitted model. Works best
    with tree-based and linear models.

    Computes SHAP (SHapley Additive exPlanations) values to show how
    each feature contributes to individual predictions. Returns the
    top N most important features ranked by mean absolute SHAP value.

    Requires the optional 'shap' package (pip install shap).

    Note: SHAP additivity checking is disabled (check_additivity=False)
    to avoid false-positive errors from floating-point precision
    mismatches. This means SHAP values may not sum exactly to the
    difference between the prediction and the base value.

    Parameters
    ----------
    model_id : str
        ID of a fitted model from build_and_fit_workflow.
    dataset_id : str, optional
        ID of a dataset to explain. If empty, uses the training dataset.
    top_n : int
        Number of top features to show (default 10).
    method : str
        SHAP explainer method: "auto" (default), "tree", "linear", or "kernel".
        "auto" selects the best method based on model type.
    plot : bool
        If True, attach a SHAP feature-importance bar chart as an MCP image
        content block (PNG, rendered with matplotlib).

    Returns
    -------
    str or list
        Markdown table of top feature importances with SHAP statistics, followed
        by a ``json`` fenced fact sheet (rank, mean |SHAP|, share of total,
        effect direction, additivity check). With
        ``plot=True`` a list of a short text part plus an image content block.
    """
    # Check shap is available
    try:
        import shap  # noqa: F401
    except ImportError:
        raise MCPToolError(
            "SHAP package not installed",
            "SHAP is an optional dependency for model interpretability",
            "Install with: pip install shap>=0.43.0",
        )

    wf_fit = ctx.lifespan_context.models.get(model_id)
    metadata = ctx.lifespan_context.models.get_metadata(model_id)

    # Get data
    if dataset_id:
        data = ctx.lifespan_context.datasets.get(dataset_id)
    elif metadata.get("dataset_id"):
        try:
            data = ctx.lifespan_context.datasets.get(metadata["dataset_id"])
        except KeyError:
            raise MCPToolError(
                "No dataset available for SHAP explanation",
                "The training dataset is no longer in the registry",
                "Provide a dataset_id explicitly",
            )
    else:
        raise MCPToolError(
            "No dataset provided for SHAP explanation",
            "No dataset_id was provided and no training dataset is available in model metadata",
            "Provide a dataset_id parameter. Use list_registered_datasets to see available dataset IDs",
        )

    # Check the fitted object supports explain()
    if not hasattr(wf_fit, "explain"):
        raise MCPToolError(
            "This model does not support SHAP explanations",
            "explain() is available on WorkflowFit objects",
            "Ensure the model was built with build_and_fit_workflow",
        )

    # Validate method parameter
    valid_methods = {"auto", "tree", "linear", "kernel"}
    if method not in valid_methods:
        raise MCPToolError(
            f"Invalid SHAP method '{method}'",
            f"Must be one of: {', '.join(sorted(valid_methods))}",
            "Use 'auto' to let the system choose based on model type",
        )

    # Compute SHAP values (additivity check disabled to avoid floating-point
    # precision false positives; see docstring for details)
    try:
        shap_df = wf_fit.explain(data, method=method, check_additivity=False)
    except ImportError as exc:
        raise MCPToolError(
            "SHAP computation failed due to missing dependency",
            str(exc),
            "Install with: pip install shap>=0.43.0",
        ) from exc
    except Exception as exc:
        raise MCPToolError(
            "SHAP computation failed",
            str(exc),
            "Try a different model type or check that the data is compatible. "
            "Tree-based models (boost_tree, rand_forest) have the best SHAP support",
        ) from exc

    # Aggregate: mean |SHAP| per feature
    if "abs_shap" in shap_df.columns:
        importance = (
            shap_df.groupby("variable")["abs_shap"]
            .agg(["mean", "std", "max"])
            .sort_values("mean", ascending=False)
            .head(top_n)
            .reset_index()
        )
        importance.columns = ["feature", "mean_abs_shap", "std_abs_shap", "max_abs_shap"]
    elif "shap_value" in shap_df.columns:
        importance = (
            shap_df.groupby("variable")["shap_value"]
            .agg(lambda x: np.abs(x).mean())
            .sort_values(ascending=False)
            .head(top_n)
            .reset_index()
        )
        importance.columns = ["feature", "mean_abs_shap"]
    else:
        raise MCPToolError(
            "Unexpected SHAP output format",
            f"Columns: {list(shap_df.columns)}",
            "The SHAP engine returned an unexpected DataFrame structure",
        )

    # Add rank
    importance.insert(0, "rank", range(1, len(importance) + 1))

    # Base value info
    base_value = None
    if "base_value" in shap_df.columns:
        base_value = shap_df["base_value"].iloc[0]

    parts = [
        f"### SHAP Feature Importance",
        f"**Model**: `{model_id}`",
        f"**Method**: {method}",
        f"**Features analyzed**: {shap_df['variable'].nunique()}",
        f"**Observations explained**: {shap_df['observation_id'].nunique() if 'observation_id' in shap_df.columns else len(data)}",
    ]
    if base_value is not None:
        parts.append(f"**Base value** (average prediction): {base_value:.4f}")
    parts.append(
        "*Note: SHAP additivity check is disabled to avoid floating-point precision errors.*"
    )

    parts.append("")
    parts.append(dataframe_to_markdown(importance, title=f"Top {top_n} Features by Mean |SHAP|"))

    # Structured fact sheet: the same numbers as the table plus share of total,
    # effect direction and an additivity check, so agents cite values exactly
    # instead of parsing markdown.
    try:
        from py_interpret import shap_fact_sheet

        sheet = shap_fact_sheet(shap_df, top_n=top_n)
        parts.append("")
        parts.append("#### SHAP fact sheet (JSON)")
        parts.append("```json\n" + json.dumps(sheet, indent=2) + "\n```")
    except Exception as exc:  # the table above is still valid
        logger.debug(f"SHAP fact sheet unavailable: {exc}")

    # Attempt plot if requested
    if plot:
        try:
            import io
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            # Create a simple bar chart of feature importance
            fig, ax = plt.subplots(figsize=(10, max(4, top_n * 0.4)))
            plot_data = importance.sort_values("mean_abs_shap", ascending=True)
            ax.barh(plot_data["feature"], plot_data["mean_abs_shap"], color="#2ecc71")
            ax.set_xlabel("Mean |SHAP value|")
            ax.set_title("SHAP Feature Importance")
            plt.tight_layout()

            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
            plt.close(fig)
            buf.seek(0)
            png_bytes = buf.read()
            parts.append("")
            parts.append("SHAP importance plot attached as an image.")
            return image_result("\n".join(parts), png_bytes)
        except Exception as exc:
            logger.debug(f"SHAP plot generation failed: {exc}")
            parts.append("")
            parts.append("*Plot generation failed. Install matplotlib for SHAP plots.*")

    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def explain_partial_effects(
    ctx: Context,
    model_id: str,
    feature: str = "",
    grid_resolution: int = 50,
    max_rows: int = 200,
) -> str:
    """Partial effects for a fitted model (GAM smooths, otherwise PDP).

    ``feature`` is one predictor, or several names separated by commas.
    Repeated names are kept once. At most 20 names, and the argument
    itself at most 2000 characters. Empty means every numeric predictor.
    ``grid_resolution`` is the number of grid points per feature, from 20
    to 100. The table columns are ``feature``, ``x_grid``, ``y_effect``
    and ``method`` (``pdp`` or ``gam_smooth``).
    """
    check_max_rows(max_rows)
    if (
        isinstance(grid_resolution, bool)
        or not isinstance(grid_resolution, int)
        or not 20 <= grid_resolution <= 100
    ):
        raise MCPToolError(
            "grid_resolution must be an integer from 20 to 100",
            "Try 50",
        )
    if len(feature) > 2000:
        raise MCPToolError(
            "feature is longer than 2000 characters",
            "Pass at most 20 predictor names, separated by commas",
        )
    chosen = None
    if feature.strip():
        seen = []
        for part in feature.split(","):
            name = part.strip()
            if name and name not in seen:
                seen.append(name)
        if len(seen) > 20:
            raise MCPToolError(
                "feature accepts at most 20 names",
                f"Received {len(seen)} names",
                "Leave feature empty to use every numeric predictor",
            )
        chosen = seen[0] if len(seen) == 1 else seen
    fit = ctx.lifespan_context.models.get(model_id)
    try:
        frame = partial_effects(fit, feature=chosen, grid_resolution=grid_resolution)
    except ValueError as exc:
        raise MCPToolError(
            "Partial effects could not be computed",
            str(exc),
            "Pass a predictor name from the fitted model, or leave feature empty",
        ) from exc
    if frame is None or frame.empty:
        raise MCPToolError(
            "No partial effects were computed",
            "The model returned an empty table",
            "Check the feature name against the model's predictors",
        )
    return dataframe_to_markdown(frame, max_rows=max_rows, title="Partial effects")
