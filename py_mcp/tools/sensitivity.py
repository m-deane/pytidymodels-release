"""
Sensitivity analysis MCP tools.

Exposes the py_sensitivity package as five FastMCP tools:

- ``sensitivity_run`` — full dispatcher. Methods are
  ``py_sensitivity.SUPPORTED_METHODS``: ``pfi``, ``pdp``, ``pdp_2d``,
  ``ice``, ``ale``, ``ale_2d``, ``oat``, ``tornado``, ``elasticity``,
  ``morris``, ``h_statistic``.
- ``sensitivity_importance`` — convenience wrapper for global-importance
  methods (PFI / Morris). Returns a tidy ranked feature table.
- ``sensitivity_curves`` — convenience wrapper for curve-producing
  methods (PDP / ICE / ALE / OAT). Returns the curves frame.
- ``sensitivity_scenario`` — convenience wrapper for scenario methods
  (tornado / elasticity / OAT). Returns the per-feature shock impact.
- ``importance_stability`` — PFI, LOFO, or linear SHAP on each resample's
  assessment rows. The model is refit on the analysis rows only.

All tools accept either a fitted model_id (the recommended path) or a
freshly fitted workflow_id; they then look up the fit, optionally pull a
dataset by id, and call the underlying ``fit.sensitivity()`` method.
Results are serialized as Markdown tables for LLM readability and a JSON
payload for programmatic consumption.
"""

import json
import logging
from typing import Any, Optional

import pandas as pd
from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.serialization import dataframe_to_markdown
from py_mcp.server import mcp
from py_sensitivity import build_importance_resamples, importance_over_resamples
from py_sensitivity.exceptions import SensitivityError

logger = logging.getLogger("py_mcp.tools.sensitivity")


# Methods supported by the dispatcher; mirrored from
# py_sensitivity.SUPPORTED_METHODS so the tool surface stays in sync.
_GLOBAL_IMPORTANCE_METHODS = {"pfi", "morris"}
_CURVE_METHODS = {"pdp", "ice", "ale", "oat"}
_SCENARIO_METHODS = {"oat", "tornado", "elasticity"}


# ---------------------------------------------------------------------- #
# Internal helpers                                                       #
# ---------------------------------------------------------------------- #


def _resolve_fit(ctx: Context, model_id: str):
    """Look up a fit from the registry, with friendly errors."""
    try:
        return ctx.lifespan_context.models.get(model_id)
    except KeyError as exc:
        raise MCPToolError(
            f"Model '{model_id}' not found in the registry",
            str(exc),
            "Use build_and_fit_workflow first, then pass the returned model_id "
            "to sensitivity_run / sensitivity_importance / sensitivity_curves.",
        ) from exc


def _resolve_dataset(ctx: Context, dataset_id: str, model_id: str) -> pd.DataFrame:
    """Pull a dataset by id, falling back to the model's training dataset."""
    if dataset_id:
        try:
            return ctx.lifespan_context.datasets.get(dataset_id)
        except KeyError as exc:
            raise MCPToolError(
                f"Dataset '{dataset_id}' not found in the registry",
                str(exc),
                "Use load_dataset first, or omit dataset_id to use the model's "
                "training dataset.",
            ) from exc

    metadata = ctx.lifespan_context.models.get_metadata(model_id)
    train_id = metadata.get("dataset_id") if metadata else None
    if not train_id:
        raise MCPToolError(
            "No dataset available for sensitivity analysis",
            "No dataset_id was provided and the model has no training dataset",
            "Provide a dataset_id explicitly. Use list_registered_datasets to "
            "see available dataset IDs.",
        )

    try:
        return ctx.lifespan_context.datasets.get(train_id)
    except KeyError as exc:
        raise MCPToolError(
            f"Training dataset '{train_id}' for model '{model_id}' is no longer registered",
            str(exc),
            "Re-load the training dataset and pass it as dataset_id.",
        ) from exc


def _validate_method(method: str) -> None:
    from py_sensitivity import SUPPORTED_METHODS

    if method not in SUPPORTED_METHODS:
        raise MCPToolError(
            f"Unknown sensitivity method '{method}'",
            f"Supported methods: {sorted(SUPPORTED_METHODS)}",
            "Pick one of: " + ", ".join(sorted(SUPPORTED_METHODS)) + ".",
        )


# Upper bounds chosen so a misconfigured call from an LLM can't trigger a
# many-hour or memory-exhausting run by sending absurdly large values.
# Each is a soft-ish cap; the engines themselves remain capable of more.
_TOOL_BOUNDS = {
    "n_repeats": (1, 200),
    "n_trajectories": (1, 200),
    "grid_resolution": (2, 500),
    "n_bins": (2, 100),
    "sample_size": (0, 10_000_000),
    "top_n": (1, 500),
    "shock_pct": (-10.0, 10.0),
}

_VALID_OUTPUT_FORMATS = {"markdown", "json"}


def _validate_bounds(**values: Any) -> None:
    """
    Bounds-check integer / float tool parameters.

    Raises MCPToolError with a clear remediation hint when a value falls
    outside the documented range. Unknown keys are ignored so callers
    can pass only the parameters they actually receive.
    """
    for key, val in values.items():
        if val is None or key not in _TOOL_BOUNDS:
            continue
        lo, hi = _TOOL_BOUNDS[key]
        if val < lo or val > hi:
            raise MCPToolError(
                f"Parameter {key}={val!r} is out of range",
                f"Expected {lo} <= {key} <= {hi}",
                "Shrink the value; large caps prevent long-running or "
                "memory-heavy runs in the MCP tool surface. Call the "
                "py_sensitivity Python API directly if you need to exceed "
                "these caps.",
            )


def _validate_output_format(fmt: str) -> None:
    if fmt not in _VALID_OUTPUT_FORMATS:
        raise MCPToolError(
            f"Unknown output_format '{fmt}'",
            f"Supported formats: {sorted(_VALID_OUTPUT_FORMATS)}",
            "Pass output_format='markdown' for LLM consumption or "
            "output_format='json' for programmatic parsing.",
        )


def _parse_variables(variables: str) -> Optional[list]:
    """Parse a comma-separated string into a list of variable names."""
    if not variables:
        return None
    return [v.strip() for v in variables.split(",") if v.strip()]


# Checked before pandas builds a dense frame. A short JSON list whose rows
# use different keys would otherwise become rows x unique-keys of NaNs.
_HISTORY_MAX_CHARS = 2_000_000
_HISTORY_MAX_ROWS = 5_000
_HISTORY_MAX_COLUMNS = 400
_HISTORY_MAX_CELLS = 200_000
_HISTORY_MAX_TEXT = 2_000


def _history_cell(value: Any) -> None:
    if value is None or isinstance(value, (bool, int, float)):
        return
    if isinstance(value, str) and len(value) <= _HISTORY_MAX_TEXT:
        return
    raise MCPToolError(
        "history_buffer cells must be short text or numbers",
        "Got %s" % type(value).__name__,
        "Pass one scalar per column. Nested lists and long strings are refused.",
    )


def _history_frame(raw: str) -> Optional[pd.DataFrame]:
    """Parse a JSON list of rows, or None when blank.

    Row, column and cell caps are applied before ``DataFrame`` so a sparse
    list cannot expand into a dense block.
    """
    if not raw:
        return None
    if len(raw) > _HISTORY_MAX_CHARS:
        raise MCPToolError(
            "history_buffer is too large",
            "The JSON is %s characters; the cap is %s" % (len(raw), _HISTORY_MAX_CHARS),
            "Pass fewer trailing rows.",
        )
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MCPToolError(
            "history_buffer must be a JSON list of row objects",
            str(exc),
            'Example: [{"sales": 10, "date": "2024-01-01"}].',
        ) from exc
    if not isinstance(parsed, list) or any(not isinstance(row, dict) for row in parsed):
        raise MCPToolError(
            "history_buffer must be a JSON list of row objects",
            "Got %s" % type(parsed).__name__,
            'Example: [{"sales": 10, "date": "2024-01-01"}].',
        )
    if not parsed:
        raise MCPToolError(
            "history_buffer is empty",
            "The list had no rows",
            "Omit history_buffer, or pass at least one row.",
        )
    if len(parsed) > _HISTORY_MAX_ROWS:
        raise MCPToolError(
            "history_buffer has %s rows, above the cap of %s" % (len(parsed), _HISTORY_MAX_ROWS),
            "The cap is checked before a frame is built",
            "Pass at most %s trailing rows." % _HISTORY_MAX_ROWS,
        )
    columns: set[str] = set()
    for row in parsed:
        for key, value in row.items():
            if not isinstance(key, str):
                raise MCPToolError(
                    "history_buffer column names must be strings",
                    "Got %s" % type(key).__name__,
                    "Use JSON object keys.",
                )
            _history_cell(value)
            columns.add(key)
            if len(columns) > _HISTORY_MAX_COLUMNS:
                raise MCPToolError(
                    "history_buffer has more than %s columns" % _HISTORY_MAX_COLUMNS,
                    "Columns are the union of keys across rows",
                    "Drop columns the recipe does not read.",
                )
        if len(parsed) * len(columns) > _HISTORY_MAX_CELLS:
            raise MCPToolError(
                "history_buffer would expand to %s cells, above the cap of %s"
                % (len(parsed) * len(columns), _HISTORY_MAX_CELLS),
                "A row with a new key widens every row",
                "Send the same columns on every row, and stay under %s cells." % _HISTORY_MAX_CELLS,
            )
    return pd.DataFrame(parsed)


def _result_to_markdown(result, *, top_n: int = 15, include_curves: bool = False) -> str:
    """Format a SensitivityResult as a Markdown summary."""
    parts = [
        f"### Sensitivity result",
        f"**Method**: `{result.method}`",
        f"**Perturb strategy**: `{result.perturb}`",
        f"**Features analyzed**: {result.scores['feature'].nunique() if not result.scores.empty else 0}",
    ]

    if result.metadata.get("duration_ms") is not None:
        parts.append(f"**Duration**: {result.metadata['duration_ms']} ms")
    if result.metadata.get("target"):
        parts.append(f"**Target**: `{result.metadata['target']}`")

    parts.append("")

    if not result.scores.empty:
        # Drop columns that are mostly NaN for readability
        scores_view = result.scores.copy()
        keep_cols = [
            c
            for c in (
                "rank",
                "feature",
                "importance",
                "importance_std",
                "importance_category",
                "direction",
                "sign_elasticity",
                "model_id",
                "group",
            )
            if c in scores_view.columns and scores_view[c].notna().any()
        ]
        scores_view = scores_view[keep_cols].head(top_n)
        parts.append(
            dataframe_to_markdown(scores_view, title=f"Top {top_n} features by importance")
        )

    caveats = result.metadata.get("caveats") or []
    if caveats:
        parts.append("")
        parts.append("**Caveats (read before relying on these numbers):**")
        for c in caveats:
            parts.append(f"- `{c['code']}`: {c['message']}")

    if include_curves and result.curves is not None and not result.curves.empty:
        curves_preview = result.curves.head(20)
        parts.append("")
        parts.append(dataframe_to_markdown(curves_preview, title="Curves preview (first 20 rows)"))

    return "\n".join(parts)


def _result_to_json(result) -> str:
    """Compact JSON representation of a SensitivityResult."""
    return json.dumps(
        {
            "method": result.method,
            "perturb": result.perturb,
            "scores": result.scores.to_dict(orient="records") if not result.scores.empty else [],
            "curves": (
                result.curves.head(500).to_dict(orient="records")
                if result.curves is not None and not result.curves.empty
                else None
            ),
            "caveats": list(result.metadata.get("caveats") or []),
            "metadata": _safe_metadata(result.metadata),
        },
        default=str,
    )


def _safe_metadata(metadata: dict) -> dict:
    """Strip non-JSON-serializable values from metadata."""
    out = {}
    for k, v in metadata.items():
        try:
            json.dumps(v)
            out[k] = v
        except (TypeError, ValueError):
            out[k] = str(v)
    return out


def _parse_groups_json(groups: str):
    """Parse a ``{"name": ["col", ...]}`` JSON object. Empty means no groups."""
    if not groups or not str(groups).strip():
        return None
    try:
        parsed = json.loads(groups)
    except json.JSONDecodeError as exc:
        raise MCPToolError(
            "groups must be a JSON object of name -> column list",
            str(exc),
            'Example: {"signal": ["strong", "weak"]}',
        ) from exc
    if not isinstance(parsed, dict):
        raise MCPToolError(
            "groups must be a JSON object of name -> column list",
            "Got %s" % type(parsed).__name__,
            'Example: {"signal": ["strong", "weak"]}',
        )
    return parsed


def _attach_caveats(result, method, data, variables, target, method_kwargs) -> None:
    """Store deterministic suitability caveats on ``result.metadata['caveats']``.

    A no-op when ``py_sensitivity.sensitivity`` already scanned the run
    (``metadata['caveats_scanned']``), so a caveat is never listed twice.
    """
    if result.metadata.get("caveats_scanned"):
        return
    try:
        from py_sensitivity import sensitivity_caveats

        engine_caveats = list(result.metadata.get("caveats") or [])
        result.metadata["caveats"] = engine_caveats + sensitivity_caveats(
            method,
            data,
            features=variables,
            target=target,
            n_bins=method_kwargs.get("n_bins"),
        )
    except Exception as exc:  # never let a caveat scan break a valid result
        logger.debug("sensitivity caveats unavailable: %s", exc)


def _run_sensitivity(
    fit: Any,
    data: pd.DataFrame,
    method: str,
    variables: Optional[list],
    perturb: Optional[str],
    target: Optional[str],
    method_kwargs: dict,
):
    """Wrap the call so all engine errors become MCPToolError."""
    if not hasattr(fit, "sensitivity"):
        raise MCPToolError(
            "This fit does not expose a sensitivity() method",
            f"Fit type: {type(fit).__name__}",
            "Sensitivity analysis is supported on ModelFit, WorkflowFit, "
            "NestedWorkflowFit. Re-fit via build_and_fit_workflow.",
        )

    try:
        result = fit.sensitivity(
            data=data,
            method=method,
            variables=variables,
            target=target,
            perturb=perturb,
            **method_kwargs,
        )
        _attach_caveats(result, method, data, variables, target, method_kwargs)
        return result
    except ImportError as exc:
        raise MCPToolError(
            "Sensitivity analysis missing optional dependency",
            str(exc),
            "Install with: pip install py-tidymodels2[sensitivity]",
        ) from exc
    except Exception as exc:
        raise MCPToolError(
            f"Sensitivity ({method}) computation failed",
            str(exc),
            "Check that the dataset has the same columns the model was fit on, "
            "and that variables=... matches the model's predictors.",
        ) from exc


# ---------------------------------------------------------------------- #
# Tool 1 — sensitivity_run (full dispatcher)                             #
# ---------------------------------------------------------------------- #


@mcp.tool()
@handle_tool_error
def sensitivity_run(
    ctx: Context,
    model_id: str,
    method: str = "pfi",
    dataset_id: str = "",
    variables: str = "",
    target: str = "",
    perturb: str = "",
    n_repeats: int = 10,
    grid_resolution: int = 30,
    n_bins: int = 20,
    n_trajectories: int = 10,
    shock_pct: float = 0.10,
    sample_size: int = 0,
    exclude_deterministic: bool = True,
    top_n: int = 15,
    include_curves: bool = False,
    output_format: str = "markdown",
    groups: str = "",
    history_buffer: str = "",
    exclude_features: str = "",
    random_state: int = 42,
    n_jobs: int = 1,
    caveats: bool = True,
) -> str:
    """Run a model sensitivity analysis using py_sensitivity.

    Use this tool to measure how a fitted model's predictions respond to
    perturbations in its input variables. Methods are
    ``py_sensitivity.SUPPORTED_METHODS``:

    - **pfi**: permutation feature importance (default; global ranking)
    - **pdp**: partial dependence plot (curve per feature)
    - **pdp_2d**: partial dependence on a pair of features
    - **ice**: individual conditional expectation (per-observation curves)
    - **ale**: accumulated local effects (correlation-safe curves)
    - **ale_2d**: accumulated local effects on a pair of features
    - **oat**: one-at-a-time sweep across a shock grid
    - **tornado**: symmetric ±shock_pct perturbation
    - **elasticity**: unit-free %Δoutput / %Δinput
    - **morris**: Morris elementary effects (requires SALib)
    - **h_statistic**: Friedman H statistic for a pair of features

    Recipe-aware: user-facing variable names like 'sales' automatically
    resolve to baked descendants like 'sales_lag_7', 'sales_rolling_28_mean',
    and importance is rolled up to the user-facing name.

    Parameters
    ----------
    model_id : str
        ID of a fitted workflow returned by build_and_fit_workflow.
    method : str
        Sensitivity method. Default 'pfi'.
    dataset_id : str, optional
        Dataset to evaluate sensitivity on. Defaults to the model's
        training dataset.
    variables : str, optional
        Comma-separated user-facing variable names. Empty = all resolvable
        non-deterministic variables.
    target : str, optional
        Outcome column name. Auto-inferred from the workflow's formula if
        omitted.
    perturb : str, optional
        'baked' (cheap, default for PFI/ALE) or 'raw' (re-bake through
        recipe; required for OAT/tornado/Morris on time-series workflows).
        Empty string = method default.
    n_repeats : int
        PFI permutation repeats (default 10).
    grid_resolution : int
        PDP/ICE grid points per feature (default 30).
    n_bins : int
        ALE bin count (default 20).
    n_trajectories : int
        Morris trajectories r (default 10).
    shock_pct : float
        Tornado/elasticity shock magnitude (default 0.10 = ±10%).
    sample_size : int
        Subsample evaluation data to this many rows. 0 = no subsample.
    exclude_deterministic : bool
        Skip calendar-derived features (Fourier / date / holiday).
        Default True.
    top_n : int
        Number of top features to show in the markdown summary.
    include_curves : bool
        Whether to include a curves preview in the markdown output.
    output_format : str
        'markdown' (default, LLM-friendly) or 'json' (programmatic).
    groups : str, optional
        JSON object ``{"name": ["col", ...]}`` of columns permuted together.
        Only ``method='pfi'`` accepts it.
    history_buffer : str, optional
        JSON list of rows prepended when a raw perturbation needs earlier
        observations. Empty leaves the fit's stored training rows.
    exclude_features : str, optional
        Comma-separated names to drop from the sweep.
    random_state : int
        Seed forwarded to the engine. Default 42.
    n_jobs : int
        Forwarded where the engine accepts it. Default 1. Other values warn,
        because no engine in this package sweeps in more than one process.
    caveats : bool
        When true (the default), the result records suitability notes in
        ``metadata['caveats']``. Pass false to skip that scan.

    Returns
    -------
    str
        Markdown table or JSON payload of the sensitivity result.
    """
    _validate_method(method)
    _validate_output_format(output_format)
    _validate_bounds(
        n_repeats=n_repeats,
        grid_resolution=grid_resolution,
        n_bins=n_bins,
        n_trajectories=n_trajectories,
        shock_pct=shock_pct,
        sample_size=sample_size,
        top_n=top_n,
    )
    fit = _resolve_fit(ctx, model_id)
    data = _resolve_dataset(ctx, dataset_id, model_id)

    parsed_variables = _parse_variables(variables)
    parsed_perturb = perturb if perturb else None
    parsed_target = target if target else None
    parsed_sample_size = sample_size if sample_size > 0 else None

    parsed_groups = _parse_groups_json(groups)
    if parsed_groups and method != "pfi":
        raise MCPToolError(
            "groups is only supported when method is 'pfi'",
            "Got method '%s'" % method,
            "Omit groups, or set method to 'pfi'.",
        )
    method_kwargs: dict[str, Any] = {
        "n_repeats": n_repeats,
        "grid_resolution": grid_resolution,
        "n_bins": n_bins,
        "n_trajectories": n_trajectories,
        "shock_pct": shock_pct,
        "sample_size": parsed_sample_size,
        "exclude_deterministic": exclude_deterministic,
    }
    if parsed_groups:
        method_kwargs["groups"] = parsed_groups
    parsed_history = _history_frame(history_buffer)
    if parsed_history is not None:
        method_kwargs["history_buffer"] = parsed_history
    parsed_excluded = _parse_variables(exclude_features)
    if parsed_excluded:
        method_kwargs["exclude_features"] = parsed_excluded
    method_kwargs["random_state"] = random_state
    method_kwargs["n_jobs"] = n_jobs
    method_kwargs["caveats"] = caveats

    result = _run_sensitivity(
        fit=fit,
        data=data,
        method=method,
        variables=parsed_variables,
        perturb=parsed_perturb,
        target=parsed_target,
        method_kwargs=method_kwargs,
    )

    if output_format == "json":
        return _result_to_json(result)
    return _result_to_markdown(result, top_n=top_n, include_curves=include_curves)


# ---------------------------------------------------------------------- #
# Tool 2 — sensitivity_importance (PFI / Morris convenience)             #
# ---------------------------------------------------------------------- #


@mcp.tool()
@handle_tool_error
def sensitivity_importance(
    ctx: Context,
    model_id: str,
    dataset_id: str = "",
    method: str = "pfi",
    variables: str = "",
    n_repeats: int = 10,
    n_trajectories: int = 10,
    sample_size: int = 0,
    exclude_deterministic: bool = True,
    top_n: int = 15,
    groups: str = "",
) -> str:
    """Compute global feature importance for a fitted model.

    Convenience wrapper around sensitivity_run for the two
    importance-only methods: permutation feature importance ('pfi') and
    Morris elementary effects ('morris'). For curves and scenarios use
    sensitivity_curves and sensitivity_scenario respectively.

    Parameters
    ----------
    model_id : str
        Fitted workflow id.
    dataset_id : str, optional
        Evaluation dataset id (defaults to training dataset).
    method : str
        Either 'pfi' (default; sklearn-based) or 'morris' (requires SALib).
    variables : str, optional
        Comma-separated user-facing variable names. Empty = all.
    n_repeats : int
        PFI permutation repeats (default 10).
    n_trajectories : int
        Morris trajectories r (default 10).
    sample_size : int
        Subsample evaluation data (0 = no subsample).
    exclude_deterministic : bool
        Skip calendar-derived features.
    top_n : int
        Top N features to display.
    groups : str, optional
        JSON object ``{"name": ["col", ...]}`` whose members are permuted
        together. Same shape as ``importance_stability(groups=)``. Only
        ``method='pfi'`` accepts it.

    Returns
    -------
    str
        Markdown table of ranked feature importances.
    """
    if method not in _GLOBAL_IMPORTANCE_METHODS:
        raise MCPToolError(
            f"sensitivity_importance only supports 'pfi' and 'morris', got '{method}'",
            f"Use sensitivity_run for other methods: {sorted({'pdp','ice','ale','oat','tornado','elasticity'})}",
            "For curves use sensitivity_curves; for scenario shocks use sensitivity_scenario.",
        )

    return sensitivity_run(
        ctx=ctx,
        model_id=model_id,
        method=method,
        dataset_id=dataset_id,
        variables=variables,
        n_repeats=n_repeats,
        n_trajectories=n_trajectories,
        sample_size=sample_size,
        exclude_deterministic=exclude_deterministic,
        top_n=top_n,
        include_curves=False,
        output_format="markdown",
        groups=groups,
    )


# ---------------------------------------------------------------------- #
# Tool 3 — sensitivity_curves (PDP / ICE / ALE / OAT convenience)        #
# ---------------------------------------------------------------------- #


@mcp.tool()
@handle_tool_error
def sensitivity_curves(
    ctx: Context,
    model_id: str,
    dataset_id: str = "",
    method: str = "ale",
    variables: str = "",
    grid_resolution: int = 30,
    n_bins: int = 20,
    sample_size: int = 0,
    top_n: int = 10,
) -> str:
    """Compute per-feature sensitivity curves for a fitted model.

    Convenience wrapper around sensitivity_run for the curve-producing
    methods: PDP (partial dependence), ICE (individual conditional
    expectation), ALE (accumulated local effects), and OAT (one-at-a-time).

    ALE is the recommended default: it gives unbiased curves even when
    features are correlated (which is almost always the case for
    workflows with lag/rolling features).

    Parameters
    ----------
    model_id : str
        Fitted workflow id.
    dataset_id : str, optional
        Evaluation dataset id.
    method : str
        'ale' (default; correlation-safe), 'pdp', 'ice', or 'oat'.
    variables : str, optional
        Comma-separated user-facing variable names.
    grid_resolution : int
        PDP/ICE grid points per feature.
    n_bins : int
        ALE bin count.
    sample_size : int
        Subsample evaluation data.
    top_n : int
        Top N features to display in the summary.

    Returns
    -------
    str
        Markdown summary including a curves preview.
    """
    if method not in _CURVE_METHODS:
        raise MCPToolError(
            f"sensitivity_curves only supports {sorted(_CURVE_METHODS)}, got '{method}'",
            "Use sensitivity_importance for global importance, "
            "sensitivity_scenario for shock-based methods.",
            "Pick one of: pdp, ice, ale, oat.",
        )

    return sensitivity_run(
        ctx=ctx,
        model_id=model_id,
        method=method,
        dataset_id=dataset_id,
        variables=variables,
        grid_resolution=grid_resolution,
        n_bins=n_bins,
        sample_size=sample_size,
        top_n=top_n,
        include_curves=True,
        output_format="markdown",
    )


# ---------------------------------------------------------------------- #
# Tool 4 — sensitivity_scenario (tornado / elasticity / OAT convenience) #
# ---------------------------------------------------------------------- #


@mcp.tool()
@handle_tool_error
def sensitivity_scenario(
    ctx: Context,
    model_id: str,
    dataset_id: str = "",
    method: str = "tornado",
    variables: str = "",
    shock_pct: float = 0.10,
    sample_size: int = 0,
    top_n: int = 15,
) -> str:
    """Run a scenario-based sensitivity analysis (tornado / elasticity / OAT).

    Convenience wrapper for the three business-readable scenario methods:

    - **tornado** (default): symmetric ±shock_pct perturbation per feature.
      Sorted by forecast gap; produces the classic tornado chart input.
    - **elasticity**: unit-free %Δoutput / %Δinput. Compares features with
      different scales on the same axis.
    - **oat**: one-at-a-time sweep across a fixed shock grid.

    All three use raw-input perturbation: the raw column is shocked and
    the recipe re-bakes derived features so lag/rolling/Fourier outputs
    stay coherent. Best for workflows with explicit business inputs (sales,
    price, promo flag) — for engineered features prefer ALE.

    Parameters
    ----------
    model_id : str
        Fitted workflow id.
    dataset_id : str, optional
        Evaluation dataset id.
    method : str
        'tornado' (default), 'elasticity', or 'oat'.
    variables : str, optional
        Comma-separated user-facing variable names.
    shock_pct : float
        Shock magnitude (default 0.10 = ±10%).
    sample_size : int
        Subsample evaluation data.
    top_n : int
        Top N features to display.

    Returns
    -------
    str
        Markdown table sorted by importance (forecast gap or |elasticity|).
    """
    if method not in _SCENARIO_METHODS:
        raise MCPToolError(
            f"sensitivity_scenario only supports {sorted(_SCENARIO_METHODS)}, got '{method}'",
            "Use sensitivity_importance for global importance, "
            "sensitivity_curves for per-feature curves.",
            "Pick one of: tornado, elasticity, oat.",
        )

    return sensitivity_run(
        ctx=ctx,
        model_id=model_id,
        method=method,
        dataset_id=dataset_id,
        variables=variables,
        shock_pct=shock_pct,
        sample_size=sample_size,
        top_n=top_n,
        include_curves=(method == "oat"),
        output_format="markdown",
    )


# ---------------------------------------------------------------------- #
# Tool 5 — importance_stability                                          #
# ---------------------------------------------------------------------- #


_STABILITY_METHODS = ("pfi", "lofo", "shap")


@mcp.tool()
@handle_tool_error
def importance_stability(
    ctx: Context,
    model_id: str,
    dataset_id: str = "",
    method: str = "pfi",
    groups: str = "",
    n_repeats: int = 5,
    max_splits: int = 5,
) -> str:
    """Score predictor importance on each resample split.

    Fits the stored workflow on each split's analysis rows and scores the
    assessment rows. The already-fitted model is not reused, so the holdout
    never enters the fit. ``method`` is ``pfi``, ``lofo``, or ``shap``
    (mean absolute linear contribution). ``groups`` is a JSON object
    ``{"name": ["col", ...]}`` whose members are permuted or dropped together.

    Parameters
    ----------
    model_id : str
        Fitted workflow id. Its ``.workflow`` specification is refit per split.
    dataset_id : str, optional
        Frame to resample. Empty uses the fit's stored training rows, then
        the model's registered training dataset.
    method : str
        ``pfi`` (default), ``lofo``, or ``shap``.
    groups : str, optional
        JSON object mapping a group name to raw column names.
    n_repeats : int
        Permutation repeats for ``pfi`` (1 to 20).
    max_splits : int
        Maximum resample windows (2 to 8). A datetime column selects
        time-series windows; otherwise a small v-fold.

    Returns
    -------
    str
        Markdown summary of mean importance, sample sd, and mean rank.
    """
    if method not in _STABILITY_METHODS:
        raise MCPToolError(
            "importance_stability method must be one of %s, got %r"
            % (", ".join(_STABILITY_METHODS), method),
            "pfi permutes columns, lofo refits without them, shap uses linear coefficients.",
            "Pass method='pfi', 'lofo', or 'shap'.",
        )
    if n_repeats < 1 or n_repeats > 20:
        raise MCPToolError(
            "Parameter n_repeats=%r is out of range" % n_repeats,
            "Expected 1 <= n_repeats <= 20",
            "Shrink n_repeats. Call importance_over_resamples in Python to exceed this cap.",
        )
    if max_splits < 2 or max_splits > 8:
        raise MCPToolError(
            "Parameter max_splits=%r is out of range" % max_splits,
            "Expected 2 <= max_splits <= 8",
            "Shrink max_splits. Call importance_over_resamples in Python to exceed this cap.",
        )

    parsed_groups = _parse_groups_json(groups)

    fit = _resolve_fit(ctx, model_id)
    workflow = getattr(fit, "workflow", None)
    if workflow is None or not callable(getattr(workflow, "fit", None)):
        raise MCPToolError(
            "Model '%s' has no refittable workflow specification" % model_id,
            "importance_stability refits each analysis window",
            "Fit a workflow with build_and_fit_workflow and pass that model_id.",
        )

    data = None
    if not dataset_id:
        stored = getattr(fit, "_raw_training_data", None)
        if isinstance(stored, pd.DataFrame) and len(stored) > 0:
            data = stored
    if data is None:
        data = _resolve_dataset(ctx, dataset_id, model_id)

    try:
        resamples = build_importance_resamples(data, max_splits=max_splits)
        result = importance_over_resamples(
            workflow,
            resamples=resamples,
            method=method,
            groups=parsed_groups,
            n_repeats=n_repeats,
        )
    except (ValueError, TypeError, SensitivityError) as exc:
        raise MCPToolError(
            "Could not score importance across resamples",
            str(exc),
            "Check that the dataset has the formula columns and at least 12 rows.",
        ) from exc

    summary = dataframe_to_markdown(result.summary, title="Importance stability")
    n_splits = int(result.detail["split_id"].nunique()) if len(result.detail) else 0
    return (
        "### Importance stability\n"
        "**Method**: `%s`\n"
        "**Splits**: %s (each fit uses analysis rows only; importance is scored "
        "on the assessment rows)\n\n%s" % (result.method, n_splits, summary)
    )
