"""
Export routes for exporting data, results, and reports.
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import json
import io
import logging
import pickle

import joblib
from datetime import datetime

from config import settings
from api.validation import validate_safe_id, validate_path_within_directory
from py_workflows.export import to_sql
from py_workflows.workflow import WorkflowFit

router = APIRouter()
logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models
# ============================================================================


class ExportRequest(BaseModel):
    """Request to export data."""
    data_id: str = Field(..., description="ID of the data to export (file_id or job_id)")
    format: str = Field(..., description="Export format: csv, json, parquet")
    options: Dict[str, Any] = Field(default_factory=dict, description="Format-specific options")


class ReportRequest(BaseModel):
    """Request to generate and export a report."""
    workflow_id: str = Field(..., description="Job ID of the completed workflow")
    include_sections: List[str] = Field(
        default_factory=lambda: ["summary", "features", "metrics", "predictions"],
        description="Report sections to include"
    )
    title: str = Field(default="Model Report", description="Report title")
    theme: str = Field(
        default="dark",
        description="HTML export colour theme: 'dark' (default) or 'light'. "
        "Applies to the standalone HTML report (/html). Unrecognised values "
        "fall back to 'dark'.",
    )


class ExportResult(BaseModel):
    """Result of export operation."""
    filename: str = Field(..., description="Generated filename")
    content_type: str = Field(..., description="MIME type of the exported file")
    size: int = Field(..., description="File size in bytes")
    download_url: str = Field(..., description="URL to download the file")


class DashboardSnapshotRequest(BaseModel):
    """Request to export dashboard as self-contained HTML snapshot."""
    job_id: str = Field(..., description="Job ID of the completed workflow")
    include_charts: bool = Field(default=True, description="Include Plotly charts")
    include_data: bool = Field(default=False, description="Include raw data tables")
    title: str = Field(default="Dashboard Snapshot", description="Report title")
    group: Optional[str] = Field(
        default=None,
        description="When set, the snapshot keeps only outputs for this group.",
    )
    theme: str = Field(
        default="dark",
        description="Export colour theme: 'dark' (canonical emerald/slate, default) "
        "or 'light' (emerald/slate light variant, AA-contrast). Unrecognised "
        "values fall back to 'dark'.",
    )
    charts: Optional[List[str]] = Field(
        default=None,
        description="Specific charts to include. If None, includes all available. "
        "Valid values: forecast, residuals, comparison, metrics_summary, "
        "feature_importance, coefficients_table, metrics_table"
    )


class ChartExportRequest(BaseModel):
    """Request to export an individual chart."""
    chart_type: str = Field(..., description="Chart type: forecast, residuals, comparison, metrics_summary")
    job_id: str = Field(..., description="Job ID of the completed workflow")
    format: str = Field(default="html", description="Export format: png, svg, html")
    width: int = Field(default=900, description="Chart width in pixels")
    height: int = Field(default=500, description="Chart height in pixels")
    theme: str = Field(
        default="dark",
        description="Chart colour theme: 'dark' (default) or 'light'. "
        "Unrecognised values fall back to 'dark'.",
    )


# ============================================================================
# Helper Functions
# ============================================================================


def _get_data_from_cache(data_id: str) -> pd.DataFrame:
    """Get data from cache (uploaded files)."""
    from api.routes.data import _get_data
    return _get_data(data_id)


def _load_results(job_id: str) -> Dict[str, Any]:
    """Load results from disk."""
    from api.routes.results import _load_results as load_results_func
    return load_results_func(job_id)


def _export_to_csv(df: pd.DataFrame, options: Dict[str, Any]) -> bytes:
    """Export DataFrame to CSV bytes."""
    index = options.get("index", False)
    sep = options.get("separator", ",")

    buffer = io.StringIO()
    df.to_csv(buffer, index=index, sep=sep)
    return buffer.getvalue().encode("utf-8")


def _export_to_json(df: pd.DataFrame, options: Dict[str, Any]) -> bytes:
    """Export DataFrame to JSON bytes."""
    orient = options.get("orient", "records")
    indent = options.get("indent", 2)

    json_str = df.to_json(orient=orient, indent=indent, date_format="iso")
    return json_str.encode("utf-8")


def _export_to_parquet(df: pd.DataFrame, options: Dict[str, Any]) -> bytes:
    """Export DataFrame to Parquet bytes."""
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        raise HTTPException(
            status_code=400,
            detail="Parquet export requires pyarrow. Install with: pip install pyarrow"
        )

    compression = options.get("compression", "snappy")

    buffer = io.BytesIO()
    df.to_parquet(buffer, engine="pyarrow", compression=compression, index=False)
    buffer.seek(0)
    return buffer.read()


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Coerce a possibly-missing/None/non-numeric value to a float.

    Result dicts mark most numeric fields optional, so a key may be *present*
    with a ``None`` value (e.g. ``execution_time_seconds: null``). In that case
    ``dict.get(key, default)`` still returns ``None`` and a downstream ``:.1f``
    format raises ``TypeError``. This collapses any non-coercible value to the
    default so report generation never 500s on sparse/null fields.
    """
    if value is None:
        return float(default)
    try:
        f = float(value)
    except (TypeError, ValueError):
        return float(default)
    if f != f:  # NaN
        return float(default)
    return f


def _coefficients_are_numeric(coef_df: pd.DataFrame) -> bool:
    """Return True when a term/estimate coefficient frame has usable numeric estimates.

    Guards the ``.abs()`` / ``nlargest`` path: a real coefficient row may carry a
    ``None`` estimate (dropped/aliased term), which would raise ``TypeError`` in
    ``abs()``. When estimates are not numeric we fall back to the index-based
    rendering instead of crashing.
    """
    if "estimate" not in coef_df.columns:
        return False
    estimate_numeric = pd.to_numeric(coef_df["estimate"], errors="coerce")
    return bool(estimate_numeric.notna().any())


def _numeric_pred_series(outputs_df: pd.DataFrame):
    """Return ``(column_name, numeric_series)`` for the first numeric prediction column.

    Prefers ``.pred`` then ``fitted``. Classification results may populate one of
    these with class *labels* (strings); computing ``.mean()``/``.std()`` on that
    column raises ``TypeError``. We coerce to numeric and only return the column
    when it actually contains at least one numeric value, so the prediction
    summary is skipped cleanly for classification/sparse shapes instead of 500ing.
    """
    for col in (".pred", "fitted"):
        if col in outputs_df.columns:
            numeric = pd.to_numeric(outputs_df[col], errors="coerce")
            if numeric.notna().any():
                return col, numeric
    return None, None


def _generate_pdf_report(results: Dict[str, Any], request: ReportRequest) -> Dict[str, Any]:
    """
    Generate structured PDF report data.

    Returns a dictionary with structured report content that could be rendered
    by reportlab or similar PDF generation library.
    """
    report_data = {
        "title": request.title,
        "generated_at": datetime.utcnow().isoformat(),
        "workflow_id": request.workflow_id,
        "sections": []
    }

    # Summary section
    if "summary" in request.include_sections:
        metadata = results.get("metadata", {})
        model_stats = results.get("model_stats", [])

        # Count unique models
        unique_models = set()
        for stat in model_stats:
            wflow_id = stat.get("wflow_id", "")
            if wflow_id:
                unique_models.add(wflow_id)

        report_data["sections"].append({
            "type": "summary",
            "title": "Model Summary",
            "content": {
                "total_models": len(unique_models),
                "total_observations": len(results.get("outputs", [])),
                "cv_method": metadata.get("cv_type", "unknown"),
                "cv_folds": metadata.get("cv_folds", 0),
                "tuning_method": metadata.get("tuning_method", "none"),
                "execution_time": metadata.get("execution_time_seconds", 0),
            }
        })

    # Feature importance section
    if "features" in request.include_sections:
        coefficients = results.get("coefficients", [])

        if coefficients:
            # Get top features by absolute coefficient value
            coef_df = pd.DataFrame(coefficients)
            if "term" in coef_df.columns and _coefficients_are_numeric(coef_df):
                coef_df = coef_df[coef_df["term"] != "(Intercept)"].copy()
                coef_df["estimate"] = pd.to_numeric(coef_df["estimate"], errors="coerce")
                coef_df["abs_estimate"] = coef_df["estimate"].abs()
                display_cols = [c for c in ["term", "estimate", "p_value"] if c in coef_df.columns]
                top_features = coef_df.nlargest(10, "abs_estimate")[display_cols].to_dict("records")
            else:
                top_features = coefficients[:10]

            report_data["sections"].append({
                "type": "features",
                "title": "Feature Importance",
                "content": {
                    "total_features": len(coefficients),
                    "top_features": top_features,
                    "description": "Top 10 features by absolute coefficient value"
                }
            })

    # Performance metrics section
    if "metrics" in request.include_sections:
        stats = results.get("stats", [])
        model_stats = results.get("model_stats", [])

        # Aggregate metrics by model
        metrics_by_model = {}
        for stat in (stats or model_stats):
            model_id = stat.get("model_id") or stat.get("wflow_id", "unknown")
            metric = stat.get("metric", "unknown")
            if not isinstance(metric, str):
                # A wide summary row (test_rmse, test_mae, ...) has no metric name.
                continue
            value = stat.get("value") or stat.get("mean", 0)

            if model_id not in metrics_by_model:
                metrics_by_model[model_id] = {
                    "model_id": model_id,
                    "model_type": stat.get("model", "unknown"),
                    "metrics": {}
                }

            if metric != "formula":
                metrics_by_model[model_id]["metrics"][metric] = value

        report_data["sections"].append({
            "type": "metrics",
            "title": "Performance Metrics",
            "content": {
                "models": list(metrics_by_model.values()),
                "description": "Model performance across key metrics"
            }
        })

    # Predictions section
    if "predictions" in request.include_sections:
        outputs = results.get("outputs", [])

        if outputs:
            # Sample predictions
            outputs_df = pd.DataFrame(outputs)
            sample_size = min(100, len(outputs_df))
            sample_predictions = outputs_df.head(sample_size).to_dict("records")

            # Calculate summary statistics
            pred_col, pred_series = _numeric_pred_series(outputs_df)
            if pred_col is not None:
                summary_stats = {
                    "count": len(outputs_df),
                    "mean_prediction": _safe_float(pred_series.mean()),
                    "std_prediction": _safe_float(pred_series.std()),
                    "min_prediction": _safe_float(pred_series.min()),
                    "max_prediction": _safe_float(pred_series.max()),
                }

                # Add actuals if available
                if "y" in outputs_df.columns:
                    y_series = pd.to_numeric(outputs_df["y"], errors="coerce")
                    residuals = y_series - pred_series
                    summary_stats.update({
                        "mean_actual": _safe_float(y_series.mean()),
                        "mean_residual": _safe_float(residuals.mean()),
                        "std_residual": _safe_float(residuals.std()),
                    })
            else:
                summary_stats = {"count": len(outputs_df)}

            report_data["sections"].append({
                "type": "predictions",
                "title": "Predictions Summary",
                "content": {
                    "summary_statistics": summary_stats,
                    "sample_predictions": sample_predictions,
                    "description": f"Sample of {sample_size} predictions"
                }
            })

    return report_data


def _generate_pptx_report(results: Dict[str, Any], request: ReportRequest) -> Dict[str, Any]:
    """
    Generate structured PowerPoint report data.

    Returns a dictionary with structured slide content that could be rendered
    by python-pptx or similar presentation library.
    """
    slides = []

    # Title slide
    slides.append({
        "type": "title",
        "title": request.title,
        "subtitle": f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
    })

    # Summary slide
    if "summary" in request.include_sections:
        metadata = results.get("metadata", {})
        model_stats = results.get("model_stats", [])

        unique_models = set()
        for stat in model_stats:
            wflow_id = stat.get("wflow_id", "")
            if wflow_id:
                unique_models.add(wflow_id)

        slides.append({
            "type": "bullet",
            "title": "Model Summary",
            "bullets": [
                f"Total Models Trained: {len(unique_models)}",
                f"Total Observations: {len(results.get('outputs', []))}",
                f"CV Method: {metadata.get('cv_type', 'unknown')}",
                f"CV Folds: {metadata.get('cv_folds', 0)}",
                f"Tuning Method: {metadata.get('tuning_method', 'none')}",
                f"Execution Time: {_safe_float(metadata.get('execution_time_seconds')):.1f}s",
            ]
        })

    # Feature importance slide
    if "features" in request.include_sections:
        coefficients = results.get("coefficients", [])

        if coefficients:
            coef_df = pd.DataFrame(coefficients)
            if "term" in coef_df.columns and _coefficients_are_numeric(coef_df):
                coef_df = coef_df[coef_df["term"] != "(Intercept)"].copy()
                coef_df["estimate"] = pd.to_numeric(coef_df["estimate"], errors="coerce")
                coef_df["abs_estimate"] = coef_df["estimate"].abs()
                top_features = coef_df.nlargest(10, "abs_estimate")

                bullets = []
                for _, row in top_features.iterrows():
                    term = row["term"]
                    estimate = _safe_float(row["estimate"])
                    p_value = row.get("p_value", "N/A")
                    bullets.append(f"{term}: {estimate:.4f} (p={p_value})")
            else:
                bullets = [f"Feature {i+1}" for i in range(min(10, len(coefficients)))]

            slides.append({
                "type": "bullet",
                "title": "Top Features",
                "bullets": bullets
            })

    # Performance metrics slide
    if "metrics" in request.include_sections:
        stats = results.get("stats", [])
        model_stats = results.get("model_stats", [])

        # Group metrics by model
        metrics_by_model = {}
        for stat in (stats or model_stats):
            model_id = stat.get("model_id") or stat.get("wflow_id", "unknown")
            metric = stat.get("metric", "unknown")
            if not isinstance(metric, str):
                # A wide summary row (test_rmse, test_mae, ...) has no metric name.
                continue
            value = stat.get("value") or stat.get("mean", 0)

            if model_id not in metrics_by_model:
                metrics_by_model[model_id] = {}

            if metric != "formula":
                metrics_by_model[model_id][metric] = value

        # Create table data
        table_data = []
        if metrics_by_model:
            # Header row with all unique metrics
            all_metrics = set()
            for metrics in metrics_by_model.values():
                all_metrics.update(metrics.keys())

            header = ["Model"] + sorted(all_metrics)
            table_data.append(header)

            # Data rows
            for model_id, metrics in metrics_by_model.items():
                row = [model_id]
                for metric in sorted(all_metrics):
                    value = metrics.get(metric, "")
                    if isinstance(value, (int, float)):
                        row.append(f"{value:.4f}")
                    else:
                        row.append(str(value))
                table_data.append(row)

        slides.append({
            "type": "table",
            "title": "Performance Metrics",
            "table_data": table_data
        })

    # Predictions summary slide
    if "predictions" in request.include_sections:
        outputs = results.get("outputs", [])

        if outputs:
            outputs_df = pd.DataFrame(outputs)

            bullets = [f"Total Predictions: {len(outputs_df)}"]

            pred_col, pred_series = _numeric_pred_series(outputs_df)
            if pred_col is not None:
                bullets.extend([
                    f"Mean Prediction: {pred_series.mean():.4f}",
                    f"Std Prediction: {pred_series.std():.4f}",
                    f"Min Prediction: {pred_series.min():.4f}",
                    f"Max Prediction: {pred_series.max():.4f}",
                ])

                if "y" in outputs_df.columns:
                    residuals = pd.to_numeric(outputs_df["y"], errors="coerce") - pred_series
                    bullets.extend([
                        f"Mean Residual: {residuals.mean():.4f}",
                        f"Std Residual: {residuals.std():.4f}",
                    ])

            slides.append({
                "type": "bullet",
                "title": "Predictions Summary",
                "bullets": bullets
            })

    return {
        "title": request.title,
        "generated_at": datetime.utcnow().isoformat(),
        "workflow_id": request.workflow_id,
        "slides": slides
    }


def _generate_html_report(results: Dict[str, Any], request: ReportRequest) -> str:
    """
    Generate HTML report.

    Returns HTML string with embedded CSS for a standalone report.
    """
    html_parts = []

    # HTML header with CSS
    html_parts.append("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            line-height: 1.6;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #065f46 0%, #064e3b 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        .header h1 {{
            margin: 0 0 10px 0;
        }}
        .header .subtitle {{
            opacity: 0.9;
            font-size: 14px;
        }}
        .section {{
            background: white;
            padding: 25px;
            margin-bottom: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .section h2 {{
            color: #333;
            border-bottom: 2px solid #047857;
            padding-bottom: 10px;
            margin-top: 0;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #f8f9fa;
            font-weight: 600;
            color: #333;
        }}
        tr:hover {{
            background-color: #f8f9fa;
        }}
        .metric {{
            display: inline-block;
            background: #ecfdf5;
            padding: 8px 15px;
            border-radius: 5px;
            margin: 5px;
        }}
        .metric-label {{
            font-weight: 600;
            color: #555;
        }}
        .metric-value {{
            color: #047857;
            font-size: 18px;
            margin-left: 5px;
        }}
        code {{
            background: #f4f4f4;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
        }}
        .footer {{
            text-align: center;
            color: #666;
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
        }}
        .print-action {{
            text-align: center;
            margin: 24px 0;
        }}
        @media print {{
            .print-action {{ display: none !important; }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{title}</h1>
        <div class="subtitle">Generated: {timestamp}</div>
        <div class="subtitle">Workflow ID: {workflow_id}</div>
    </div>
""".format(
        title=request.title,
        timestamp=datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        workflow_id=request.workflow_id
    ))

    # Summary section
    if "summary" in request.include_sections:
        metadata = results.get("metadata", {})
        model_stats = results.get("model_stats", [])

        unique_models = set()
        for stat in model_stats:
            wflow_id = stat.get("wflow_id", "")
            if wflow_id:
                unique_models.add(wflow_id)

        html_parts.append("""
    <div class="section">
        <h2>Model Summary</h2>
        <div class="metric">
            <span class="metric-label">Total Models:</span>
            <span class="metric-value">{total_models}</span>
        </div>
        <div class="metric">
            <span class="metric-label">Total Observations:</span>
            <span class="metric-value">{total_observations}</span>
        </div>
        <div class="metric">
            <span class="metric-label">CV Method:</span>
            <span class="metric-value">{cv_method}</span>
        </div>
        <div class="metric">
            <span class="metric-label">CV Folds:</span>
            <span class="metric-value">{cv_folds}</span>
        </div>
        <div class="metric">
            <span class="metric-label">Tuning Method:</span>
            <span class="metric-value">{tuning_method}</span>
        </div>
        <div class="metric">
            <span class="metric-label">Execution Time:</span>
            <span class="metric-value">{execution_time:.1f}s</span>
        </div>
    </div>
""".format(
            total_models=len(unique_models),
            total_observations=len(results.get("outputs", [])),
            cv_method=metadata.get("cv_type", "unknown"),
            cv_folds=metadata.get("cv_folds", 0),
            tuning_method=metadata.get("tuning_method", "none"),
            execution_time=_safe_float(metadata.get("execution_time_seconds"))
        ))

    # Feature importance section
    if "features" in request.include_sections:
        coefficients = results.get("coefficients", [])

        if coefficients:
            coef_df = pd.DataFrame(coefficients)

            html_parts.append("""
    <div class="section">
        <h2>Feature Importance</h2>
        <p>Top features ranked by absolute coefficient value.</p>
        <table>
            <thead>
                <tr>
                    <th>Feature</th>
                    <th>Coefficient</th>
                    <th>P-Value</th>
                </tr>
            </thead>
            <tbody>
""")

            if "term" in coef_df.columns and _coefficients_are_numeric(coef_df):
                coef_df = coef_df[coef_df["term"] != "(Intercept)"].copy()
                coef_df["estimate"] = pd.to_numeric(coef_df["estimate"], errors="coerce")
                coef_df["abs_estimate"] = coef_df["estimate"].abs()
                top_features = coef_df.nlargest(10, "abs_estimate")

                for _, row in top_features.iterrows():
                    html_parts.append(f"""
                <tr>
                    <td><code>{row['term']}</code></td>
                    <td>{_safe_float(row['estimate']):.6f}</td>
                    <td>{row.get('p_value', 'N/A')}</td>
                </tr>
""")
            else:
                for i, coef in enumerate(coefficients[:10]):
                    html_parts.append(f"""
                <tr>
                    <td>Feature {i+1}</td>
                    <td>{coef.get('estimate', 'N/A')}</td>
                    <td>{coef.get('p_value', 'N/A')}</td>
                </tr>
""")

            html_parts.append("""
            </tbody>
        </table>
    </div>
""")

    # Performance metrics section
    if "metrics" in request.include_sections:
        stats = results.get("stats", [])
        model_stats = results.get("model_stats", [])

        # Aggregate metrics by model
        metrics_by_model = {}
        for stat in (stats or model_stats):
            model_id = stat.get("model_id") or stat.get("wflow_id", "unknown")
            metric = stat.get("metric", "unknown")
            if not isinstance(metric, str):
                # A wide summary row (test_rmse, test_mae, ...) has no metric name.
                continue
            value = stat.get("value") or stat.get("mean", 0)

            if model_id not in metrics_by_model:
                metrics_by_model[model_id] = {
                    "model_id": model_id,
                    "model_type": stat.get("model", "unknown"),
                    "metrics": {}
                }

            if metric != "formula":
                metrics_by_model[model_id]["metrics"][metric] = value

        if metrics_by_model:
            html_parts.append("""
    <div class="section">
        <h2>Performance Metrics</h2>
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Type</th>
""")

            # Get all unique metrics for header
            all_metrics = set()
            for model_data in metrics_by_model.values():
                all_metrics.update(model_data["metrics"].keys())

            for metric in sorted(all_metrics):
                html_parts.append(f"                    <th>{metric}</th>\n")

            html_parts.append("""
                </tr>
            </thead>
            <tbody>
""")

            for model_id, model_data in metrics_by_model.items():
                html_parts.append(f"""
                <tr>
                    <td><code>{model_id}</code></td>
                    <td>{model_data['model_type']}</td>
""")
                for metric in sorted(all_metrics):
                    value = model_data["metrics"].get(metric, "")
                    if isinstance(value, (int, float)):
                        html_parts.append(f"                    <td>{value:.6f}</td>\n")
                    else:
                        html_parts.append(f"                    <td>{value}</td>\n")
                html_parts.append("                </tr>\n")

            html_parts.append("""
            </tbody>
        </table>
    </div>
""")

    # Predictions section
    if "predictions" in request.include_sections:
        outputs = results.get("outputs", [])

        if outputs:
            outputs_df = pd.DataFrame(outputs)

            html_parts.append("""
    <div class="section">
        <h2>Predictions Summary</h2>
""")

            pred_col, pred_series = _numeric_pred_series(outputs_df)
            if pred_col is not None:
                html_parts.append(f"""
        <div class="metric">
            <span class="metric-label">Total Predictions:</span>
            <span class="metric-value">{len(outputs_df)}</span>
        </div>
        <div class="metric">
            <span class="metric-label">Mean Prediction:</span>
            <span class="metric-value">{pred_series.mean():.4f}</span>
        </div>
        <div class="metric">
            <span class="metric-label">Std Prediction:</span>
            <span class="metric-value">{pred_series.std():.4f}</span>
        </div>
        <div class="metric">
            <span class="metric-label">Min Prediction:</span>
            <span class="metric-value">{pred_series.min():.4f}</span>
        </div>
        <div class="metric">
            <span class="metric-label">Max Prediction:</span>
            <span class="metric-value">{pred_series.max():.4f}</span>
        </div>
""")

                if "y" in outputs_df.columns:
                    residuals = pd.to_numeric(outputs_df["y"], errors="coerce") - pred_series
                    html_parts.append(f"""
        <div class="metric">
            <span class="metric-label">Mean Residual:</span>
            <span class="metric-value">{residuals.mean():.4f}</span>
        </div>
        <div class="metric">
            <span class="metric-label">Std Residual:</span>
            <span class="metric-value">{residuals.std():.4f}</span>
        </div>
""")

            # Sample predictions table
            sample_size = min(20, len(outputs_df))
            sample_df = outputs_df.head(sample_size)

            html_parts.append(f"""
        <h3>Sample Predictions (showing {sample_size} of {len(outputs_df)})</h3>
        <table>
            <thead>
                <tr>
""")
            for col in sample_df.columns[:8]:  # Limit columns for readability
                html_parts.append(f"                    <th>{col}</th>\n")
            html_parts.append("""
                </tr>
            </thead>
            <tbody>
""")

            for _, row in sample_df.iterrows():
                html_parts.append("                <tr>\n")
                for col in sample_df.columns[:8]:
                    value = row[col]
                    if isinstance(value, (int, float)):
                        html_parts.append(f"                    <td>{value:.4f}</td>\n")
                    else:
                        html_parts.append(f"                    <td>{value}</td>\n")
                html_parts.append("                </tr>\n")

            html_parts.append("""
            </tbody>
        </table>
    </div>
""")

    # Print button + Footer
    html_parts.append(f"""
    <div class="print-action">
        <button onclick="window.print()" style="padding:10px 24px;background:#10b981;color:#fff;border:none;border-radius:6px;font-size:15px;cursor:pointer">
            Download as PDF
        </button>
    </div>
    <div class="footer">
        <p>Generated by py-tidymodels Dashboard</p>
        <p>Workflow ID: {request.workflow_id}</p>
    </div>
</body>
</html>
""")

    return "".join(html_parts)


# ============================================================================
# Canonical export theme (R2 — server HTML/snapshot theme parity)
# ============================================================================
#
# The server-rendered HTML/snapshot export must match the dashboard's canonical
# emerald/slate theme: py_visualize/themes.py `emerald_dark` + the redesign
# design tokens (00_redesign_roadmap.md §2). Previously each Plotly figure used
# `template="plotly_dark"` with an ad-hoc blue-first colour list, so the exported
# charts drifted from the live UI. These constants + `_apply_export_theme()` give
# every exported figure the same paper/plot background, slate gridlines, emerald
# accents and the colour-blind-safe Okabe-Ito series colourway the frontend's
# SERIES_PALETTE uses.

# Mirrors py_visualize.themes.THEMES['emerald_dark']['colors'] (slate-900/800,
# slate-200 text, slate-700 grid) — the canonical dashboard *dark* chart theme.
EXPORT_THEME_DARK = {
    "paper": "#0f172a",      # slate-900 (page background / --background)
    "background": "#1e293b",  # slate-800 (chart surface / --surface)
    "text": "#e2e8f0",        # slate-200 (--on-surface)
    "text_muted": "#94a3b8",  # slate-400 (--muted)
    "grid": "#334155",        # slate-700 (--border)
    "zeroline": "#475569",    # slate-600 (--border-strong)
    "accent": "#10b981",      # emerald-500 (--primary fill)
    "accent_text": "#34d399",  # emerald-400 (--accent-text)
    "success": "#4ade80",     # green-400 (--success)
    "warning": "#fbbf24",     # amber-400 (--warning)
    "destructive": "#f87171",  # red-400 (--destructive)
    "legend_bg": "rgba(15, 23, 42, 0.85)",
    "hover_bg": "rgba(15, 23, 42, 0.95)",
}

# Light export variant — canonical redesign §2.1 LIGHT column (all contrast-
# verified, WCAG 2.1). Used when the export is requested with ``theme="light"``
# so a printed/light-mode export keeps emerald/slate identity with AA contrast
# (e.g. emerald is rendered as the *text*-safe emerald-700 ``#047857``, never the
# 2.54:1 emerald-500-on-white that the canonical hard rule forbids).
EXPORT_THEME_LIGHT = {
    "paper": "#f8fafc",      # slate-50 (--background light)
    "background": "#ffffff",  # white (--surface light)
    "text": "#1e293b",        # slate-800 (--on-surface light)
    "text_muted": "#475569",  # slate-600 (--on-surface-muted light, AA on white)
    "grid": "#e2e8f0",        # slate-200 (--border light)
    "zeroline": "#cbd5e1",    # slate-300 (--border-strong light)
    "accent": "#059669",      # emerald-600 (--primary light fill)
    "accent_text": "#047857",  # emerald-700 (--accent-text light, AA on white)
    "success": "#16a34a",     # green-600 (--success light)
    "warning": "#b45309",     # amber-700 (--warning light, darkened for AA on white)
    "destructive": "#dc2626",  # red-600 (--destructive light)
    "legend_bg": "rgba(248, 250, 252, 0.9)",
    "hover_bg": "rgba(255, 255, 255, 0.95)",
}

# Default export theme is dark (the canonical dashboard appearance). Back-compat
# alias: older call sites referenced ``EXPORT_THEME`` directly.
EXPORT_THEME = EXPORT_THEME_DARK

# Okabe-Ito colour-blind-safe series colourway — identical ordering to the
# frontend SERIES_PALETTE (plotTheme.ts) so exported series match the live UI.
# Theme-independent (the palette is contrast-safe on both slate and white).
EXPORT_SERIES_COLORWAY = [
    "#0072b2",  # blue
    "#e69f00",  # orange
    "#009e73",  # bluish green
    "#cc79a7",  # reddish purple
    "#56b4e9",  # sky blue
    "#d55e00",  # vermillion
    "#f0e442",  # yellow
    "#999999",  # grey
]


def _resolve_export_theme(theme=None) -> Dict[str, str]:
    """Resolve a ``theme`` name (or dict) to a concrete export-theme palette.

    Accepts ``"dark"``/``"light"`` (case-insensitive), ``None`` (→ dark, the
    canonical default), or an already-resolved palette dict (returned as-is).
    Any unrecognised name falls back to the dark theme rather than raising, so a
    bad ``theme`` query never 500s an export.
    """
    if isinstance(theme, dict):
        return theme
    if isinstance(theme, str) and theme.strip().lower() == "light":
        return EXPORT_THEME_LIGHT
    return EXPORT_THEME_DARK


def _export_series_color(i: int) -> str:
    """Series colour for index ``i`` (cycles the Okabe-Ito colourway)."""
    n = len(EXPORT_SERIES_COLORWAY)
    return EXPORT_SERIES_COLORWAY[((i % n) + n) % n]


def _apply_export_theme(fig, *, title: str, width: int, height: int, theme=None, **layout_kwargs):
    """Apply the canonical emerald/slate dashboard theme to an export figure.

    Replaces the old ``template="plotly_dark"`` + ad-hoc colours so the exported
    chart matches py_visualize emerald_dark (or its light counterpart) + the
    redesign tokens exactly. ``template="none"`` is set explicitly so the figure
    carries NO residual Plotly default template — without it Plotly silently
    attaches the ``plotly``/``plotly_white`` default whose ``#636efa``-family
    colorway would leak into the export and drift from the live UI.

    ``theme`` selects the dark (default) or light palette (see
    ``_resolve_export_theme``). ``layout_kwargs`` (axis titles, margins, a
    caller-supplied legend, etc.) are applied AFTER the theme so a caller can
    override the default legend without a duplicate-keyword clash, while still
    inheriting the themed font/colours.
    """
    t = _resolve_export_theme(theme)
    base_layout = dict(
        # Explicitly drop Plotly's default template so no #636efa-family
        # colorway / default paper colour can leak into the exported figure.
        template="none",
        title=dict(text=title, font=dict(color=t["text"], size=18)),
        paper_bgcolor=t["paper"],
        plot_bgcolor=t["background"],
        colorway=EXPORT_SERIES_COLORWAY,
        font=dict(
            family="Inter, -apple-system, system-ui, sans-serif",
            color=t["text"],
            size=12,
        ),
        legend=dict(
            font=dict(color=t["text"], size=11),
            bgcolor=t["legend_bg"],
            bordercolor=t["grid"],
            borderwidth=0,
        ),
        hoverlabel=dict(
            bgcolor=t["hover_bg"],
            font=dict(color=t["text"], family="Inter, system-ui, sans-serif"),
            bordercolor=t["accent"],
        ),
        width=width,
        height=height,
    )
    # Caller overrides (e.g. a horizontal legend) win over the themed defaults.
    base_layout.update(layout_kwargs)
    fig.update_layout(**base_layout)
    fig.update_xaxes(
        gridcolor=t["grid"],
        linecolor=t["grid"],
        zerolinecolor=t["zeroline"],
        tickfont=dict(color=t["text_muted"]),
        title_font=dict(color=t["text_muted"]),
    )
    fig.update_yaxes(
        gridcolor=t["grid"],
        linecolor=t["grid"],
        zerolinecolor=t["zeroline"],
        tickfont=dict(color=t["text_muted"]),
        title_font=dict(color=t["text_muted"]),
    )
    return fig


# ============================================================================
# Chart Generation Helpers
# ============================================================================


def _create_forecast_chart(
    results: Dict[str, Any], width: int = 900, height: int = 500, theme=None
) -> Any:
    """Create a forecast vs actuals Plotly figure."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise HTTPException(status_code=500, detail="plotly is required for chart export")

    t = _resolve_export_theme(theme)
    outputs = results.get("outputs", [])
    if not outputs:
        raise HTTPException(status_code=400, detail="No outputs available for forecast chart")

    df = pd.DataFrame(outputs)

    fig = go.Figure()

    # Group by model_id for multi-model support
    model_ids = df["model_id"].unique() if "model_id" in df.columns else ["model"]

    for i, model_id in enumerate(model_ids[:6]):
        model_df = df[df["model_id"] == model_id] if "model_id" in df.columns else df
        color = _export_series_color(i)

        # Sort by date if available
        date_col = None
        for col in ["date", "ds", "datetime"]:
            if col in model_df.columns:
                date_col = col
                break

        if date_col:
            model_df = model_df.sort_values(date_col)
            x_vals = pd.to_datetime(model_df[date_col])
        else:
            x_vals = list(range(len(model_df)))

        # Actuals (only for first model to avoid duplicates)
        if i == 0:
            actual_col = None
            for col in ["y", "actuals", "actual"]:
                if col in model_df.columns:
                    actual_col = col
                    break
            if actual_col:
                fig.add_trace(go.Scatter(
                    x=x_vals, y=model_df[actual_col],
                    mode="lines", name="Actuals",
                    line=dict(color=t["text"], width=1.5),
                ))

        # Fitted/Predictions
        pred_col = None
        for col in [".pred", "fitted", "prediction"]:
            if col in model_df.columns:
                pred_col = col
                break
        if pred_col:
            fig.add_trace(go.Scatter(
                x=x_vals, y=model_df[pred_col],
                mode="lines", name=f"Fitted ({model_id})",
                line=dict(color=color, width=2),
            ))

    _apply_export_theme(
        fig,
        title="Forecast vs Actuals",
        width=width,
        height=height,
        theme=t,
        xaxis_title="Date" if date_col else "Index",
        yaxis_title="Value",
        margin=dict(l=60, r=30, t=50, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return fig


def _create_residuals_chart(
    results: Dict[str, Any], width: int = 900, height: int = 500, theme=None
) -> Any:
    """Create a residuals diagnostic Plotly figure (2x2 grid)."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise HTTPException(status_code=500, detail="plotly is required for chart export")

    t = _resolve_export_theme(theme)
    outputs = results.get("outputs", [])
    if not outputs:
        raise HTTPException(status_code=400, detail="No outputs available for residuals chart")

    df = pd.DataFrame(outputs)

    # Compute residuals
    actual_col = pred_col = None
    for col in ["y", "actuals", "actual"]:
        if col in df.columns:
            actual_col = col
            break
    for col in [".pred", "fitted", "prediction"]:
        if col in df.columns:
            pred_col = col
            break

    if not actual_col or not pred_col:
        raise HTTPException(status_code=400, detail="Cannot compute residuals: missing actuals or predictions")

    residuals = df[actual_col] - df[pred_col]

    fig = make_subplots(rows=2, cols=2, subplot_titles=(
        "Residuals Over Time", "Residuals Distribution",
        "Residuals vs Fitted", "Q-Q Plot"
    ))

    # 1. Residuals over time
    fig.add_trace(go.Scatter(
        y=residuals, mode="markers+lines",
        marker=dict(color=t["accent"], size=3),
        line=dict(width=0.5, color=t["accent"]),
        name="Residuals", showlegend=False,
    ), row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color=t["destructive"], row=1, col=1)

    # 2. Histogram
    fig.add_trace(go.Histogram(
        x=residuals, nbinsx=30,
        marker_color=_export_series_color(0), opacity=0.7,
        name="Distribution", showlegend=False,
    ), row=1, col=2)

    # 3. Residuals vs Fitted
    fig.add_trace(go.Scatter(
        x=df[pred_col], y=residuals, mode="markers",
        marker=dict(color=t["warning"], size=4, opacity=0.6),
        name="Residuals vs Fitted", showlegend=False,
    ), row=2, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color=t["destructive"], row=2, col=1)

    # 4. Q-Q plot (approximate)
    from scipy import stats as scipy_stats
    sorted_resid = np.sort(residuals.dropna().values)
    n = len(sorted_resid)
    if n > 0:
        theoretical_quantiles = scipy_stats.norm.ppf(
            (np.arange(1, n + 1) - 0.5) / n
        )
        fig.add_trace(go.Scatter(
            x=theoretical_quantiles, y=sorted_resid, mode="markers",
            marker=dict(color=_export_series_color(3), size=4),
            name="Q-Q", showlegend=False,
        ), row=2, col=2)
        # Reference line
        min_q, max_q = theoretical_quantiles[0], theoretical_quantiles[-1]
        fig.add_trace(go.Scatter(
            x=[min_q, max_q], y=[min_q * residuals.std() + residuals.mean(),
                                  max_q * residuals.std() + residuals.mean()],
            mode="lines", line=dict(color=t["destructive"], dash="dash"),
            showlegend=False,
        ), row=2, col=2)

    _apply_export_theme(
        fig,
        title="Residual Diagnostics",
        width=width,
        height=height,
        theme=t,
        margin=dict(l=60, r=30, t=80, b=50),
        showlegend=False,
    )

    return fig


def _create_comparison_chart(
    results: Dict[str, Any], width: int = 900, height: int = 500, theme=None
) -> Any:
    """Create a model comparison bar chart."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise HTTPException(status_code=500, detail="plotly is required for chart export")

    t = _resolve_export_theme(theme)
    model_stats = results.get("model_stats", [])
    stats = results.get("stats", [])

    if not model_stats and not stats:
        raise HTTPException(status_code=400, detail="No stats available for comparison chart")

    # Aggregate metrics by model
    metrics_by_model = {}
    for stat in (model_stats or stats):
        model_id = stat.get("model_id") or stat.get("wflow_id", "unknown")
        metric = stat.get("metric", "unknown")
        if not isinstance(metric, str):
            # A wide summary row (test_rmse, test_mae, ...) has no metric name.
            continue
        value = stat.get("value") or stat.get("mean", 0)

        if model_id not in metrics_by_model:
            metrics_by_model[model_id] = {}
        if metric not in ("formula",) and isinstance(value, (int, float)):
            metrics_by_model[model_id][metric] = value

    if not metrics_by_model:
        raise HTTPException(status_code=400, detail="No numeric metrics for comparison chart")

    model_ids = list(metrics_by_model.keys())

    # Pick key metrics to display
    key_metrics = ["rmse", "mae", "rsq", "smape", "mape"]
    available_metrics = set()
    for m in metrics_by_model.values():
        available_metrics.update(m.keys())
    display_metrics = [m for m in key_metrics if m in available_metrics]
    if not display_metrics:
        display_metrics = sorted(available_metrics)[:5]

    fig = go.Figure()
    for i, metric in enumerate(display_metrics):
        values = [metrics_by_model[mid].get(metric, 0) for mid in model_ids]
        fig.add_trace(go.Bar(
            name=metric.upper(),
            x=model_ids, y=values,
            marker_color=_export_series_color(i),
        ))

    _apply_export_theme(
        fig,
        title="Model Comparison",
        width=width,
        height=height,
        theme=t,
        xaxis_title="Model",
        yaxis_title="Metric Value",
        barmode="group",
        margin=dict(l=60, r=30, t=50, b=80),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return fig


def _create_metrics_summary_chart(
    results: Dict[str, Any], width: int = 900, height: int = 500, theme=None
) -> Any:
    """Create a metrics summary heatmap."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise HTTPException(status_code=500, detail="plotly is required for chart export")

    t = _resolve_export_theme(theme)
    model_stats = results.get("model_stats", [])
    stats = results.get("stats", [])

    if not model_stats and not stats:
        raise HTTPException(status_code=400, detail="No stats available for metrics summary")

    # Build metrics matrix
    metrics_by_model = {}
    for stat in (model_stats or stats):
        model_id = stat.get("model_id") or stat.get("wflow_id", "unknown")
        metric = stat.get("metric", "unknown")
        if not isinstance(metric, str):
            # A wide summary row (test_rmse, test_mae, ...) has no metric name.
            continue
        value = stat.get("value") or stat.get("mean", 0)

        if model_id not in metrics_by_model:
            metrics_by_model[model_id] = {}
        if metric not in ("formula",) and isinstance(value, (int, float)):
            metrics_by_model[model_id][metric] = value

    if not metrics_by_model:
        raise HTTPException(status_code=400, detail="No numeric metrics for summary")

    model_ids = list(metrics_by_model.keys())
    all_metrics = set()
    for m in metrics_by_model.values():
        all_metrics.update(m.keys())
    metric_names = sorted(all_metrics)

    z = []
    for mid in model_ids:
        row = [metrics_by_model[mid].get(m, float("nan")) for m in metric_names]
        z.append(row)

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=metric_names,
        y=model_ids,
        # Emerald -> amber -> red ramp, mirroring the dashboard heatmap
        # (utils/heatmapStyles.ts: emerald best, red worst).
        colorscale=[
            [0.0, t["accent"]],
            [0.5, t["warning"]],
            [1.0, t["destructive"]],
        ],
        hoverongaps=False,
    ))

    _apply_export_theme(
        fig,
        title="Metrics Summary",
        width=width,
        height=height,
        theme=t,
        margin=dict(l=120, r=30, t=50, b=80),
    )

    return fig


def _create_feature_importance_chart(
    results: Dict[str, Any], width: int = 900, height: int = 500, theme=None
) -> Any:
    """Create a horizontal bar chart of feature importance (by coefficient magnitude)."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise HTTPException(status_code=500, detail="plotly is required for chart export")

    t = _resolve_export_theme(theme)
    coefficients = results.get("coefficients", [])
    if not coefficients:
        raise HTTPException(status_code=400, detail="No coefficients available for feature importance chart")

    coef_df = pd.DataFrame(coefficients)
    if "estimate" not in coef_df.columns or "term" not in coef_df.columns:
        raise HTTPException(status_code=400, detail="Coefficients missing 'term' or 'estimate' columns")

    coef_df = coef_df[coef_df["term"] != "(Intercept)"].copy()
    if len(coef_df) == 0:
        raise HTTPException(status_code=400, detail="No non-intercept coefficients found")

    coef_df["abs_estimate"] = coef_df["estimate"].abs()
    top = coef_df.nlargest(15, "abs_estimate").sort_values("abs_estimate", ascending=True)

    colors = [
        t["accent"] if v >= 0 else t["destructive"]
        for v in top["estimate"]
    ]

    fig = go.Figure(go.Bar(
        x=top["estimate"],
        y=top["term"],
        orientation="h",
        marker_color=colors,
    ))

    _apply_export_theme(
        fig,
        title="Feature Importance (Coefficients)",
        width=width,
        height=height,
        theme=t,
        xaxis_title="Coefficient Value",
        yaxis_title="",
        margin=dict(l=150, r=30, t=50, b=50),
    )

    return fig


def _create_coefficients_table_chart(
    results: Dict[str, Any], width: int = 900, height: int = 500, theme=None
) -> Any:
    """Create a Plotly table of model coefficients."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise HTTPException(status_code=500, detail="plotly is required for chart export")

    t = _resolve_export_theme(theme)
    coefficients = results.get("coefficients", [])
    if not coefficients:
        raise HTTPException(status_code=400, detail="No coefficients available for table")

    coef_df = pd.DataFrame(coefficients)

    # Select display columns
    display_cols = []
    for col in ["term", "estimate", "std_error", "statistic", "p_value"]:
        if col in coef_df.columns:
            display_cols.append(col)
    if not display_cols:
        display_cols = list(coef_df.columns[:5])

    header_labels = [c.replace("_", " ").title() for c in display_cols]
    cell_values = []
    for col in display_cols:
        vals = coef_df[col].tolist()
        formatted = []
        for v in vals:
            if isinstance(v, float):
                formatted.append(f"{v:.6f}")
            else:
                formatted.append(str(v) if v is not None else "")
        cell_values.append(formatted)

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=header_labels,
            fill_color=t["background"],
            font=dict(color=t["text_muted"], size=12),
            align="left",
            line_color=t["grid"],
        ),
        cells=dict(
            values=cell_values,
            fill_color=t["paper"],
            font=dict(color=t["text"], size=11),
            align="left",
            line_color=t["grid"],
        ),
    )])

    _apply_export_theme(
        fig,
        title="Model Coefficients",
        width=width,
        height=max(height, 100 + len(coef_df) * 25),
        theme=t,
        margin=dict(l=10, r=10, t=50, b=10),
    )

    return fig


def _create_metrics_table_chart(
    results: Dict[str, Any], width: int = 900, height: int = 500, theme=None
) -> Any:
    """Create a Plotly table summarizing model metrics."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise HTTPException(status_code=500, detail="plotly is required for chart export")

    t = _resolve_export_theme(theme)
    model_stats = results.get("model_stats", [])
    stats = results.get("stats", [])

    if not model_stats and not stats:
        raise HTTPException(status_code=400, detail="No stats available for metrics table")

    metrics_by_model = {}
    for stat in (model_stats or stats):
        model_id = stat.get("model_id") or stat.get("wflow_id", "unknown")
        metric = stat.get("metric", "unknown")
        if not isinstance(metric, str):
            # A wide summary row (test_rmse, test_mae, ...) has no metric name.
            continue
        value = stat.get("value") or stat.get("mean", 0)

        if model_id not in metrics_by_model:
            metrics_by_model[model_id] = {}
        if metric != "formula" and isinstance(value, (int, float)):
            metrics_by_model[model_id][metric] = value

    if not metrics_by_model:
        raise HTTPException(status_code=400, detail="No numeric metrics for table")

    model_ids = list(metrics_by_model.keys())
    all_metrics = set()
    for m in metrics_by_model.values():
        all_metrics.update(m.keys())
    sorted_metrics = sorted(all_metrics)

    header_labels = ["Model"] + [m.upper() for m in sorted_metrics]
    cell_values = [model_ids]
    for metric in sorted_metrics:
        col = []
        for mid in model_ids:
            val = metrics_by_model[mid].get(metric, "")
            if isinstance(val, (int, float)):
                col.append(f"{val:.4f}")
            else:
                col.append(str(val))
        cell_values.append(col)

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=header_labels,
            fill_color=t["background"],
            font=dict(color=t["text_muted"], size=12),
            align="left",
            line_color=t["grid"],
        ),
        cells=dict(
            values=cell_values,
            fill_color=t["paper"],
            font=dict(color=t["text"], size=11),
            align="left",
            line_color=t["grid"],
        ),
    )])

    _apply_export_theme(
        fig,
        title="Metrics Summary",
        width=width,
        height=max(height, 100 + len(model_ids) * 30),
        theme=t,
        margin=dict(l=10, r=10, t=50, b=10),
    )

    return fig


CHART_GENERATORS = {
    "forecast": _create_forecast_chart,
    "residuals": _create_residuals_chart,
    "comparison": _create_comparison_chart,
    "metrics_summary": _create_metrics_summary_chart,
    "feature_importance": _create_feature_importance_chart,
    "coefficients_table": _create_coefficients_table_chart,
    "metrics_table": _create_metrics_table_chart,
}


def _generate_dashboard_snapshot(
    results: Dict[str, Any], request: DashboardSnapshotRequest
) -> str:
    """Generate a self-contained HTML dashboard snapshot with embedded Plotly charts."""
    try:
        import plotly.io as pio
    except ImportError:
        raise HTTPException(
            status_code=500, detail="plotly is required for dashboard snapshot export"
        )

    # Resolve the export theme once. The HTML shell CSS and every embedded Plotly
    # figure are themed from the same palette so a light export is fully light
    # (page chrome + chart paper) and a dark export is fully dark — both match the
    # canonical emerald/slate identity (redesign §2.1) with AA-contrast text.
    theme_name = (getattr(request, "theme", None) or "dark")
    t = _resolve_export_theme(theme_name)
    is_light = t is EXPORT_THEME_LIGHT
    # Emerald used as a HEADER GRADIENT fill (white text on it): the canonical
    # AA-safe header is emerald-700 → -800 in BOTH themes (white-on-#047857=5.48).
    css = {
        "page_bg": t["paper"],
        "surface": t["background"],
        "text": t["text"],
        "text_muted": t["text_muted"],
        "border": t["grid"],
        # Section title text: high-contrast on the page background.
        "heading": "#f1f5f9" if not is_light else "#0f172a",
        # Emerald used as TEXT/accent must use the text-safe shade per theme
        # (emerald-700 light / emerald-400 dark) — never emerald-500-on-white.
        "accent_text": t["accent_text"],
        # Metric numbers are large/bold → emerald primary fill shade is legible.
        "metric_value": t["accent"] if is_light else "#10b981",
        # Header gradient endpoints (emerald-700 → emerald-900) + white text.
        "header_from": "#047857",
        "header_to": "#064e3b",
        "footer_text": "#64748b" if not is_light else "#94a3b8",
        "hover_tint": "rgba(16, 185, 129, 0.05)",
    }

    html_parts = []

    # HTML header with Plotly CDN and inline CSS (canonical emerald/slate theme,
    # light or dark per request.theme).
    html_parts.append("""<!DOCTYPE html>
<html lang="en" data-theme="{theme_name}">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        :root {{
            --emerald-500: #10b981;
            --emerald-600: #059669;
            --emerald-700: #047857;
            --emerald-800: #065f46;
            --emerald-900: #064e3b;
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif;
            background: {page_bg};
            color: {text};
            line-height: 1.6;
        }}
        .header {{
            background: linear-gradient(135deg, {header_from} 0%, {header_to} 100%);
            padding: 24px 32px;
            border-bottom: 1px solid rgba(16, 185, 129, 0.3);
        }}
        .header h1 {{ font-size: 24px; font-weight: 600; color: #fff; }}
        .header .subtitle {{ font-size: 13px; color: rgba(255,255,255,0.85); margin-top: 4px; }}
        .container {{ max-width: 1400px; margin: 0 auto; padding: 24px 32px; }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 32px;
        }}
        .metric-card {{
            background: {surface};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 20px;
            text-align: center;
        }}
        .metric-card .label {{ font-size: 12px; color: {text_muted}; text-transform: uppercase; letter-spacing: 0.05em; }}
        .metric-card .value {{ font-size: 28px; font-weight: 700; color: {metric_value}; margin-top: 4px; }}
        .section {{ margin-bottom: 32px; }}
        .section h2 {{
            font-size: 18px; font-weight: 600; color: {heading};
            padding-bottom: 12px; margin-bottom: 16px;
            border-bottom: 2px solid var(--emerald-700);
        }}
        .chart-container {{
            background: {surface};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 16px;
            margin-bottom: 24px;
            overflow: hidden;
        }}
        .chart-container h3 {{ color: {text_muted}; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
        }}
        th, td {{
            padding: 10px 14px;
            text-align: left;
            border-bottom: 1px solid {border};
            font-variant-numeric: tabular-nums;
        }}
        th {{
            background: {surface};
            font-weight: 600;
            color: {text_muted};
            text-transform: uppercase;
            font-size: 11px;
            letter-spacing: 0.05em;
        }}
        td {{ color: {text}; }}
        tr:hover td {{ background: {hover_tint}; }}
        .footer {{
            text-align: center;
            padding: 24px;
            color: {footer_text};
            font-size: 12px;
            border-top: 1px solid {border};
            margin-top: 40px;
        }}
        .model-table-wrapper {{
            background: {surface};
            border: 1px solid {border};
            border-radius: 12px;
            overflow: hidden;
        }}
        .data-table-wrapper {{
            background: {surface};
            border: 1px solid {border};
            border-radius: 12px;
            overflow: auto;
            max-height: 500px;
        }}
        @media print {{
            body {{ background: #fff; color: #1a1a1a; -webkit-print-color-adjust: exact; }}
            .header {{ background: #047857 !important; -webkit-print-color-adjust: exact; }}
            .metric-card {{ background: #f8f9fa; border-color: #ddd; }}
            .metric-card .value {{ color: #047857; }}
            .section h2 {{ border-color: #047857; }}
            .chart-container {{ background: #fff; border-color: #ddd; page-break-inside: avoid; }}
            .model-table-wrapper, .data-table-wrapper {{ background: #fff; border-color: #ddd; }}
            th {{ background: #f0f0f0 !important; color: #333 !important; }}
            td {{ color: #333; border-color: #ddd; }}
            .footer {{ color: #999; }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{title}</h1>
        <div class="subtitle">Generated: {timestamp} | Job ID: {job_id}</div>
    </div>
    <div class="container">
""".format(
        title=request.title,
        timestamp=datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        job_id=request.job_id,
        theme_name="light" if is_light else "dark",
        **css,
    ))

    # Summary metrics cards
    metadata = results.get("metadata", {})
    model_stats = results.get("model_stats", [])
    outputs = results.get("outputs", [])
    coefficients = results.get("coefficients", [])
    stats_data = results.get("stats", [])

    unique_models = set()
    for stat in model_stats:
        wflow_id = stat.get("wflow_id", "")
        if wflow_id:
            unique_models.add(wflow_id)

    html_parts.append('<div class="metrics-grid">')
    cards = [
        ("Models", str(len(unique_models) or "N/A")),
        ("Observations", str(len(outputs))),
        ("CV Method", str(metadata.get("cv_type", "N/A"))),
        ("CV Folds", str(metadata.get("cv_folds", "N/A"))),
        ("Tuning", str(metadata.get("tuning_method", "none"))),
        ("Exec Time", f"{_safe_float(metadata.get('execution_time_seconds')):.1f}s"),
    ]
    for label, value in cards:
        html_parts.append(f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
        </div>""")
    html_parts.append("</div>")

    # Model metrics table
    metrics_by_model = {}
    for stat in (model_stats or stats_data):
        model_id = stat.get("model_id") or stat.get("wflow_id", "unknown")
        metric = stat.get("metric", "unknown")
        if not isinstance(metric, str):
            # A wide summary row (test_rmse, test_mae, ...) has no metric name.
            continue
        value = stat.get("value") or stat.get("mean", 0)

        if model_id not in metrics_by_model:
            metrics_by_model[model_id] = {
                "model": stat.get("model", "unknown"),
            }
        if metric != "formula" and isinstance(value, (int, float)):
            metrics_by_model[model_id][metric] = value

    if metrics_by_model:
        all_metrics = set()
        for m in metrics_by_model.values():
            all_metrics.update(k for k in m.keys() if k != "model")
        sorted_metrics = sorted(all_metrics)

        html_parts.append('<div class="section"><h2>Model Performance</h2>')
        html_parts.append('<div class="model-table-wrapper"><table>')
        html_parts.append("<thead><tr><th>Model ID</th><th>Type</th>")
        for metric in sorted_metrics:
            html_parts.append(f"<th>{metric.upper()}</th>")
        html_parts.append("</tr></thead><tbody>")

        for model_id, m_data in metrics_by_model.items():
            html_parts.append(f'<tr><td>{model_id}</td><td>{m_data.get("model", "")}</td>')
            for metric in sorted_metrics:
                val = m_data.get(metric, "")
                if isinstance(val, (int, float)):
                    html_parts.append(f"<td>{val:.4f}</td>")
                else:
                    html_parts.append(f"<td>{val}</td>")
            html_parts.append("</tr>")
        html_parts.append("</tbody></table></div></div>")

    # Charts section
    if request.include_charts:
        html_parts.append('<div class="section"><h2>Charts</h2>')

        all_chart_configs = [
            ("forecast", "Forecast vs Actuals"),
            ("residuals", "Residual Diagnostics"),
            ("comparison", "Model Comparison"),
            ("metrics_summary", "Metrics Heatmap"),
            ("feature_importance", "Feature Importance"),
            ("coefficients_table", "Coefficients Table"),
            ("metrics_table", "Metrics Summary Table"),
        ]

        # Filter to requested charts, or show all if not specified
        if request.charts:
            chart_configs = [
                (ct, title) for ct, title in all_chart_configs
                if ct in request.charts
            ]
        else:
            chart_configs = all_chart_configs

        for chart_type, chart_title in chart_configs:
            try:
                gen_fn = CHART_GENERATORS[chart_type]
                # Theme each embedded figure to match the HTML shell (light/dark).
                fig = gen_fn(results, width=1200, height=500, theme=t)
                chart_html = pio.to_html(fig, full_html=False, include_plotlyjs=False)
                html_parts.append(f"""
        <div class="chart-container">
            <h3 style="font-size:14px; margin-bottom:12px;">{chart_title}</h3>
            {chart_html}
        </div>""")
            except HTTPException:
                # Skip charts that can't be generated (missing data)
                continue
            except Exception as e:
                logger.warning(f"Failed to generate {chart_type} chart: {e}")
                continue

        html_parts.append("</div>")

    # Feature importance section
    if coefficients:
        coef_df = pd.DataFrame(coefficients)
        if "term" in coef_df.columns and _coefficients_are_numeric(coef_df):
            coef_df = coef_df[coef_df["term"] != "(Intercept)"].copy()
            coef_df["estimate"] = pd.to_numeric(coef_df["estimate"], errors="coerce")
            coef_df["abs_estimate"] = coef_df["estimate"].abs()
            top_coefs = coef_df.nlargest(15, "abs_estimate")

            if len(top_coefs) > 0:
                html_parts.append('<div class="section"><h2>Top Features</h2>')
                html_parts.append('<div class="model-table-wrapper"><table>')
                html_parts.append("<thead><tr><th>Feature</th><th>Coefficient</th><th>P-Value</th></tr></thead><tbody>")
                for _, row in top_coefs.iterrows():
                    pval = row.get("p_value", "N/A")
                    if isinstance(pval, float):
                        pval = f"{pval:.6f}"
                    html_parts.append(
                        f'<tr><td>{row["term"]}</td>'
                        f'<td>{_safe_float(row["estimate"]):.6f}</td>'
                        f"<td>{pval}</td></tr>"
                    )
                html_parts.append("</tbody></table></div></div>")

    # Raw data tables (optional)
    if request.include_data and outputs:
        outputs_df = pd.DataFrame(outputs)
        sample_size = min(200, len(outputs_df))
        sample_df = outputs_df.head(sample_size)
        display_cols = [c for c in sample_df.columns[:10]]

        html_parts.append(f'<div class="section"><h2>Data (first {sample_size} rows)</h2>')
        html_parts.append('<div class="data-table-wrapper"><table>')
        html_parts.append("<thead><tr>")
        for col in display_cols:
            html_parts.append(f"<th>{col}</th>")
        html_parts.append("</tr></thead><tbody>")

        for _, row in sample_df.iterrows():
            html_parts.append("<tr>")
            for col in display_cols:
                val = row[col]
                if isinstance(val, float):
                    html_parts.append(f"<td>{val:.4f}</td>")
                else:
                    html_parts.append(f"<td>{val}</td>")
            html_parts.append("</tr>")

        html_parts.append("</tbody></table></div></div>")

    # Footer
    html_parts.append(f"""
    </div>
    <div class="footer">
        Generated by py-tidymodels Dashboard | Job: {request.job_id}
    </div>
</body>
</html>""")

    return "".join(html_parts)


# ============================================================================
# Export Endpoints
# ============================================================================


@router.post("/csv", response_class=Response)
def export_csv(request: ExportRequest) -> Response:
    """
    Export data as CSV.

    Supports both uploaded data (file_id) and workflow results (job_id).
    """
    try:
        # Try to load as uploaded data first
        try:
            df = _get_data_from_cache(request.data_id)
            filename = f"data_{request.data_id}.csv"
        except HTTPException:
            # Try to load as workflow results
            results = _load_results(request.data_id)

            # Default to outputs table
            table = request.options.get("table", "outputs")

            if table == "outputs":
                df = pd.DataFrame(results.get("outputs", []))
            elif table == "coefficients":
                df = pd.DataFrame(results.get("coefficients", []))
            elif table == "stats":
                df = pd.DataFrame(results.get("stats", []))
            elif table == "model_stats":
                df = pd.DataFrame(results.get("model_stats", []))
            else:
                raise HTTPException(status_code=400, detail=f"Unknown table: {table}")

            filename = f"{table}_{request.data_id}.csv"

        # Export to CSV
        csv_bytes = _export_to_csv(df, request.options)

        return Response(
            content=csv_bytes,
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(csv_bytes))
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"CSV export failed: {e}")
        raise HTTPException(status_code=500, detail=f"CSV export failed: {str(e)}")


@router.post("/json", response_class=Response)
def export_json(request: ExportRequest) -> Response:
    """
    Export data as JSON.

    Supports both uploaded data (file_id) and workflow results (job_id).
    """
    try:
        # Try to load as uploaded data first
        try:
            df = _get_data_from_cache(request.data_id)
            filename = f"data_{request.data_id}.json"
        except HTTPException:
            # Try to load as workflow results
            results = _load_results(request.data_id)

            # Default to outputs table
            table = request.options.get("table", "outputs")

            if table == "outputs":
                df = pd.DataFrame(results.get("outputs", []))
            elif table == "coefficients":
                df = pd.DataFrame(results.get("coefficients", []))
            elif table == "stats":
                df = pd.DataFrame(results.get("stats", []))
            elif table == "model_stats":
                df = pd.DataFrame(results.get("model_stats", []))
            else:
                raise HTTPException(status_code=400, detail=f"Unknown table: {table}")

            filename = f"{table}_{request.data_id}.json"

        # Export to JSON
        json_bytes = _export_to_json(df, request.options)

        return Response(
            content=json_bytes,
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(json_bytes))
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"JSON export failed: {e}")
        raise HTTPException(status_code=500, detail=f"JSON export failed: {str(e)}")


@router.post("/parquet", response_class=Response)
def export_parquet(request: ExportRequest) -> Response:
    """
    Export data as Parquet.

    Requires pyarrow to be installed.
    Supports both uploaded data (file_id) and workflow results (job_id).
    """
    try:
        # Try to load as uploaded data first
        try:
            df = _get_data_from_cache(request.data_id)
            filename = f"data_{request.data_id}.parquet"
        except HTTPException:
            # Try to load as workflow results
            results = _load_results(request.data_id)

            # Default to outputs table
            table = request.options.get("table", "outputs")

            if table == "outputs":
                df = pd.DataFrame(results.get("outputs", []))
            elif table == "coefficients":
                df = pd.DataFrame(results.get("coefficients", []))
            elif table == "stats":
                df = pd.DataFrame(results.get("stats", []))
            elif table == "model_stats":
                df = pd.DataFrame(results.get("model_stats", []))
            else:
                raise HTTPException(status_code=400, detail=f"Unknown table: {table}")

            filename = f"{table}_{request.data_id}.parquet"

        # Export to Parquet
        parquet_bytes = _export_to_parquet(df, request.options)

        return Response(
            content=parquet_bytes,
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(parquet_bytes))
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Parquet export failed: {e}")
        raise HTTPException(status_code=500, detail=f"Parquet export failed: {str(e)}")


@router.post("/pdf")
def export_pdf(request: ReportRequest):
    """
    Export report as PDF.

    Requires reportlab to be installed. Use the /html endpoint for a
    fully-functional standalone report export.
    """
    try:
        import reportlab  # noqa: F401
    except ImportError:
        raise HTTPException(
            status_code=501,
            detail=(
                "PDF export is not yet implemented. "
                "Use the /html endpoint for a standalone report, or /csv / /json for raw data export."
            ),
        )

    # Load workflow results and generate structured PDF data
    results = _load_results(request.workflow_id)
    report_data = _generate_pdf_report(results, request)

    # Save structured report data to disk
    filename = f"report_{request.workflow_id}.pdf.json"
    output_path = settings.RESULTS_DIR / filename

    with open(output_path, "w") as f:
        json.dump(report_data, f, indent=2, default=str)

    file_size = output_path.stat().st_size

    return ExportResult(
        filename=filename,
        content_type="application/json",
        size=file_size,
        download_url=f"/api/export/download/{filename}"
    )


@router.post("/pptx")
def export_pptx(request: ReportRequest):
    """
    Export report as PowerPoint.

    Requires python-pptx to be installed. Use the /html endpoint for a
    fully-functional standalone report export.
    """
    try:
        import pptx  # noqa: F401
    except ImportError:
        raise HTTPException(
            status_code=501,
            detail=(
                "PowerPoint export is not yet implemented. "
                "Use the /html endpoint for a standalone report, or /csv / /json for raw data export."
            ),
        )

    # Load workflow results and generate structured PPTX data
    results = _load_results(request.workflow_id)
    report_data = _generate_pptx_report(results, request)

    # Save structured report data to disk
    filename = f"report_{request.workflow_id}.pptx.json"
    output_path = settings.RESULTS_DIR / filename

    with open(output_path, "w") as f:
        json.dump(report_data, f, indent=2, default=str)

    file_size = output_path.stat().st_size

    return ExportResult(
        filename=filename,
        content_type="application/json",
        size=file_size,
        download_url=f"/api/export/download/{filename}"
    )


@router.post("/html", response_class=Response)
def export_html(request: ReportRequest) -> Response:
    """
    Export report as HTML.

    MC2: Generates a standalone HTML report that mirrors the Model Comparison
    page structure with embedded Plotly charts (as static images via Plotly CDN),
    emerald theme, and proper formatting matching the live dashboard.
    """
    try:
        # Load workflow results
        results = _load_results(request.workflow_id)

        # MC2: Use dashboard snapshot generator for better layout that mirrors
        # the Model Comparison page. Build a DashboardSnapshotRequest from the
        # ReportRequest to reuse the improved layout.
        snapshot_request = DashboardSnapshotRequest(
            job_id=request.workflow_id,
            include_charts=True,
            include_data="predictions" in request.include_sections,
            title=request.title,
            theme=getattr(request, "theme", "dark"),
        )
        html_content = _generate_dashboard_snapshot(results, snapshot_request)

        # Convert to bytes
        html_bytes = html_content.encode("utf-8")

        filename = f"report_{request.workflow_id}.html"

        return Response(
            content=html_bytes,
            media_type="text/html",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(html_bytes))
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"HTML export failed: {e}")
        raise HTTPException(status_code=500, detail=f"HTML export failed: {str(e)}")


@router.post("/dashboard-snapshot", response_class=Response)
def export_dashboard_snapshot(request: DashboardSnapshotRequest) -> Response:
    """
    Export the dashboard as a self-contained HTML snapshot.

    Generates a standalone HTML file with embedded Plotly charts,
    model summary table, metrics cards, and optional data tables.
    """
    try:
        # Load workflow results
        results = _load_results(request.job_id)
        if request.group:
            outputs = results.get("outputs") or []
            results = {
                **results,
                "outputs": [
                    row for row in outputs
                    if str(row.get("group")) == request.group
                ],
            }

        # Generate the snapshot HTML
        html_content = _generate_dashboard_snapshot(results, request)
        html_bytes = html_content.encode("utf-8")

        filename = f"dashboard_{request.job_id}.html"

        return Response(
            content=html_bytes,
            media_type="text/html",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(html_bytes)),
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Dashboard snapshot export failed: {e}")
        raise HTTPException(status_code=500, detail=f"Dashboard snapshot export failed: {str(e)}")


@router.post("/chart", response_class=Response)
def export_chart(request: ChartExportRequest) -> Response:
    """
    Export an individual chart.

    Supports forecast, residuals, comparison, and metrics_summary chart types.
    Output formats: png, svg, html.
    """
    if request.chart_type not in CHART_GENERATORS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid chart_type: {request.chart_type}. "
            f"Valid types: {', '.join(CHART_GENERATORS.keys())}",
        )

    if request.format not in ("png", "svg", "html"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid format: {request.format}. Valid formats: png, svg, html",
        )

    try:
        import plotly.io as pio
    except ImportError:
        raise HTTPException(status_code=500, detail="plotly is required for chart export")

    try:
        # Load workflow results
        results = _load_results(request.job_id)

        # Generate chart
        gen_fn = CHART_GENERATORS[request.chart_type]
        fig = gen_fn(
            results, width=request.width, height=request.height,
            theme=getattr(request, "theme", "dark"),
        )

        if request.format == "html":
            html_content = pio.to_html(fig, full_html=True, include_plotlyjs="cdn")
            content_bytes = html_content.encode("utf-8")
            media_type = "text/html"
            ext = "html"
        elif request.format in ("svg", "png"):
            # The route runs in a worker thread, so it must not change the
            # process-wide working directory: an os.chdir here (an old
            # workaround for kaleido and cwds with spaces) raced with
            # concurrent exports and could leave the server in the temp dir,
            # breaking every lookup under the relative RESULTS_DIR/UPLOAD_DIR.
            try:
                img_bytes = pio.to_image(
                    fig, format=request.format,
                    width=request.width, height=request.height,
                )
            except ValueError as exc:
                if "kaleido" in str(exc).lower() or "orca" in str(exc).lower():
                    raise HTTPException(
                        status_code=500,
                        detail=(
                            f"{request.format.upper()} export requires the kaleido package. "
                            "Install it with: pip install kaleido"
                        ),
                    )
                raise

            content_bytes = img_bytes
            if request.format == "svg":
                media_type = "image/svg+xml"
            else:
                media_type = "image/png"
            ext = request.format
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported format: {request.format}")

        # Sanitize filename: replace spaces/special chars with underscores
        safe_id = request.job_id.replace(" ", "_").replace("/", "_").replace("\\", "_")
        filename = f"{request.chart_type}_{safe_id}.{ext}"

        return Response(
            content=content_bytes,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(content_bytes)),
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chart export failed: {e}")
        raise HTTPException(status_code=500, detail=f"Chart export failed: {str(e)}")


@router.get("/download/{filename}")
def download_file(filename: str) -> Response:
    """
    Download an exported file.

    Used for PDF/PPTX structured data downloads.
    """
    try:
        # Validate filename to prevent path traversal
        validate_safe_id(filename, "filename")

        file_path = settings.RESULTS_DIR / filename
        # Ensure resolved path stays within RESULTS_DIR
        validate_path_within_directory(file_path, settings.RESULTS_DIR)

        if not file_path.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {filename}")

        # Read file content
        with open(file_path, "rb") as f:
            content = f.read()

        # Determine content type from extension
        content_type_map = {
            ".json": "application/json",
            ".pdf": "application/pdf",
            ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            ".html": "text/html",
            ".csv": "text/csv",
        }
        ext = "." + filename.rsplit(".", 1)[-1] if "." in filename else ""
        content_type = content_type_map.get(ext, "application/octet-stream")

        return Response(
            content=content,
            media_type=content_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(content))
            }
        )

    except HTTPException:
        raise
    except (FileNotFoundError, PermissionError) as e:
        logger.error(f"File access error for {filename}: {e}")
        raise HTTPException(status_code=404, detail=f"File not accessible: {filename}")
    except Exception as e:
        logger.error(f"File download failed: {e}")
        raise HTTPException(status_code=500, detail=f"File download failed: {str(e)}")


class SqlExportRequest(BaseModel):
    """Score a fitted linear workflow as SQL."""

    job_id: str = Field(..., description="Completed workflow job id")
    table: str = Field(default="input", description="Table the SELECT reads")
    dialect: str = Field(default="sqlite", description="ansi, sqlite, postgres, or duckdb")
    workflow_id: Optional[str] = Field(
        default=None, description="Key inside the fitted-workflow pickle"
    )


def _load_fitted_workflow(job_id: str, workflow_id: Optional[str]):
    """Load one WorkflowFit from the executor's joblib pickle."""
    validate_safe_id(job_id, "job_id")
    pkl_path = settings.RESULTS_DIR / f"{job_id}_fitted.pkl"
    validate_path_within_directory(pkl_path, settings.RESULTS_DIR)
    if not pkl_path.exists():
        raise HTTPException(status_code=404, detail=f"No fitted workflow for job {job_id}")
    try:
        loaded = joblib.load(pkl_path)
    except (EOFError, pickle.UnpicklingError) as exc:
        raise HTTPException(
            status_code=409,
            detail=f"The saved fit for job {job_id} is unreadable; re-run the workflow ({exc})",
        ) from exc
    if isinstance(loaded, WorkflowFit):
        return loaded
    if isinstance(loaded, dict) and loaded:
        if workflow_id:
            if workflow_id not in loaded:
                raise HTTPException(
                    status_code=404,
                    detail=f"Workflow {workflow_id} is not in job {job_id}",
                )
            chosen = loaded[workflow_id]
        else:
            chosen = next(iter(loaded.values()))
        if isinstance(chosen, WorkflowFit):
            return chosen
    raise HTTPException(status_code=400, detail="The saved fit is not a WorkflowFit")


@router.post("/sql")
def export_sql(request: SqlExportRequest) -> Dict[str, str]:
    """Return the SQL scoring query for a persisted linear workflow fit."""
    fit = _load_fitted_workflow(request.job_id, request.workflow_id)
    try:
        sql = to_sql(fit, table=request.table, dialect=request.dialect)
    except (NotImplementedError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"sql": sql, "dialect": request.dialect, "table": request.table}
