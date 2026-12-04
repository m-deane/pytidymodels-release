"""
Unified Model Card for structured model documentation.

Follows Google's Model Cards standard to provide comprehensive, auto-populated
documentation for fitted models and workflows. Supports multiple output formats
(Markdown, HTML, JSON dict) and optional MLflow artifact logging.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import json
import pandas as pd


class ModelCard:
    """Structured model documentation following Google's Model Cards standard.

    Auto-populates model details, training data info, evaluation metrics,
    and limitations from fitted model or workflow objects.

    Parameters
    ----------
    title : str, optional
        Card title. Defaults to "Model Card".

    Examples
    --------
    >>> from py_mlflow.model_card import ModelCard
    >>> card = ModelCard.from_workflow_fit(wf_fit, data=train_data)
    >>> print(card.to_markdown())
    >>> card.save("model_card.md")
    """

    def __init__(self, title: str = "Model Card"):
        self._title = title
        self._created_at = datetime.now().isoformat()

        # Standard sections
        self._model_details: Dict[str, Any] = {}
        self._intended_use: Dict[str, str] = {}
        self._training_data: Dict[str, Any] = {}
        self._evaluation: Dict[str, Any] = {}
        self._data_profile: Optional[Dict[str, Any]] = None
        self._ethical_considerations: str = (
            "Users should assess this model for fairness and bias "
            "relevant to their specific use case before deployment."
        )
        self._limitations: List[str] = []
        self._custom_sections: List[Tuple[str, str]] = []

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_model_fit(
        cls,
        model_fit: Any,
        data: Optional[pd.DataFrame] = None,
        profile: Optional[Any] = None,
        title: str = "Model Card",
    ) -> "ModelCard":
        """Create a ModelCard from a fitted ModelFit object.

        Parameters
        ----------
        model_fit : ModelFit
            A fitted model from py_parsnip.
        data : pd.DataFrame, optional
            Training data used to populate training data section.
        profile : DataProfile, optional
            A DataProfile from py_recipes.profiling for summary stats.
        title : str
            Card title.

        Returns
        -------
        ModelCard
        """
        card = cls(title=title)
        card._populate_from_model_fit(model_fit)
        if data is not None:
            card._populate_training_data(data, model_fit=model_fit)
        if profile is not None:
            card._populate_data_profile(profile)
        card._extract_evaluation(model_fit)
        card._auto_detect_limitations(model_fit, data)
        return card

    @classmethod
    def from_workflow_fit(
        cls,
        workflow_fit: Any,
        data: Optional[pd.DataFrame] = None,
        profile: Optional[Any] = None,
        title: str = "Model Card",
    ) -> "ModelCard":
        """Create a ModelCard from a fitted WorkflowFit or NestedWorkflowFit.

        Parameters
        ----------
        workflow_fit : WorkflowFit or NestedWorkflowFit
            A fitted workflow from py_workflows.
        data : pd.DataFrame, optional
            Training data used to populate training data section.
        profile : DataProfile, optional
            A DataProfile from py_recipes.profiling for summary stats.
        title : str
            Card title.

        Returns
        -------
        ModelCard
        """
        card = cls(title=title)
        card._populate_from_workflow_fit(workflow_fit)
        if data is not None:
            card._populate_training_data(data, workflow_fit=workflow_fit)
        if profile is not None:
            card._populate_data_profile(profile)
        card._extract_evaluation(workflow_fit)
        card._auto_detect_limitations(workflow_fit, data)
        return card

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_section(self, title: str, content: str) -> "ModelCard":
        """Add a custom section to the model card.

        Parameters
        ----------
        title : str
            Section heading.
        content : str
            Section body (Markdown supported).

        Returns
        -------
        ModelCard
            Self for chaining.
        """
        self._custom_sections.append((title, content))
        return self

    def to_markdown(self) -> str:
        """Render the model card as Markdown.

        Returns
        -------
        str
            Full Markdown document.
        """
        lines: List[str] = []
        lines.append(f"# {self._title}")
        lines.append("")

        # Model Details
        lines.append("## Model Details")
        lines.append("")
        lines.append(f"**Generated:** {self._created_at}")
        lines.append("")
        for key, value in self._model_details.items():
            label = key.replace("_", " ").title()
            lines.append(f"**{label}:** {value}")
            lines.append("")

        # Intended Use
        lines.append("## Intended Use")
        lines.append("")
        if self._intended_use:
            for key, value in self._intended_use.items():
                label = key.replace("_", " ").title()
                lines.append(f"**{label}:** {value}")
                lines.append("")
        else:
            lines.append("*Not specified.*")
            lines.append("")

        # Training Data
        lines.append("## Training Data")
        lines.append("")
        if self._training_data:
            for key, value in self._training_data.items():
                label = key.replace("_", " ").title()
                if isinstance(value, list):
                    lines.append(f"**{label}:** {', '.join(str(v) for v in value)}")
                elif isinstance(value, (int, float)) and key in (
                    "row_count",
                    "column_count",
                    "feature_count",
                ):
                    lines.append(f"**{label}:** {value:,}")
                else:
                    lines.append(f"**{label}:** {value}")
                lines.append("")
        else:
            lines.append("*No training data information available.*")
            lines.append("")

        # Evaluation
        lines.append("## Evaluation")
        lines.append("")
        if self._evaluation:
            metrics = self._evaluation.get("metrics", {})
            if metrics:
                lines.append("| Metric | Value |")
                lines.append("|--------|-------|")
                for metric_name, value in metrics.items():
                    if isinstance(value, float):
                        lines.append(f"| {metric_name} | {value:.4f} |")
                    else:
                        lines.append(f"| {metric_name} | {value} |")
                lines.append("")

            cv_results = self._evaluation.get("cv_results")
            if cv_results:
                lines.append("**Cross-Validation Results:**")
                lines.append("")
                lines.append(f"- Folds: {cv_results.get('n_folds', 'N/A')}")
                for metric_name, value in cv_results.get("metrics", {}).items():
                    if isinstance(value, float):
                        lines.append(f"- {metric_name}: {value:.4f}")
                    else:
                        lines.append(f"- {metric_name}: {value}")
                lines.append("")
        else:
            lines.append("*No evaluation data available.*")
            lines.append("")

        # Data Profile
        if self._data_profile:
            lines.append("## Data Profile")
            lines.append("")
            summary = self._data_profile.get("summary")
            if summary:
                n_rows = summary.get("n_rows", "N/A")
                n_rows_display = f"{n_rows:,}" if isinstance(n_rows, (int, float)) else str(n_rows)
                lines.append(f"**Rows:** {n_rows_display}")
                lines.append("")
                lines.append(f"**Columns:** {summary.get('n_cols', 'N/A')}")
                lines.append("")

            warnings_list = self._data_profile.get("warnings", [])
            if warnings_list:
                lines.append("**Warnings:**")
                lines.append("")
                for w in warnings_list:
                    lines.append(
                        f"- [{w.get('category', '')}] {w.get('column', '')}: {w.get('message', '')}"
                    )
                lines.append("")

        # Ethical Considerations
        lines.append("## Ethical Considerations")
        lines.append("")
        lines.append(self._ethical_considerations)
        lines.append("")

        # Limitations
        lines.append("## Limitations")
        lines.append("")
        if self._limitations:
            for limitation in self._limitations:
                lines.append(f"- {limitation}")
            lines.append("")
        else:
            lines.append("*No limitations auto-detected.*")
            lines.append("")

        # Custom Sections
        for section_title, section_content in self._custom_sections:
            lines.append(f"## {section_title}")
            lines.append("")
            lines.append(section_content)
            lines.append("")

        return "\n".join(lines)

    def to_html(self) -> str:
        """Render the model card as styled HTML.

        Returns
        -------
        str
            Complete HTML document string.
        """
        md = self.to_markdown()
        # Convert markdown to simple HTML
        html_body = self._markdown_to_html(md)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{self._title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         max-width: 800px; margin: 40px auto; padding: 0 20px; color: #333;
         line-height: 1.6; }}
  h1 {{ border-bottom: 2px solid #0d9488; padding-bottom: 8px; color: #0d9488; }}
  h2 {{ border-bottom: 1px solid #e5e7eb; padding-bottom: 4px; margin-top: 32px; color: #1f2937; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
  th, td {{ border: 1px solid #d1d5db; padding: 8px 12px; text-align: left; }}
  th {{ background-color: #f3f4f6; font-weight: 600; }}
  ul {{ padding-left: 20px; }}
  li {{ margin-bottom: 4px; }}
  code {{ background: #f3f4f6; padding: 2px 6px; border-radius: 3px; font-size: 0.9em; }}
  .generated {{ color: #6b7280; font-size: 0.9em; }}
</style>
</head>
<body>
{html_body}
</body>
</html>"""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the model card to a JSON-serializable dictionary.

        Returns
        -------
        dict
            All sections as a nested dictionary.
        """
        result: Dict[str, Any] = {
            "title": self._title,
            "created_at": self._created_at,
            "model_details": self._model_details,
            "intended_use": self._intended_use,
            "training_data": self._training_data,
            "evaluation": self._evaluation,
            "ethical_considerations": self._ethical_considerations,
            "limitations": self._limitations,
            "custom_sections": [{"title": t, "content": c} for t, c in self._custom_sections],
        }
        if self._data_profile is not None:
            result["data_profile"] = self._data_profile
        return result

    def save(self, path: Union[str, Path]) -> Path:
        """Save the model card to a file.

        Format is auto-detected from extension:
        - .md  -> Markdown
        - .html -> HTML
        - .json -> JSON dict

        Parameters
        ----------
        path : str or Path
            Output file path.

        Returns
        -------
        Path
            The resolved output path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        ext = path.suffix.lower()
        if ext == ".html":
            content = self.to_html()
        elif ext == ".json":
            content = json.dumps(self.to_dict(), indent=2, default=str)
        else:
            content = self.to_markdown()

        path.write_text(content, encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ModelCard":
        """Load a ModelCard from a JSON file.

        Parameters
        ----------
        path : str or Path
            Path to a JSON model card file.

        Returns
        -------
        ModelCard

        Raises
        ------
        ValueError
            If the file is not a JSON model card.
        """
        path = Path(path)
        if path.suffix.lower() != ".json":
            raise ValueError(
                f"Can only load from .json files, got '{path.suffix}'. "
                "Markdown and HTML files are not round-trippable."
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        card = cls(title=data.get("title", "Model Card"))
        card._created_at = data.get("created_at", card._created_at)
        card._model_details = data.get("model_details", {})
        card._intended_use = data.get("intended_use", {})
        card._training_data = data.get("training_data", {})
        card._evaluation = data.get("evaluation", {})
        card._data_profile = data.get("data_profile")
        card._ethical_considerations = data.get(
            "ethical_considerations", card._ethical_considerations
        )
        card._limitations = data.get("limitations", [])
        for section in data.get("custom_sections", []):
            card._custom_sections.append((section["title"], section["content"]))
        return card

    def log_to_mlflow(self, run_id: Optional[str] = None) -> None:
        """Log the model card as an MLflow artifact.

        Parameters
        ----------
        run_id : str, optional
            MLflow run ID. If None, uses the active run.

        Raises
        ------
        ImportError
            If mlflow is not installed.
        RuntimeError
            If no active MLflow run and no run_id provided.
        """
        import mlflow
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            md_path = Path(tmpdir) / "model_card.md"
            json_path = Path(tmpdir) / "model_card.json"
            self.save(md_path)
            self.save(json_path)

            if run_id:
                client = mlflow.tracking.MlflowClient()
                client.log_artifact(run_id, str(md_path), "model_card")
                client.log_artifact(run_id, str(json_path), "model_card")
            else:
                mlflow.log_artifact(str(md_path), "model_card")
                mlflow.log_artifact(str(json_path), "model_card")

    @classmethod
    def from_mlflow(cls, run_id: str) -> "ModelCard":
        """Reconstruct a ModelCard from a logged MLflow artifact.

        Parameters
        ----------
        run_id : str
            MLflow run ID that contains the model_card artifact.

        Returns
        -------
        ModelCard

        Raises
        ------
        ImportError
            If mlflow is not installed.
        FileNotFoundError
            If the model_card artifact is not found.
        """
        import mlflow

        client = mlflow.tracking.MlflowClient()
        local_dir = client.download_artifacts(run_id, "model_card")
        json_path = Path(local_dir) / "model_card.json"
        if not json_path.exists():
            raise FileNotFoundError(f"No model_card.json artifact found in run {run_id}")
        return cls.load(json_path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _populate_from_model_fit(self, model_fit: Any) -> None:
        """Extract model details from a ModelFit object."""
        spec = getattr(model_fit, "spec", None)
        if spec is not None:
            self._model_details["model_type"] = getattr(spec, "model_type", "unknown")
            self._model_details["engine"] = getattr(spec, "engine", "unknown")
            self._model_details["mode"] = getattr(spec, "mode", "unknown")

            args = getattr(spec, "args", {})
            if args:
                # Convert MappingProxyType to plain dict for serialization
                self._model_details["hyperparameters"] = dict(args)

        fit_time = getattr(model_fit, "fit_time", None)
        if fit_time is not None:
            self._model_details["fit_time_seconds"] = round(fit_time, 3)

        self._model_details["training_date"] = datetime.now().strftime("%Y-%m-%d")

        # Infer intended use from mode
        mode = self._model_details.get("mode", "unknown")
        self._intended_use["primary_use"] = self._infer_use_from_mode(mode)

    def _populate_from_workflow_fit(self, workflow_fit: Any) -> None:
        """Extract model details from a WorkflowFit or NestedWorkflowFit."""
        is_nested = hasattr(workflow_fit, "group_fits")

        if is_nested:
            self._model_details["pipeline_type"] = "NestedWorkflowFit"
            group_col = getattr(workflow_fit, "group_col", None)
            if group_col:
                self._model_details["group_column"] = group_col
            group_fits = getattr(workflow_fit, "group_fits", {})
            self._model_details["number_of_groups"] = len(group_fits)

            # Extract spec from first group
            if group_fits:
                first_fit = next(iter(group_fits.values()))
                inner_fit = getattr(first_fit, "fit", None)
                if inner_fit is not None:
                    self._populate_from_model_fit(inner_fit)
        else:
            self._model_details["pipeline_type"] = "WorkflowFit"
            inner_fit = getattr(workflow_fit, "fit", None)
            if inner_fit is not None:
                self._populate_from_model_fit(inner_fit)

            # Check for recipe preprocessing
            pre = getattr(workflow_fit, "pre", None)
            if pre is not None and hasattr(pre, "prepared_steps"):
                step_names = [type(step).__name__ for step in pre.prepared_steps]
                self._model_details["preprocessing_steps"] = step_names

        # Record formula if available
        formula = getattr(workflow_fit, "formula", None)
        if formula:
            self._model_details["formula"] = formula

    def _populate_training_data(
        self,
        data: pd.DataFrame,
        model_fit: Any = None,
        workflow_fit: Any = None,
    ) -> None:
        """Populate the training data section from a DataFrame."""
        self._training_data["row_count"] = len(data)
        self._training_data["column_count"] = len(data.columns)

        # Feature list
        feature_cols = list(data.columns)
        self._training_data["features"] = feature_cols

        # Count numeric vs categorical
        numeric_cols = data.select_dtypes(include="number").columns.tolist()
        categorical_cols = data.select_dtypes(include=["object", "category"]).columns.tolist()
        self._training_data["numeric_feature_count"] = len(numeric_cols)
        self._training_data["categorical_feature_count"] = len(categorical_cols)

        # Date range detection
        date_cols = data.select_dtypes(include=["datetime64", "datetimetz"]).columns
        if len(date_cols) > 0:
            date_col = date_cols[0]
            min_date = data[date_col].min()
            max_date = data[date_col].max()
            self._training_data["date_range"] = f"{min_date} to {max_date}"
            self._training_data["date_column"] = date_col

    def _populate_data_profile(self, profile: Any) -> None:
        """Populate the data profile section from a DataProfile object."""
        if hasattr(profile, "to_dict"):
            profile_dict = profile.to_dict()
            self._data_profile = {
                "summary": {
                    "n_rows": profile_dict.get("n_rows", 0),
                    "n_cols": profile_dict.get("n_cols", 0),
                },
                "warnings": profile_dict.get("warnings", []),
            }
        elif isinstance(profile, dict):
            self._data_profile = profile

    def _extract_evaluation(self, fit_obj: Any) -> None:
        """Extract evaluation metrics from extract_outputs() if available."""
        try:
            if hasattr(fit_obj, "extract_outputs"):
                outputs, _coefficients, stats = fit_obj.extract_outputs()
                if stats is not None and not stats.empty:
                    metrics = {}
                    if "metric" in stats.columns and "value" in stats.columns:
                        for _, row in stats.iterrows():
                            metric_name = row["metric"]
                            val = row["value"]
                            if pd.notna(val):
                                metrics[metric_name] = (
                                    round(float(val), 6) if isinstance(val, (int, float)) else val
                                )
                    elif len(stats.columns) >= 2:
                        # Fallback: use column names as metric names
                        for col in stats.columns:
                            val = stats[col].iloc[0] if len(stats) > 0 else None
                            if val is not None and pd.notna(val):
                                try:
                                    metrics[col] = round(float(val), 6)
                                except (TypeError, ValueError):
                                    metrics[col] = val
                    if metrics:
                        self._evaluation["metrics"] = metrics
        except Exception:
            # extract_outputs may fail if the model wasn't evaluated
            pass

    def _auto_detect_limitations(
        self,
        fit_obj: Any,
        data: Optional[pd.DataFrame],
    ) -> None:
        """Auto-detect potential limitations from the model and data."""
        if data is not None:
            n_rows = len(data)
            if n_rows < 100:
                self._limitations.append(
                    f"Trained on only {n_rows} rows, which may be insufficient "
                    "for robust generalization."
                )

            # Check for missing values
            total_missing = data.isnull().sum().sum()
            if total_missing > 0:
                pct = 100 * total_missing / (data.shape[0] * data.shape[1])
                self._limitations.append(
                    f"Training data contained {total_missing} missing values "
                    f"({pct:.1f}% of all cells)."
                )

            # Check for no categorical features
            cat_cols = data.select_dtypes(include=["object", "category"]).columns
            if len(cat_cols) == 0:
                self._limitations.append("No categorical features present in training data.")

        # Check mode for time series specifics
        mode = self._model_details.get("mode", "")
        model_type = self._model_details.get("model_type", "")
        if "time_series" in str(mode) or model_type in (
            "arima_reg",
            "prophet_reg",
            "exp_smoothing",
            "tbats_reg",
            "theta_reg",
            "croston_reg",
        ):
            self._limitations.append(
                "Time series model: forecast accuracy degrades at longer horizons."
            )

    @staticmethod
    def _infer_use_from_mode(mode: str) -> str:
        """Infer intended use description from model mode."""
        mapping = {
            "regression": "Numeric prediction / regression analysis",
            "classification": "Classification / categorical prediction",
            "unknown": "General-purpose modeling (mode not specified)",
        }
        return mapping.get(mode, f"Modeling ({mode})")

    @staticmethod
    def _markdown_to_html(md: str) -> str:
        """Convert simple Markdown to HTML without external dependencies."""
        import re

        lines = md.split("\n")
        html_lines: List[str] = []
        in_table = False
        in_list = False

        for line in lines:
            stripped = line.strip()

            # Close open list if needed
            if in_list and not stripped.startswith("- "):
                html_lines.append("</ul>")
                in_list = False

            # Close open table if needed
            if in_table and not stripped.startswith("|"):
                html_lines.append("</tbody></table>")
                in_table = False

            # Headings
            if stripped.startswith("# "):
                html_lines.append(f"<h1>{_escape(stripped[2:])}</h1>")
                continue
            if stripped.startswith("## "):
                html_lines.append(f"<h2>{_escape(stripped[3:])}</h2>")
                continue

            # Table separator line (skip)
            if re.match(r"^\|[-| ]+\|$", stripped):
                continue

            # Table header / rows
            if stripped.startswith("|") and stripped.endswith("|"):
                cells = [c.strip() for c in stripped.strip("|").split("|")]
                if not in_table:
                    in_table = True
                    html_lines.append("<table><thead><tr>")
                    for c in cells:
                        html_lines.append(f"<th>{_escape(c)}</th>")
                    html_lines.append("</tr></thead><tbody>")
                else:
                    html_lines.append("<tr>")
                    for c in cells:
                        html_lines.append(f"<td>{_escape(c)}</td>")
                    html_lines.append("</tr>")
                continue

            # Unordered list
            if stripped.startswith("- "):
                if not in_list:
                    in_list = True
                    html_lines.append("<ul>")
                html_lines.append(f"<li>{_inline_md(_escape(stripped[2:]))}</li>")
                continue

            # Emphasis / bold in paragraph
            if stripped:
                html_lines.append(f"<p>{_inline_md(_escape(stripped))}</p>")
            else:
                # empty line
                pass

        # Close any open tags
        if in_list:
            html_lines.append("</ul>")
        if in_table:
            html_lines.append("</tbody></table>")

        return "\n".join(html_lines)


def _escape(text: str) -> str:
    """Escape HTML special characters, preserving Markdown bold/italic markers."""
    text = text.replace("&", "&amp;")
    text = text.replace("<", "&lt;")
    text = text.replace(">", "&gt;")
    return text


def _inline_md(text: str) -> str:
    """Convert inline Markdown bold (**text**) to HTML."""
    import re

    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    return text
