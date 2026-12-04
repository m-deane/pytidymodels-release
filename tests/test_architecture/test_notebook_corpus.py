"""Guards for the `_md` notebook corpus (R-N07 / R-N08 / R-N09 / R-N10 / R-X04)."""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MD = REPO / "_md"
README = MD / "README.md"

SEABORN_NOTEBOOKS = [
    "04_forecasting-workflowsets-grouped.ipynb",
    "04-forecasting-workflowsets-tune-cv-grouped.ipynb",
    "22_panel_regression_basics.ipynb",
    "23_panel_regression_random_slopes.ipynb",
    "24_panel_regression_workflowset.ipynb",
    "25_panel_regression_cv_tuning.ipynb",
]

CHAPTER_NOTEBOOKS = [
    "26-reconcile-hierarchical.ipynb",
    "27-story-model-storytelling.ipynb",
    "28-mlflow-experiment-tracking.ipynb",
    "29-backtest-vintage-cv.ipynb",
    "30-visualize-gallery.ipynb",
    "31-workflowsets-multi-model.ipynb",
    "32-recipe-steps-selection.ipynb",
    "33-recipe-steps-timeseries.ipynb",
    "34-recipe-steps-advanced.ipynb",
    "35-hybrid-models-overview.ipynb",
    "36-lm-gam-model.ipynb",
    "37-reconcile-advanced.ipynb",
    "38-story-time-series-reporting.ipynb",
    "39-mlflow-advanced-tracking.ipynb",
    "40-backtest-multi-model-comparison.ipynb",
    "41-visualize-grouped-forecasts.ipynb",
    "42-workflowsets-tuning-sensitivity.ipynb",
]


def _source(cell) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else src


def test_seaborn_imports_removed_from_panel_notebooks():
    for name in SEABORN_NOTEBOOKS:
        text = (MD / name).read_text(encoding="utf-8")
        assert "import seaborn" not in text, name
        assert "sns.set_style" not in text, name


def test_gdist_generator_emits_group():
    src = (MD / "__data" / "generate_gdist_fvm_synthetic.py").read_text(encoding="utf-8")
    assert "group" in src
    csv = MD / "__data" / "gdist_fvm_synthetic.csv"
    if csv.exists():
        header = csv.read_text(encoding="utf-8").splitlines()[0]
        assert "group" in header.split(",")


def test_false_chapter_labels_dropped():
    for name in CHAPTER_NOTEBOOKS:
        nb = json.loads((MD / name).read_text(encoding="utf-8"))
        first_md = next(c for c in nb["cells"] if c["cell_type"] == "markdown")
        title = _source(first_md).splitlines()[0]
        assert not re.match(r"# Chapter \d+", title), f"{name} still claims {title!r}"


def test_md_readme_extras_map_exists():
    text = README.read_text(encoding="utf-8")
    for needle in (
        "[timeseries]",
        "[interpret]",
        "[dashboard]",
        "[rl]",
        "[regime]",
        "seaborn",
        "trelliscope",
    ):
        assert needle.lower() in text.lower(), needle


def test_notebook_25_runs_group_vfold_cv():
    nb = json.loads((MD / "25_panel_regression_cv_tuning.ipynb").read_text(encoding="utf-8"))
    sources = "\n".join(_source(c) for c in nb["cells"] if c.get("cell_type") == "code")
    assert "group_vfold_cv" in sources
    assert "FUTURE FEATURE" not in sources


def test_forecast_horizon_taught_in_core_notebooks():
    for name in (
        "01-forecasting-models.ipynb",
        "02-forecasting-recipes.ipynb",
        "03-forecasting-workflows-grouped.ipynb",
        "05-forecasting-all.ipynb",
        "05-forecasting-example-fs-recipes.ipynb",
    ):
        nb = json.loads((MD / name).read_text(encoding="utf-8"))
        sources = "\n".join(_source(c) for c in nb["cells"])
        assert "forecast(horizon=" in sources, name


def test_mcp_companion_notebook_uses_lifespan_context():
    nb = json.loads((MD / "43-mcp-tools-eda.ipynb").read_text(encoding="utf-8"))
    sources = "\n".join(_source(c) for c in nb["cells"])
    code = "\n".join(_source(c) for c in nb["cells"] if c.get("cell_type") == "code")
    assert "lifespan_context" in sources
    assert "run_vintage_backtest" in sources
    assert "self.app_state" not in code
    assert "ctx.app_state" not in code


def test_pyproject_has_notebooks_extra():
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert "notebooks =" in text
    assert "nbclient" in text
