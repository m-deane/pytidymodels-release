#!/usr/bin/env python3
"""Check that each public export is on its API page with a live signature.

Owned packages must list every ``__all__`` name (or, when ``__all__`` is
absent, every public name on the package) in a signature catalog on both
the Sphinx page and the markdown mirror. A callable's catalog line has to
equal ``name + str(inspect.signature(obj))``.

``py_optimize`` and ``py_sensitivity`` are reported and never failed.

    python textbook/scripts/check_api_coverage.py
    python textbook/scripts/check_api_coverage.py --write
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MD_API = REPO / "textbook" / "textbook" / "sphinx" / "api"
SITE_MD_API = REPO / "textbook-site" / "docs" / "sphinx" / "api"
RST_API = REPO / "docs" / "api"
CATALOG_START = "api-signature-catalog:start"
CATALOG_END = "api-signature-catalog:end"
FACTORY_START = "api-factory-signatures:start"
FACTORY_END = "api-factory-signatures:end"
INVENTORY_START = "api-model-inventory:start"
INVENTORY_END = "api-model-inventory:end"
READ_START = "api-read-next:start"
READ_END = "api-read-next:end"
AUTO_START = "api-autodoc-missing:start"
AUTO_END = "api-autodoc-missing:end"

# slug_md, slug_rst, title, blurb, guides (label, rst doc or None, md href or None),
# chapters (label, filename stem).
OWNED = {
    "py_core": (
        "core",
        "core",
        "py-core",
        "`py_core` sits under the other packages and imports none of them.",
        [("Core concepts", "../user_guide/concepts", "../user_guide/concepts.md")],
        [("Submodule deep dives", "37-submodule-deep-dives")],
    ),
    "py_hardhat": (
        "hardhat",
        "hardhat",
        "py-hardhat",
        "Training rows go through `mold`. `forge` applies the blueprint `mold` stored.",
        [
            ("Core concepts", "../user_guide/concepts", "../user_guide/concepts.md"),
            ("Data lineage", "../user_guide/data_lineage", None),
        ],
        [("Submodule deep dives", "37-submodule-deep-dives")],
    ),
    "py_parsnip": (
        "parsnip",
        "parsnip",
        "py-parsnip",
        "A spec is `fit`, then `predict`. Factory signatures are on the complete reference.",
        [
            ("Time series", "../user_guide/time_series", "../user_guide/time_series.md"),
        ],
        [
            ("Fitting models with parsnip", "06-fitting-models-with-parsnip"),
            ("The model catalog in depth", "36-the-model-catalog-in-depth"),
        ],
    ),
    "py_recipes": (
        "recipes",
        "recipes",
        "py-recipes",
        "Steps are methods on `Recipe`. The outcome stays out of the default selector.",
        [("Recipes", "../user_guide/recipes", "../user_guide/recipes.md")],
        [
            ("Feature engineering with recipes", "08-feature-engineering-with-recipes"),
            ("Recipe steps in depth", "35-recipe-steps-in-depth"),
        ],
    ),
    "py_rsample": (
        "rsample",
        "rsample",
        "py-rsample",
        "`initial_time_split` and `time_series_cv` take `initial`, `assess` and `slice_limit`.",
        [("Resampling", "../user_guide/resampling", "../user_guide/resampling.md")],
        [
            ("Resampling for evaluating performance", "10-resampling-for-evaluating-performance"),
            ("Purged and combinatorial CV", "91-purged-and-combinatorial-cv"),
            ("Nested cross-validation", "82-nested-cross-validation"),
        ],
    ),
    "py_workflows": (
        "workflows",
        "workflows",
        "py-workflows",
        "`fit_nested` takes `group_col`. Undersized groups are skipped unless you opt into the pooled fallback.",
        [("Workflows", "../user_guide/workflows", "../user_guide/workflows.md")],
        [("A model workflow", "07-a-model-workflow")],
    ),
    "py_workflowsets": (
        "workflowsets",
        "workflowsets",
        "py-workflowsets",
        "`WorkflowSet.from_cross` crosses preprocessors with models.",
        [("Workflows", "../user_guide/workflows", "../user_guide/workflows.md")],
        [("Screening many models", "15-screening-many-models")],
    ),
    "py_yardstick": (
        "yardstick",
        "yardstick",
        "py-yardstick",
        "Metric functions read a `.pred` column. `r_squared` is the name on the function.",
        [],
        [
            ("Judging model effectiveness", "09-judging-model-effectiveness"),
            (
                "WAPE, Gini, calibration and shared residuals",
                "95-wape-gini-calibration-and-shared-residuals",
            ),
        ],
    ),
    "py_tune": (
        "tune",
        "tune",
        "py-tune",
        "Seven tuners share one result shape. `nested_tune` scores the tune-then-select procedure on an outer split.",
        [("Tuning", "../user_guide/tuning", "../user_guide/tuning.md")],
        [
            ("Model tuning and overfitting", "12-model-tuning-and-overfitting"),
            ("Grid search", "13-grid-search"),
            ("Nested tuning with every tuner", "102-nested-tuning-with-every-tuner"),
        ],
    ),
    "py_interpret": (
        "interpret",
        "interpret",
        "py-interpret",
        "`explain` and `partial_effects` read a fitted model. Raw-path time series engines do not implement `explain_plot`.",
        [
            (
                "Interpretability",
                "../user_guide/interpretability",
                "../user_guide/interpretability.md",
            )
        ],
        [("Explaining models and predictions", "18-explaining-models-and-predictions")],
    ),
    "py_visualize": (
        "visualize",
        "visualize",
        "py-visualize",
        "Plot helpers take a fit or a frame and return a Plotly figure.",
        [("Visualization", "../user_guide/visualization", "../user_guide/visualization.md")],
        [
            (
                "Interactive visualizations and dashboards",
                "30-interactive-visualizations-and-dashboards",
            )
        ],
    ),
    "py_story": (
        "story",
        "story",
        "py-story",
        "`generate_executive_summary` defaults to the test split.",
        [("Storytelling", "../user_guide/storytelling", "../user_guide/storytelling.md")],
        [
            ("Story importance and relationships", "72-story-importance-relationships"),
            ("Story reports and narrative safety", "75-story-reports-narrative-safety"),
        ],
    ),
    "py_mlflow": (
        "mlflow",
        "mlflow",
        "py-mlflow",
        "`save_model` and `load_model` round-trip a `ModelFit` or `WorkflowFit`.",
        [("MLflow tracking", "../user_guide/mlflow_tracking", "../user_guide/mlflow_tracking.md")],
        [("Experiment tracking with MLflow", "29-experiment-tracking-with-mlflow")],
    ),
    "py_backtest": (
        "backtest",
        "backtest",
        "py-backtest",
        "`VintageCV` and `vintage_cv` take `date_column` and `group_col`. "
        "`date_col` and `group_by` still bind, and each emits a deprecation warning. "
        "Supplying both names for one setting raises `TypeError`.",
        [("Backtesting", "../user_guide/backtesting", "../user_guide/backtesting.md")],
        [
            ("Vintage backtesting", "28-vintage-backtesting"),
            ("Point-in-time backtests", "93-point-in-time-backtests"),
        ],
    ),
    "py_stacks": (
        "stacks",
        "stacks",
        "py-stacks",
        "`blend_predictions` learns weights on out-of-fold predictions.",
        [("Model stacking", "../examples/model_stacking", "../examples/model_stacking.md")],
        [
            ("Stacking out of fold", "70-stacking-out-of-fold"),
            ("Stack uncertainty and limits", "71-stack-uncertainty-and-limits"),
        ],
    ),
    "py_reconcile": (
        "reconcile",
        "reconcile",
        "py-reconcile",
        "`HierarchySpec.from_groups` takes `levels`, a list of column names.",
        [("Reconciliation", "../user_guide/reconciliation", "../user_guide/reconciliation.md")],
        [("Hierarchical reconciliation", "23-hierarchical-reconciliation")],
    ),
    "py_bayes": (
        "bayes",
        "bayes",
        "py-bayes",
        "The PyMC engines are `pymc`, `pymc_hierarchical`, and the Poisson and logistic specs.",
        [("Bayesian modeling", "../user_guide/bayesian", "../user_guide/bayesian.md")],
        [
            ("Bayesian modeling", "22-bayesian-modeling"),
            (
                "Time-varying regression and sequential Bayes update",
                "41-dynamic-reg-and-online-bayes",
            ),
        ],
    ),
    "py_causal": (
        "causal",
        "causal",
        "py-causal",
        "`causal_forest` is the econml engine. The package also exports AIPW and balance checks.",
        [],
        [("Causal inference", "26-causal-inference")],
    ),
    "py_mcp": (
        "mcp",
        "mcp",
        "py-mcp",
        "`create_server` builds the MCP server. Tool modules live under `py_mcp.tools`.",
        [
            (
                "MCP server guide",
                None,
                "../../quickstart/MCP_SERVER_GUIDE.md",
            )
        ],
        [("MCP for modelers", "44-mcp-for-modelers")],
    ),
    "py_skills_ai": (
        "skills_ai",
        "skills_ai",
        "py-skills-ai",
        "Importing `py_skills_ai` does not open a network client. `run_evals` runs the committed cases.",
        [("Claude code skills", "../user_guide/claude_code_skills", None)],
        [
            ("Using the skills", "96-using-the-skills"),
            ("How the skills are built and verified", "97-how-the-skills-are-built-and-verified"),
        ],
    ),
    "py_signals": (
        "tidysignals",
        "signals",
        "py-signals",
        "The import name is `py_signals`. `align` joins a vintaged forecast to a forward curve.",
        [
            (
                "Simulating trades from signals",
                "../examples/simulating_trades_from_signals",
                "../examples/signal_assessment.md",
            )
        ],
        [
            ("Signals core concepts", "51-signals-core-concepts"),
            ("Simulating trades from signals", "100-simulating-trades-from-signals"),
        ],
    ),
}

SEPARATE = {
    "py_optimize": ("optimize", "optimisation"),
    "py_sensitivity": ("sensitivity", "sensitivity"),
}

IMPUTE_ROLL_OLD = """``step_impute_roll``
   Rolling-window imputation for time series. Fills NaN values using
   a rolling statistic (mean, median, or last observation carried forward)
   computed over the preceding window. Useful for filling gaps in panel
   or time series data while respecting temporal order.

   Key parameters:

   - ``columns`` (List[str]): Columns to impute
   - ``window`` (int, default=3): Rolling window size
   - ``statistic`` (str, default='mean'): 'mean', 'median', or 'ffill'
"""

IMPUTE_ROLL_NEW = """``step_impute_roll``
   Rolling-window imputation for time series. The default statistic is
   ``np.nanmedian`` (the same default as R ``recipes::step_impute_roll``).
   ``center=True`` (the default) reads both sides of the gap, so later
   rows enter the fill. ``center=False`` keeps the window on earlier rows.

   Key parameters, from ``Recipe.step_impute_roll``:

   - ``columns``: Columns to impute. ``None`` selects numeric columns that contain NA
   - ``window`` (int, default=5): Window length. The step asks for an odd integer >= 3
   - ``statistic``: ``'mean'``, ``'median'``, ``'max'``, ``'min'``, a callable, or ``None`` for ``np.nanmedian``
   - ``center`` (bool, default=True): Two-sided window when True
"""


def export_names(module):
    names = getattr(module, "__all__", None)
    if isinstance(names, (list, tuple)) and len(names) > 0:
        return list(names)
    return [name for name in dir(module) if not name.startswith("_")]


def _stable(text):
    # A default of ``object()`` prints a fresh address on every process.
    return re.sub(r"<object object at 0x[0-9a-fA-F]+>", "<sentinel>", text)


def expected_tail(obj):
    try:
        return _stable(str(inspect.signature(obj)))
    except (TypeError, ValueError):
        if inspect.ismodule(obj):
            return "<module %s>" % obj.__name__
        return "<%s>" % type(obj).__name__


def catalog_entry(name, obj):
    tail = expected_tail(obj)
    head = name + tail if tail.startswith("(") else "%s %s" % (name, tail)
    doc = inspect.getdoc(obj) or ""
    summary = " ".join(doc.split())
    summary = summary.replace("`", "'")
    if len(summary) > 220:
        summary = summary[:217].rstrip() + "..."
    return head, summary


def render_catalog(module, names):
    lines = []
    for name in names:
        head, summary = catalog_entry(name, getattr(module, name))
        lines.append(head)
        if summary:
            lines.append("    " + summary)
    return "\n".join(lines) + "\n"


def _between(text, start, end):
    pattern = re.compile(
        re.escape(start) + r"(.*?)" + re.escape(end),
        re.S,
    )
    match = pattern.search(text)
    return match.group(1) if match else None


def parse_catalog(text, start, end):
    body = _between(text, start, end)
    if body is None:
        return None
    kept = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("..") or stripped.startswith("`"):
            continue
        if stripped == "::":
            continue
        kept.append(line)
    if not kept:
        return {}
    indent = min(len(line) - len(line.lstrip(" ")) for line in kept if line.strip())
    entries = {}
    for line in kept:
        dedented = line[indent:] if line.startswith(" " * indent) else line
        if not dedented.strip() or dedented.startswith(" "):
            continue
        match = re.match(r"^([A-Za-z_][\w]*)(.*)$", dedented.rstrip())
        if match:
            entries[match.group(1)] = match.group(2)
    return entries


def _paths(package):
    slug_md, slug_rst = OWNED[package][:2]
    return RST_API / ("%s.rst" % slug_rst), MD_API / ("%s.md" % slug_md)


def _token_missing(text, names):
    missing = []
    for name in names:
        if re.search(r"(?<![\w])" + re.escape(name) + r"(?![\w])", text or "") is None:
            missing.append(name)
    return missing


def factory_names():
    from py_core import list_models

    import py_parsnip

    names = [row["name"] for row in list_models()]
    for name in py_parsnip.__all__:
        obj = getattr(py_parsnip, name)
        module_name = getattr(obj, "__module__", "") or ""
        if module_name.startswith("py_parsnip.models") and name not in names:
            names.append(name)
    return names


def audit(root=None):
    root = Path(root) if root else REPO
    missing = []
    mismatches = []
    owned_count = 0
    separate = {}
    for package in OWNED:
        module = importlib.import_module(package)
        names = export_names(module)
        owned_count += len(names)
        rst_path, md_path = _paths(package)
        rst_text = rst_path.read_text(encoding="utf-8") if rst_path.exists() else ""
        md_text = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
        for label, text in (("rst", rst_text), ("md", md_text)):
            found = parse_catalog(text, CATALOG_START, CATALOG_END)
            if found is None:
                for name in names:
                    missing.append("%s %s %s (no catalog)" % (package, label, name))
                continue
            for name in names:
                obj = getattr(module, name)
                tail = expected_tail(obj)
                expected = tail if tail.startswith("(") else " " + tail
                if name not in found:
                    missing.append("%s %s %s" % (package, label, name))
                elif found[name] != expected:
                    mismatches.append(
                        "%s %s %s\n  live %s\n  doc  %s"
                        % (package, label, name, expected, found[name])
                    )
    for package, (slug_md, slug_rst) in SEPARATE.items():
        module = importlib.import_module(package)
        names = export_names(module)
        rst = (root / "docs" / "api" / ("%s.rst" % slug_rst)).read_text(encoding="utf-8")
        md = (root / "textbook" / "textbook" / "sphinx" / "api" / ("%s.md" % slug_md)).read_text(
            encoding="utf-8"
        )
        separate[package] = {
            "exports": len(names),
            "rst_absent": _token_missing(rst, names),
            "md_absent": _token_missing(md, names),
        }
    factory_mismatches = _factory_mismatches(root)
    return {
        "missing": missing,
        "mismatches": mismatches,
        "separate": separate,
        "owned_export_count": owned_count,
        "factory_mismatches": factory_mismatches,
    }


def _factory_mismatches(root):
    import py_parsnip

    problems = []
    rst = (root / "docs" / "complete_api_reference.rst").read_text(encoding="utf-8")
    md = (root / "textbook" / "textbook" / "sphinx" / "complete_api_reference.md").read_text(
        encoding="utf-8"
    )
    for label, text in (("rst", rst), ("md", md)):
        found = parse_catalog(text, FACTORY_START, FACTORY_END)
        if found is None:
            problems.append("complete reference %s has no factory catalog" % label)
            continue
        for name in factory_names():
            obj = getattr(py_parsnip, name)
            tail = expected_tail(obj)
            expected = tail if tail.startswith("(") else " " + tail
            if name not in found:
                problems.append("complete %s missing %s" % (label, name))
            elif found[name] != expected:
                problems.append("complete %s %s drifted" % (label, name))
    return problems


def _summary_line(obj):
    doc = inspect.getdoc(obj) or ""
    return " ".join(doc.split())[:220]


def pretty_call(name, obj, indent):
    signature = inspect.signature(obj)
    chunks = [str(param) for param in signature.parameters.values()]
    ret = ""
    if signature.return_annotation is not inspect.Signature.empty:
        ret = " -> " + inspect.formatannotation(signature.return_annotation)
    if not chunks:
        return "%s%s()%s" % (indent, name, ret)
    if sum(len(chunk) for chunk in chunks) < 88:
        return "%s%s(%s)%s" % (indent, name, ", ".join(chunks), ret)
    pad = indent + "    "
    inner = (",\n" + pad).join(chunks)
    return "%s%s(\n%s%s,\n%s)%s" % (indent, name, pad, inner, indent, ret)


def _replace_annotated_signature(text, name, obj):
    pattern = re.compile(
        r"^([ \t]*)" + re.escape(name) + r"\(\n(?:[ \t]+.*\n)*?[ \t]*\) -> \S+",
        re.M,
    )

    def replacer(match):
        block = match.group(0)
        if not re.search(r"^\s+[A-Za-z_][\w]*\s*:", block, re.M):
            return block
        indent = match.group(1) or "   "
        return pretty_call(name, obj, indent)

    updated, count = pattern.subn(replacer, text, count=1)
    return updated, count


def _strip_mode_kwarg(section):
    return re.sub(r"\n[ \t]*mode\s*=\s*[\"'][^\"']+[\"'],?\n", "\n", section)


def _replace_parameter_block(section, body):
    pattern = re.compile(r"\*\*Parameters:\*\*\n\n.*?(?=\n\*\*)", re.S)
    replacement = "**Parameters:**\n\n" + body.rstrip() + "\n\n"
    updated, count = pattern.subn(replacement, section, count=1)
    return updated if count else section


NAIVE_BAYES_PARAMS = """\
* ``smoothness`` (default ``None``): Smoothing parameter. The sklearn Gaussian engine reads it as ``var_smoothing``. ``None`` keeps that engine's default of 1e-9.
* ``engine`` (default ``"sklearn"``): ``sklearn.naive_bayes.GaussianNB``.
"""

PROPHET_PARAMS = """\
* ``growth`` (default ``"linear"``): ``"linear"`` or ``"logistic"``. Logistic growth needs ``cap``.
* ``changepoint_prior_scale`` (default ``None``): Flexibility of automatic changepoint selection. ``None`` is resolved at fit time. A larger float allows a more flexible trend.
* ``seasonality_prior_scale`` (default ``None``): Flexibility of seasonality. ``None`` is resolved at fit time.
* ``seasonality_mode`` (default ``"additive"``): ``"additive"`` or ``"multiplicative"``.
* ``n_changepoints`` (default ``None``): Count of potential trend changepoints. ``None`` is resolved at fit time. Prophet's own default is 25.
* ``changepoint_range`` (default ``None``): Fraction of history that may hold changepoints. ``None`` is resolved at fit time.
* ``seasonality_yearly``, ``seasonality_weekly``, ``seasonality_daily`` (default ``"auto"``): ``"auto"``, ``True``, or ``False``.
* ``cap`` (default ``None``): Upper bound for logistic growth, written onto every row.
* ``floor`` (default ``None``): Lower bound for logistic growth.
* ``engine`` (default ``"prophet"``).
"""

ETS_PARAMS = """\
* ``seasonal_period`` (default ``None``): Length of the seasonal cycle. Required when ``season`` is set.
* ``error`` (default ``"additive"``): ``"additive"`` or ``"multiplicative"``.
* ``trend`` (default ``None``): ``"additive"``, ``"multiplicative"``, or ``None``. The string ``"none"`` is stored as ``None``.
* ``season`` (default ``None``): ``"additive"``, ``"multiplicative"``, or ``None``. The string ``"none"`` is stored as ``None``.
* ``damping`` (default ``None``): Damped trend. Requires ``trend`` to be set. ``None`` is resolved at fit time.
* ``engine`` (default ``"statsmodels"``).
"""

NULL_PARAMS = """\
* ``strategy`` (default ``"mean"``): ``"mean"``, ``"median"``, or ``"last"`` on a regression outcome. Classification predicts the training mode.
* ``engine`` (default ``"parsnip"``).
"""

NAIVE_PARAMS = """\
* ``strategy`` (default ``"naive"``): ``"naive"`` (last value), ``"seasonal_naive"``, ``"drift"``, or ``"window"``.
* ``seasonal_period`` (default ``None``): Season length for ``"seasonal_naive"``.
* ``window_size`` (default ``None``): Window length for ``"window"``.
* ``engine`` (default ``"parsnip"``).
"""

PARAM_BLOCKS = {
    "naive_bayes": NAIVE_BAYES_PARAMS,
    "prophet_reg": PROPHET_PARAMS,
    "exp_smoothing": ETS_PARAMS,
    "null_model": NULL_PARAMS,
    "naive_reg": NAIVE_PARAMS,
}


def _fix_factory_section(section, name, obj):
    section, _ = _replace_annotated_signature(section, name, obj)
    try:
        params = inspect.signature(obj).parameters
    except (TypeError, ValueError):
        params = {}
    if "mode" not in params:
        section = _strip_mode_kwarg(section)
    if name in ("null_model", "naive_reg"):
        section = section.replace("(method=", "(strategy=")
        section = section.replace('method="', 'strategy="')
    if name == "prophet_reg":
        section = section.replace("yearly_seasonality", "seasonality_yearly")
        section = section.replace("weekly_seasonality", "seasonality_weekly")
        section = section.replace("daily_seasonality", "seasonality_daily")
    if name == "exp_smoothing":
        section = section.replace('error="add"', 'error="additive"')
        section = section.replace('trend="add"', 'trend="additive"')
        section = section.replace('season="add"', 'season="additive"')
        section = section.replace("damped_trend", "damping")
    if name in PARAM_BLOCKS:
        block = PARAM_BLOCKS[name]
        if (
            name == "naive_bayes"
            and section.count("`")
            and "``" not in section.split("**Parameters:**", 1)[-1][:400]
        ):
            block = block.replace("``", "`")
        elif "``smoothness``" not in section and "`smoothness`" in section:
            block = block.replace("``", "`")
        # Markdown mirror uses single backticks. Detect from the section heading style.
        if section.startswith("## ") or "\n## " in section[:80]:
            block = block.replace("``", "`")
        section = _replace_parameter_block(section, block)
    return section


def _split_factories(text, kind):
    if kind == "rst":
        pattern = r"(?=^[A-Za-z_][\w]*\(\)\n-+$)"
    else:
        pattern = r"(?=^## [A-Za-z_][\w]*\(\)\s*$)"
    return re.split(pattern, text, flags=re.M)


def _section_name(section, kind):
    if kind == "rst":
        match = re.match(r"^([A-Za-z_][\w]*)\(\)\n-+", section)
    else:
        match = re.match(r"^## ([A-Za-z_][\w]*)\(\)", section)
    return match.group(1) if match else None


def refresh_factory_prose(text, kind):
    import py_parsnip

    parts = _split_factories(text, kind)
    rebuilt = []
    for part in parts:
        name = _section_name(part, kind)
        obj = getattr(py_parsnip, name, None) if name else None
        if obj is not None and callable(obj):
            part = _fix_factory_section(part, name, obj)
        rebuilt.append(part)
    return "".join(rebuilt)


def _inventory_lines():
    from py_core import list_models

    grouped = []
    seen = {}
    for row in list_models():
        seen.setdefault(row["category"], []).append(row["name"])
    for category, names in seen.items():
        grouped.append((category, names))
    return grouped


def inventory_md():
    lines = [
        "`list_models()` returns 77 rows. One row is the deprecated `sarimax_reg`. "
        "The replacement is `arima_reg`. `chronos_reg` is exported from `py_parsnip` "
        "and is not in that catalog.",
        "",
        "The signature list at the bottom of this page is `inspect.signature` for every "
        "factory exported from a `py_parsnip.models` module, including `chronos_reg`. "
        "Where an older section and that list disagree, use the list.",
        "",
        "## Model inventory",
        "",
    ]
    for category, names in _inventory_lines():
        joined = ", ".join("`%s`" % name for name in names)
        lines.append("* **%s (%d):** %s" % (category, len(names), joined))
    lines.append("")
    lines.append("`chronos_reg` is the extra export.")
    return "\n".join(lines)


def inventory_rst():
    lines = [
        "``list_models()`` returns 77 rows. One row is the deprecated ``sarimax_reg``.",
        "The replacement is ``arima_reg``. ``chronos_reg`` is exported from ``py_parsnip``",
        "and is not in that catalog.",
        "",
        "The signature list at the bottom of this page is ``inspect.signature`` for every",
        "factory exported from a ``py_parsnip.models`` module, including ``chronos_reg``.",
        "Where an older section and that list disagree, use the list.",
        "",
        "Model inventory",
        "---------------",
        "",
    ]
    for category, names in _inventory_lines():
        joined = ", ".join("``%s``" % name for name in names)
        lines.append("* **%s (%d):** %s" % (category, len(names), joined))
    lines.append("")
    lines.append("``chronos_reg`` is the extra export.")
    return "\n".join(lines)


def _marker_block(start, end, body, kind):
    body = body.rstrip()
    if kind == "rst":
        return "..\n   %s\n\n%s\n\n..\n   %s\n" % (start, body, end)
    return "<!-- %s -->\n\n%s\n\n<!-- %s -->\n" % (start, body, end)


def _swap_marked(text, start, end, body, kind):
    block = _marker_block(start, end, body, kind)
    pattern = re.compile(
        r"(?:<!-- %s -->|%s).*?(?:<!-- %s -->|%s)\n?"
        % (re.escape(start), re.escape(start), re.escape(end), re.escape(end)),
        re.S,
    )
    if pattern.search(text):
        text = pattern.sub(block, text, count=1)
    else:
        text = text.rstrip() + "\n\n" + block
    # A previous swap could leave the comment marker stacked on itself.
    doubled = "..\n   ..\n   %s" % start
    while doubled in text:
        text = text.replace(doubled, "..\n   %s" % start)
    return text


def factory_catalog_text():
    import py_parsnip

    lines = []
    for name in factory_names():
        head, summary = catalog_entry(name, getattr(py_parsnip, name))
        lines.append(head)
        if summary:
            lines.append("    " + summary)
    return "\n".join(lines)


def _md_fence(body):
    return "```text\n%s\n```" % body.rstrip()


def _rst_literal(body):
    indented = "\n".join(("   " + line) if line else "" for line in body.rstrip().splitlines())
    return ".. code-block:: text\n\n%s" % indented


def read_next_md(package):
    _slug_md, _slug_rst, _title, blurb, guides, chapters = OWNED[package]
    lines = [blurb.replace("`", "`"), ""]
    for label, _rst, href in guides:
        if href:
            lines.append("* [%s](%s)" % (label, href))
    for label, stem in chapters:
        lines.append("* [%s](../../chapters/%s.md)" % (label, stem))
    return "\n".join(lines)


def read_next_rst(package):
    _slug_md, _slug_rst, _title, blurb, guides, chapters = OWNED[package]
    prose = blurb.replace("`", "``")
    lines = [prose, ""]
    for label, doc, _href in guides:
        if doc:
            lines.append("* :doc:`%s <%s>`" % (label, doc))
    for label, stem in chapters:
        lines.append("* Textbook chapter ``%s`` (%s)" % (stem, label))
    return "\n".join(lines)


def _autodoc_block(module, names, rst_text):
    lines = []
    for name in names:
        obj = getattr(module, name)
        qual = "%s.%s" % (module.__name__, name)
        module_name = getattr(obj, "__module__", "") or ""
        if not module_name.startswith("py_"):
            continue
        if _already_documented(rst_text, qual, name, module_name):
            continue
        if inspect.isclass(obj) and issubclass(obj, BaseException):
            kind = "autoexception"
        elif inspect.isclass(obj):
            kind = "autoclass"
        elif inspect.isroutine(obj):
            kind = "autofunction"
        elif inspect.ismodule(obj):
            kind = "automodule"
        else:
            kind = "autodata"
        lines.append(".. %s:: %s" % (kind, qual))
        if kind in ("autoclass", "autoexception"):
            # Inherited members are already documented on the base class.
            lines.append("   :no-members:")
            lines.append("   :no-inherited-members:")
        lines.append("")
    return "\n".join(lines).rstrip()


def _already_documented(rst_text, qual, name, module_name):
    if re.search(
        r"auto(?:function|class|exception|data|method|module)::\s+" + re.escape(qual) + r"\b",
        rst_text,
    ):
        return True
    if re.search(
        r"auto(?:function|class|exception|data|method)::\s+\S*\." + re.escape(name) + r"\b",
        rst_text,
    ):
        return True
    module_at = rst_text.find(".. automodule:: %s" % module_name)
    if module_at >= 0 and ":members:" in rst_text[module_at : module_at + 400]:
        return True
    return False


def _page_intro(package):
    slug_md, _slug_rst, title, blurb, _guides, _chapters = OWNED[package]
    underline = "=" * len(title)
    rst = "%s\n%s\n" % (title, underline)
    md = "# %s\n" % title
    if package == "py_hardhat":
        rst += (
            "\n.. figure:: api_hardhat_mold_forge.png\n"
            "   :alt: Train rows, mold, blueprint, forge\n\n"
            "   Training rows go through mold. Forge reads the blueprint mold stored.\n"
        )
        md += (
            "\n![Train rows, mold, blueprint, forge]"
            "(../../images/style-a/api_hardhat_mold_forge.png)\n\n"
            "Training rows go through mold. Forge reads the blueprint mold stored.\n"
        )
    rst += "\n..\n   %s\n\n%s\n\n..\n   %s\n" % (
        READ_START,
        read_next_rst(package),
        READ_END,
    )
    md += "\n<!-- %s -->\n\n## Read next\n\n%s\n\n<!-- %s -->\n" % (
        READ_START,
        read_next_md(package),
        READ_END,
    )
    return rst, md, slug_md


def ensure_page_sections(package, module, names):
    rst_path, md_path = _paths(package)
    catalog = render_catalog(module, names)
    if not rst_path.exists():
        intro, md_intro, _slug = _page_intro(package)
        auto = _autodoc_block(module, names, "")
        rst_body = intro + "\nPublic signatures\n-----------------\n\n"
        rst_body += "..\n   %s\n\n%s\n\n..\n   %s\n" % (
            CATALOG_START,
            _rst_literal(catalog),
            CATALOG_END,
        )
        if auto:
            rst_body += "\n..\n   %s\n\n%s\n\n..\n   %s\n" % (AUTO_START, auto, AUTO_END)
        rst_path.write_text(rst_body, encoding="utf-8")
        md_body = md_intro + "\n## Public signatures\n\n<!-- %s -->\n\n%s\n\n<!-- %s -->\n" % (
            CATALOG_START,
            _md_fence(catalog),
            CATALOG_END,
        )
        md_path.write_text(md_body, encoding="utf-8")
        return
    rst = rst_path.read_text(encoding="utf-8")
    md = md_path.read_text(encoding="utf-8")
    if package == "py_hardhat" and "api_hardhat_mold_forge.png" not in rst:
        figure = (
            "\n.. figure:: api_hardhat_mold_forge.png\n"
            "   :alt: Train rows, mold, blueprint, forge\n\n"
            "   Training rows go through mold. Forge reads the blueprint mold stored.\n"
        )
        rst = (
            rst.replace("Formula Safety", figure + "\nFormula Safety", 1)
            if "Formula Safety" in rst
            else rst + figure
        )
    if package == "py_hardhat" and "api_hardhat_mold_forge.png" not in md:
        figure = (
            "\n![Train rows, mold, blueprint, forge]"
            "(../../images/style-a/api_hardhat_mold_forge.png)\n\n"
            "Training rows go through mold. Forge reads the blueprint mold stored.\n"
        )
        md = figure + "\n" + md
    if READ_START not in rst:
        rst += "\nRead next\n---------\n\n..\n   %s\n\n%s\n\n..\n   %s\n" % (
            READ_START,
            read_next_rst(package),
            READ_END,
        )
    if READ_START not in md:
        md += "\n<!-- %s -->\n\n## Read next\n\n%s\n\n<!-- %s -->\n" % (
            READ_START,
            read_next_md(package),
            READ_END,
        )
    rst = _swap_marked(rst, CATALOG_START, CATALOG_END, _rst_literal(catalog), "rst")
    if "Public signatures" not in rst:
        rst = rst.replace(
            "..\n   %s" % CATALOG_START,
            "Public signatures\n-----------------\n\n..\n   %s" % CATALOG_START,
            1,
        )
    md = _swap_marked(md, CATALOG_START, CATALOG_END, _md_fence(catalog), "md")
    if "## Public signatures" not in md:
        md = md.replace(
            "<!-- %s -->" % CATALOG_START,
            "## Public signatures\n\n<!-- %s -->" % CATALOG_START,
            1,
        )
    rst_without_generated = re.sub(
        r"\.\.\n   %s.*?%s\n?" % (AUTO_START, AUTO_END),
        "",
        rst,
        flags=re.S,
    )
    auto = _autodoc_block(module, names, rst_without_generated)
    if auto:
        rst = _swap_marked(rst, AUTO_START, AUTO_END, auto, "rst")
    else:
        rst = re.sub(
            r"\n*\.\.\n   %s.*?%s\n?" % (re.escape(AUTO_START), re.escape(AUTO_END)),
            "\n",
            rst,
            flags=re.S,
        )
    rst_path.write_text(rst if rst.endswith("\n") else rst + "\n", encoding="utf-8")
    md_path.write_text(md if md.endswith("\n") else md + "\n", encoding="utf-8")


def write_complete_reference():
    rst_path = REPO / "docs" / "complete_api_reference.rst"
    md_path = REPO / "textbook" / "textbook" / "sphinx" / "complete_api_reference.md"
    rst = refresh_factory_prose(rst_path.read_text(encoding="utf-8"), "rst")
    md = refresh_factory_prose(md_path.read_text(encoding="utf-8"), "md")
    inventory_r = inventory_rst()
    inventory_m = inventory_md()
    if INVENTORY_START in rst:
        rst = _swap_marked(rst, INVENTORY_START, INVENTORY_END, inventory_r, "rst")
    else:
        old = (
            "This comprehensive reference lists all 55 model types with detailed "
            "parameter documentation, available engines, and usage examples.\n"
        )
        block = "..\n   %s\n\n%s\n\n..\n   %s\n" % (INVENTORY_START, inventory_r, INVENTORY_END)
        if old in rst:
            rst = rst.replace(old, block + "\n", 1)
        else:
            rst = block + "\n" + rst
    if "api/core" not in rst:
        rst += "\n.. toctree::\n   :hidden:\n\n   api/core\n   api/skills_ai\n   api/signals\n"
    rst = _swap_marked(rst, FACTORY_START, FACTORY_END, _rst_literal(factory_catalog_text()), "rst")
    if "Factory signatures" not in rst:
        rst = rst.replace(
            "..\n   %s" % FACTORY_START,
            "Factory signatures\n------------------\n\n..\n   %s" % FACTORY_START,
            1,
        )
    md_comment = (
        "<!-- Maintained with docs/complete_api_reference.rst. "
        "textbook/scripts/sync_sphinx_to_mkdocs.py is not in the repo, "
        "so this mirror is updated by hand. -->\n"
    )
    md = re.sub(r"^<!--.*?-->\n", md_comment, md, count=1, flags=re.S)
    if INVENTORY_START in md:
        md = _swap_marked(md, INVENTORY_START, INVENTORY_END, inventory_m, "md")
    else:
        md = re.sub(
            r"This page documents \*\*all 57.*?(?=\n# Linear)",
            "<!-- %s -->\n\n%s\n\n<!-- %s -->\n\n" % (INVENTORY_START, inventory_m, INVENTORY_END),
            md,
            count=1,
            flags=re.S,
        )
    md = _swap_marked(md, FACTORY_START, FACTORY_END, _md_fence(factory_catalog_text()), "md")
    if "## Factory signatures" not in md:
        md = md.replace(
            "<!-- %s -->" % FACTORY_START,
            "## Factory signatures\n\n<!-- %s -->" % FACTORY_START,
            1,
        )
    rst_path.write_text(rst if rst.endswith("\n") else rst + "\n", encoding="utf-8")
    md_path.write_text(md if md.endswith("\n") else md + "\n", encoding="utf-8")


def write_hardhat_figure():
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from textbook.ddods_styling_guide import flow_diagram, save

    figure = flow_diagram(
        [
            {"label": "train rows", "sub": "formula + frame", "color": "blue"},
            {"label": "mold", "sub": "fit the blueprint", "color": "amber"},
            {"label": "blueprint", "sub": "levels, order", "color": "lavender"},
            {"label": "forge", "sub": "new rows", "color": "mint"},
        ],
        title="Mold once, forge the rest",
        footnote="mold() stores the blueprint. forge() applies it.",
    )
    out = REPO / "textbook" / "textbook" / "images" / "style-a"
    save(figure, "api_hardhat_mold_forge", out, formats=("png",))
    shutil.copyfile(out / "api_hardhat_mold_forge.png", RST_API / "api_hardhat_mold_forge.png")


def write_all():
    recipes = RST_API / "recipes.rst"
    text = recipes.read_text(encoding="utf-8")
    if IMPUTE_ROLL_OLD in text:
        recipes.write_text(text.replace(IMPUTE_ROLL_OLD, IMPUTE_ROLL_NEW, 1), encoding="utf-8")
    write_hardhat_figure()
    for package in OWNED:
        module = importlib.import_module(package)
        ensure_page_sections(package, module, export_names(module))
    write_complete_reference()
    _mirror_site()


def _mirror_site():
    if not SITE_MD_API.exists():
        return
    for path in MD_API.glob("*.md"):
        if path.name in ("optimize.md", "sensitivity.md"):
            continue
        shutil.copyfile(path, SITE_MD_API / path.name)
    complete = REPO / "textbook" / "textbook" / "sphinx" / "complete_api_reference.md"
    dest = REPO / "textbook-site" / "docs" / "sphinx" / "complete_api_reference.md"
    if dest.parent.exists():
        shutil.copyfile(complete, dest)


def _print_report(report):
    print("owned exports: %d" % report["owned_export_count"])
    print("owned missing: %d" % len(report["missing"]))
    for row in report["missing"][:40]:
        print("  ", row)
    print("owned signature mismatches: %d" % len(report["mismatches"]))
    for row in report["mismatches"][:20]:
        print(row)
    print("factory mismatches: %d" % len(report["factory_mismatches"]))
    for row in report["factory_mismatches"][:20]:
        print("  ", row)
    for package, info in report["separate"].items():
        print(
            "%s exports=%d rst_absent=%d md_absent=%d"
            % (package, info["exports"], len(info["rst_absent"]), len(info["md_absent"]))
        )
        if info["rst_absent"]:
            print("  rst:", ", ".join(info["rst_absent"]))
        if info["md_absent"]:
            print("  md:", ", ".join(info["md_absent"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="refresh catalogs from inspect.signature"
    )
    args = parser.parse_args(argv)
    if args.write:
        write_all()
    report = audit(REPO)
    _print_report(report)
    failed = report["missing"] or report["mismatches"] or report["factory_mismatches"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
