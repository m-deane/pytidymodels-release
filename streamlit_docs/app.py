"""
Tidy Modeling with py-tidymodels -- Streamlit Documentation App

A unified interface for browsing textbook chapters and quickstart guides.
Run with: streamlit run app.py
"""

import os
import re
from collections import OrderedDict

import streamlit as st

# ---------------------------------------------------------------------------
# Path configuration
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Try local dev path first (streamlit_docs/ sibling to textbook/), then HF path (same dir)
_tb_candidates = [
    os.path.join(BASE_DIR, "..", "textbook", "textbook"),
    os.path.join(BASE_DIR, "textbook", "textbook"),
]
TEXTBOOK_DIR = next((p for p in _tb_candidates if os.path.isdir(p)), _tb_candidates[0])

_docs_candidates = [
    os.path.join(BASE_DIR, "..", "docs"),
    os.path.join(BASE_DIR, "docs"),
]
DOCS_DIR = next((p for p in _docs_candidates if os.path.isdir(p)), _docs_candidates[0])

CHAPTERS_DIR = os.path.join(TEXTBOOK_DIR, "chapters")
QUICKSTART_DIR = os.path.join(TEXTBOOK_DIR, "quickstart")

# ---------------------------------------------------------------------------
# Navigation structure -- mirrors mkdocs.yml
# ---------------------------------------------------------------------------

NAVIGATION = OrderedDict(
    [
        ("Home", "index.md"),
        ("Parity API homes", "parity-homes.md"),
        (
            "Visual Teaching",
            OrderedDict(
                [
                    ("Visual Atlas", "visual-atlas.md"),
                    ("DDODS style preview", "style-preview/ddods-style-examples.md"),
                    ("Asset index", "CHAPTER_ASSETS.md"),
                    ("Subject-matter gaps", "subject-matter-gaps.md"),
                ]
            ),
        ),
        (
            "Part I - Foundations and data",
            OrderedDict(
                [
                    (
                        "1. Software for Modeling",
                        "chapters/01-software-for-modeling.md",
                    ),
                    (
                        "2. A Python Data Science Primer",
                        "chapters/02-a-python-data-science-primer.md",
                    ),
                    (
                        "3. Review of Python Modeling Fundamentals",
                        "chapters/03-review-of-python-modeling-fundamentals.md",
                    ),
                    (
                        "4. The Ames Housing Data",
                        "chapters/04-the-ames-housing-data.md",
                    ),
                    (
                        "5. Spending Our Data",
                        "chapters/05-spending-our-data.md",
                    ),
                ]
            ),
        ),
        (
            "Part II - Building a model",
            OrderedDict(
                [
                    (
                        "6. Fitting Models with Parsnip",
                        "chapters/06-fitting-models-with-parsnip.md",
                    ),
                    (
                        "7. A Model Workflow",
                        "chapters/07-a-model-workflow.md",
                    ),
                    (
                        "8. Feature Engineering with Recipes",
                        "chapters/08-feature-engineering-with-recipes.md",
                    ),
                    (
                        "17. Encoding Categorical Data",
                        "chapters/17-encoding-categorical-data.md",
                    ),
                    (
                        "16. Dimensionality Reduction",
                        "chapters/16-dimensionality-reduction.md",
                    ),
                ]
            ),
        ),
        (
            "Part III - Judging, resampling and tuning",
            OrderedDict(
                [
                    (
                        "9. Judging Model Effectiveness",
                        "chapters/09-judging-model-effectiveness.md",
                    ),
                    (
                        "79. Curves for judging a regression",
                        "chapters/79-curves-for-judging-a-regression.md",
                    ),
                    (
                        "85. Diagnostic plots and residual tests",
                        "chapters/85-diagnostic-plots-and-residual-tests.md",
                    ),
                    (
                        "95. WAPE, Gini, calibration and shared residuals",
                        "chapters/95-wape-gini-calibration-and-shared-residuals.md",
                    ),
                    (
                        "10. Resampling for Evaluating Performance",
                        "chapters/10-resampling-for-evaluating-performance.md",
                    ),
                    (
                        "11. Comparing Models with Resampling",
                        "chapters/11-comparing-models-with-resampling.md",
                    ),
                    (
                        "12. Model Tuning and Overfitting",
                        "chapters/12-model-tuning-and-overfitting.md",
                    ),
                    (
                        "13. Grid Search",
                        "chapters/13-grid-search.md",
                    ),
                    (
                        "14. Iterative Search",
                        "chapters/14-iterative-search.md",
                    ),
                    (
                        "15. Screening Many Models",
                        "chapters/15-screening-many-models.md",
                    ),
                    (
                        "82. Nested cross-validation",
                        "chapters/82-nested-cross-validation.md",
                    ),
                    (
                        "83. Predicting sub-models with multi_predict",
                        "chapters/83-predicting-sub-models-with-multi-predict.md",
                    ),
                    (
                        "91. Purged, combinatorial and walk-forward resampling for panels",
                        "chapters/91-purged-and-combinatorial-cv.md",
                    ),
                ]
            ),
        ),
        (
            "Part IV - Uncertainty and combining forecasts",
            OrderedDict(
                [
                    (
                        "19. When Should You Trust Predictions?",
                        "chapters/19-when-should-you-trust-predictions.md",
                    ),
                    (
                        "45. Quantile Intervals vs Conformal Prediction",
                        "chapters/45-quantile-vs-conformal.md",
                    ),
                    (
                        "39. Panel Recipe Guards and Interval Metrics",
                        "chapters/39-panel-guards-and-interval-metrics.md",
                    ),
                    (
                        "43. The Hybrid Residual-Correction Family",
                        "chapters/43-hybrid-residual-correction.md",
                    ),
                    (
                        "38. Residual Boosting and Multi-Objective Ranking",
                        "chapters/38-residual-boosting-and-ranking.md",
                    ),
                    (
                        "49. Evaluating a Forecast by the Decision It Drives",
                        "chapters/49-evaluating-by-the-decision.md",
                    ),
                ]
            ),
        ),
        (
            "Part V - Time series, panels and hierarchy",
            OrderedDict(
                [
                    (
                        "21. Time Series Forecasting",
                        "chapters/21-time-series-forecasting.md",
                    ),
                    (
                        "40. Special Time Series and Sparse Models",
                        "chapters/40-special-ts-and-sparse-models.md",
                    ),
                    (
                        "41. Time-Varying Regression and Sequential Bayes Update",
                        "chapters/41-dynamic-reg-and-online-bayes.md",
                    ),
                    (
                        "22. Bayesian Modeling",
                        "chapters/22-bayesian-modeling.md",
                    ),
                    (
                        "24. Panel Data and Nested Modeling",
                        "chapters/24-panel-data-and-nested-modeling.md",
                    ),
                    (
                        "23. Hierarchical Reconciliation",
                        "chapters/23-hierarchical-reconciliation.md",
                    ),
                    (
                        "28. Vintage Backtesting",
                        "chapters/28-vintage-backtesting.md",
                    ),
                    (
                        "31. Financial Time Series Analysis",
                        "chapters/31-financial-time-series-analysis.md",
                    ),
                    (
                        "80. Volatility and cross-commodity correlation",
                        "chapters/80-volatility-and-cross-commodity-correlation.md",
                    ),
                ]
            ),
        ),
        (
            "Part VI - Explaining, causality and reporting",
            OrderedDict(
                [
                    (
                        "18. Explaining Models and Predictions",
                        "chapters/18-explaining-models-and-predictions.md",
                    ),
                    (
                        "81. Rule models and readable rules",
                        "chapters/81-rule-models-and-readable-rules.md",
                    ),
                    (
                        "26. Causal Inference",
                        "chapters/26-causal-inference.md",
                    ),
                    (
                        "46. Classification with parsnip and yardstick",
                        "chapters/46-classification-workflows.md",
                    ),
                ]
            ),
        ),
        (
            "Part VII - Feature selection",
            OrderedDict(
                [
                    (
                        "25. Advanced Feature Selection",
                        "chapters/25-advanced-feature-selection.md",
                    ),
                    (
                        "33. Genetic Algorithm Feature Selection",
                        "chapters/33-genetic-algorithm-feature-selection.md",
                    ),
                    (
                        "47. Feature Selection Playbook",
                        "chapters/47-feature-selection-playbook.md",
                    ),
                    (
                        "86. Filter scores, retained predictors and supervised-step safety",
                        "chapters/86-filter-scores-and-supervised-step-safety.md",
                    ),
                ]
            ),
        ),
        (
            "Part VIII - Operating the stack",
            OrderedDict(
                [
                    (
                        "32. Production Workflows",
                        "chapters/32-production-workflows.md",
                    ),
                    (
                        "29. Experiment Tracking with MLflow",
                        "chapters/29-experiment-tracking-with-mlflow.md",
                    ),
                    (
                        "30. Interactive Visualizations and Dashboards",
                        "chapters/30-interactive-visualizations-and-dashboards.md",
                    ),
                    (
                        "42. Approve-Gated Operator Sessions",
                        "chapters/42-approve-gated-operator-sessions.md",
                    ),
                    (
                        "44. Driving the Stack from an MCP Host",
                        "chapters/44-mcp-for-modelers.md",
                    ),
                    (
                        "48. Agentic Workflows",
                        "chapters/48-agentic-workflows.md",
                    ),
                ]
            ),
        ),
        (
            "Part IX - Reference",
            OrderedDict(
                [
                    (
                        "35. The Recipe Step Reference In Depth",
                        "chapters/35-recipe-steps-in-depth.md",
                    ),
                    (
                        "36. The Model Catalog In Depth",
                        "chapters/36-the-model-catalog-in-depth.md",
                    ),
                    (
                        "37. Submodule Deep Dives",
                        "chapters/37-submodule-deep-dives.md",
                    ),
                    (
                        "90. The py-tidymodels skills repository",
                        "chapters/90-pytidymodels-skills-standalone.md",
                    ),
                    (
                        "96. Using the py-tidymodels skills",
                        "chapters/96-using-the-skills.md",
                    ),
                    (
                        "97. How the skills are built and verified",
                        "chapters/97-how-the-skills-are-built-and-verified.md",
                    ),
                    (
                        "105. What the skills can do, and when to use them",
                        "chapters/105-what-the-skills-can-do.md",
                    ),
                    (
                        "98. Likelihood encodings, sparse PCA and UMAP",
                        "chapters/98-likelihood-encodings-and-embeddings.md",
                    ),
                    (
                        "99. Building an optimisation step by step with opt_spec",
                        "chapters/99-the-opt-spec-verb-api.md",
                    ),
                    (
                        "100. Simulating trades from a signal panel",
                        "chapters/100-simulating-trades-from-signals.md",
                    ),
                    (
                        "101. Calibrators, the Diebold-Mariano test and metrics you cannot rank by",
                        "chapters/101-calibrators-forecast-comparison-and-unrankable-metrics.md",
                    ),
                    (
                        "102. Nested tuning with the genetic, racing and annealing tuners",
                        "chapters/102-nested-tuning-with-every-tuner.md",
                    ),
                    (
                        "103. One recursive forecaster for many series, and causal one-step volatility",
                        "chapters/103-multi-series-recursion-and-causal-volatility.md",
                    ),
                    (
                        "104. Model cards, monitoring data and the overlap plot",
                        "chapters/104-model-cards-monitoring-data-and-overlap.md",
                    ),
                ]
            ),
        ),
        (
            "Part X - Signals",
            OrderedDict(
                [
                    (
                        "51. Signals: Core Concepts",
                        "chapters/51-signals-core-concepts.md",
                    ),
                    (
                        "52. Assessing Signals: Timing and Vintage",
                        "chapters/52-signal-assessment-timing-and-vintage.md",
                    ),
                    (
                        "53. Commodity Signals: Refinery Margins and Natural Gas",
                        "chapters/53-commodity-signals-refinery-and-gas.md",
                    ),
                    (
                        "54. Commodity Signals: Corn, Copper and the PSV-TTF Spread",
                        "chapters/54-commodity-signals-grains-metals-and-spreads.md",
                    ),
                    (
                        "55. Bayesian Convergence Probability and Panel Operations",
                        "chapters/55-bayesian-convergence-and-panel-operations.md",
                    ),
                    (
                        "76. Signals from a workflow",
                        "chapters/76-signals-from-a-workflow.md",
                    ),
                    (
                        "77. Pictures of a signal panel",
                        "chapters/77-signals-plots-and-plot-config.md",
                    ),
                    (
                        "78. Carry, half-life and overlapping horizons",
                        "chapters/78-signals-carry-half-life-and-inference.md",
                    ),
                    (
                        "92. Cross-Sectional Ranks, Rank IC and Strategy-Return Metrics",
                        "chapters/92-ranking-signals-and-scoring-strategies.md",
                    ),
                    (
                        "93. Point-in-time backtests: unpublished predictors, fills and panel guards",
                        "chapters/93-point-in-time-backtests.md",
                    ),
                    (
                        "94. Tuning controls and selection steps",
                        "chapters/94-tuning-controls-and-selection-steps.md",
                    ),
                ]
            ),
        ),
        (
            "Part XI - Prescriptive optimisation",
            OrderedDict(
                [
                    (
                        "50. Choosing inputs for a fitted model",
                        "chapters/50-prescriptive-optimisation.md",
                    ),
                    (
                        "56. Integer, categorical and fixed inputs",
                        "chapters/56-optimisation-input-types.md",
                    ),
                    (
                        "57. Linear and callable constraints",
                        "chapters/57-optimisation-constraints.md",
                    ),
                    (
                        "58. Exact solvers and search",
                        "chapters/58-optimisation-exact-vs-search.md",
                    ),
                    (
                        "59. Expected signs and sign checks",
                        "chapters/59-optimisation-expected-signs.md",
                    ),
                    (
                        "60. Per-refinery decisions with nested fits",
                        "chapters/60-optimisation-nested-groups.md",
                    ),
                    (
                        "61. Margin against sulphur with desirability",
                        "chapters/61-optimisation-desirability.md",
                    ),
                    (
                        "62. Refusals, extrapolation and what an optimum means",
                        "chapters/62-optimisation-refusals-and-limits.md",
                    ),
                    (
                        "84. Planning a decision path over a horizon and sharing a budget",
                        "chapters/84-optimising-a-decision-path.md",
                    ),
                    (
                        "87. Planning a refinery over a horizon",
                        "chapters/87-optimising-a-refinery-over-a-horizon.md",
                    ),
                    (
                        "88. Gas pipeline location spreads",
                        "chapters/88-gas-pipeline-location-spreads.md",
                    ),
                    (
                        "89. Gas storage injection and withdrawal",
                        "chapters/89-gas-storage-injection-and-withdrawal.md",
                    ),
                ]
            ),
        ),
        (
            "Part XII - Sensitivity analysis",
            OrderedDict(
                [
                    (
                        "34. Sensitivity analysis: how a fitted model responds to its inputs",
                        "chapters/34-sensitivity-analysis.md",
                    ),
                    (
                        "63. Effect curves: partial dependence, ICE and ALE",
                        "chapters/63-sensitivity-effect-curves.md",
                    ),
                    (
                        "64. Shocks, tornadoes and elasticities",
                        "chapters/64-sensitivity-shocks-and-scenarios.md",
                    ),
                    (
                        "65. Screening every input with Morris elementary effects",
                        "chapters/65-sensitivity-morris-screening.md",
                    ),
                    (
                        "66. Finding interactions: 2-D PDP, 2-D ALE and the H-statistic",
                        "chapters/66-sensitivity-interactions.md",
                    ),
                    (
                        "67. How much to trust an importance ranking",
                        "chapters/67-sensitivity-stability.md",
                    ),
                    (
                        "68. Comparing sensitivity across models, workflow sets and groups",
                        "chapters/68-sensitivity-comparing-models.md",
                    ),
                    (
                        "69. Recipes, time series and the limits of sensitivity",
                        "chapters/69-sensitivity-recipes-time-series-limits.md",
                    ),
                ]
            ),
        ),
        (
            "Part XIII - Ensembles and model storytelling",
            OrderedDict(
                [
                    (
                        "20. Ensembles of models",
                        "chapters/20-ensembles-of-models.md",
                    ),
                    (
                        "70. Stacking with out-of-fold predictions",
                        "chapters/70-stacking-out-of-fold.md",
                    ),
                    (
                        "71. Blending, uncertainty and when a stack loses",
                        "chapters/71-stack-uncertainty-and-limits.md",
                    ),
                    (
                        "27. Model storytelling and reporting",
                        "chapters/27-model-storytelling-and-reporting.md",
                    ),
                    (
                        "72. Importance and relationships for stakeholders",
                        "chapters/72-story-importance-relationships.md",
                    ),
                    (
                        "73. Diagnostics, counterfactuals and time-varying stories",
                        "chapters/73-story-diagnostics-counterfactuals.md",
                    ),
                    (
                        "74. Comparing models with StorySet and variable reports",
                        "chapters/74-storyset-variable-reports.md",
                    ),
                    (
                        "75. Reports and narrative safety",
                        "chapters/75-story-reports-narrative-safety.md",
                    ),
                ]
            ),
        ),
        (
            "Quickstart Guides",
            OrderedDict(
                [
                    (
                        "Getting Started",
                        "quickstart/GETTING_STARTED_GUIDE.md",
                    ),
                    (
                        "Data Preprocessing",
                        "quickstart/DATA_PREPROCESSING_GUIDE.md",
                    ),
                    (
                        "Complete Recipe Reference",
                        "quickstart/COMPLETE_RECIPE_REFERENCE.md",
                    ),
                    (
                        "Complete Model Reference",
                        "quickstart/COMPLETE_MODEL_REFERENCE.md",
                    ),
                    (
                        "Complete Workflow Reference",
                        "quickstart/COMPLETE_WORKFLOW_REFERENCE.md",
                    ),
                    (
                        "Complete WorkflowSet Reference",
                        "quickstart/COMPLETE_WORKFLOWSET_REFERENCE.md",
                    ),
                    (
                        "Iterative Workflow Search",
                        "quickstart/ITERATIVE_WORKFLOW_SEARCH.md",
                    ),
                    (
                        "React Tidymodels Studio",
                        "quickstart/REACT_DASHBOARD_STUDIO.md",
                    ),
                    (
                        "Complete Tuning Reference",
                        "quickstart/COMPLETE_TUNING_REFERENCE.md",
                    ),
                    (
                        "Resampling Guide",
                        "quickstart/RESAMPLING_GUIDE.md",
                    ),
                    (
                        "Time Series Recipe Configuration",
                        "quickstart/TIME_SERIES_RECIPE_CONFIGURATION_GUIDE.md",
                    ),
                    (
                        "Forecasting & Grouped Analysis",
                        "quickstart/FORECASTING_GROUPED_ANALYSIS.md",
                    ),
                    (
                        "Panel Data & Grouped Modeling",
                        "quickstart/COMPLETE_PANEL_GROUPED_GUIDE.md",
                    ),
                    (
                        "LM-GAM Hybrid Model",
                        "quickstart/LM_GAM_GUIDE.md",
                    ),
                    (
                        "Genetic Algorithm Feature Selection",
                        "quickstart/GENETIC_ALGORITHM_FEATURE_SELECTION_GUIDE.md",
                    ),
                    (
                        "Feature Selection Playbook",
                        "quickstart/FEATURE_SELECTION_PLAYBOOK.md",
                    ),
                    (
                        "Agentic Workflows",
                        "quickstart/AGENTIC_WORKFLOWS.md",
                    ),
                    (
                        "Model Storytelling & Reporting",
                        "quickstart/MODEL_STORYTELLING_GUIDE.md",
                    ),
                    (
                        "MLflow Integration",
                        "quickstart/MLFLOW_INTEGRATION_QUICK_START.md",
                    ),
                    (
                        "MCP Server (90 Tools)",
                        "quickstart/MCP_SERVER_GUIDE.md",
                    ),
                    (
                        "Troubleshooting",
                        "quickstart/TROUBLESHOOTING_GUIDE.md",
                    ),
                ]
            ),
        ),
        (
            "API Reference",
            OrderedDict(
                [
                    ("py-hardhat", "docs:api/hardhat.rst"),
                    ("py-parsnip", "docs:api/parsnip.rst"),
                    ("py-recipes", "docs:api/recipes.rst"),
                    ("py-rsample", "docs:api/rsample.rst"),
                    ("py-workflows", "docs:api/workflows.rst"),
                    ("py-workflowsets", "docs:api/workflowsets.rst"),
                    ("py-yardstick", "docs:api/yardstick.rst"),
                    ("py-tune", "docs:api/tune.rst"),
                    ("py-interpret", "docs:api/interpret.rst"),
                    ("py-visualize", "docs:api/visualize.rst"),
                    ("py-story", "docs:api/story.rst"),
                    ("py-mlflow", "docs:api/mlflow.rst"),
                    ("py-backtest", "docs:api/backtest.rst"),
                    ("py-stacks", "docs:api/stacks.rst"),
                    ("py-reconcile", "docs:api/reconcile.rst"),
                    ("py-bayes", "docs:api/bayes.rst"),
                    ("py-causal", "docs:api/causal.rst"),
                    ("py-sensitivity", "docs:api/sensitivity.rst"),
                    ("py-mcp", "docs:api/mcp.rst"),
                    ("Complete API Reference", "docs:complete_api_reference.rst"),
                ]
            ),
        ),
        (
            "User Guide",
            OrderedDict(
                [
                    ("Installation", "docs:user_guide/installation.rst"),
                    ("Quick Start", "docs:user_guide/quickstart.rst"),
                    ("Core Concepts", "docs:user_guide/concepts.rst"),
                    ("Recipes", "docs:user_guide/recipes.rst"),
                    ("Workflows", "docs:user_guide/workflows.rst"),
                    ("Resampling", "docs:user_guide/resampling.rst"),
                    ("Tuning", "docs:user_guide/tuning.rst"),
                    ("Time Series", "docs:user_guide/time_series.rst"),
                    ("Conformal Prediction", "docs:user_guide/conformal.rst"),
                    ("Bayesian Modeling", "docs:user_guide/bayesian.rst"),
                    ("Interpretability", "docs:user_guide/interpretability.rst"),
                    ("Sensitivity Analysis", "docs:user_guide/sensitivity.rst"),
                    ("Visualization", "docs:user_guide/visualization.rst"),
                    ("MLflow Tracking", "docs:user_guide/mlflow_tracking.rst"),
                    ("Backtesting", "docs:user_guide/backtesting.rst"),
                    ("Storytelling", "docs:user_guide/storytelling.rst"),
                    ("Reconciliation", "docs:user_guide/reconciliation.rst"),
                    ("Supervised Feature Selection", "docs:user_guide/supervised_feature_selection.rst"),
                    ("Genetic Algorithm Selection", "docs:user_guide/genetic_algorithm_selection.rst"),
                    ("RL Feature Selection", "docs:user_guide/rl_feature_selection.md"),
                    ("Causal Feature Selection", "docs:user_guide/causal_feature_selection.rst"),
                    ("Claude Code Skills", "docs:user_guide/claude_code_skills.rst"),
                    ("Troubleshooting", "docs:user_guide/troubleshooting.rst"),
                ]
            ),
        ),
        (
            "Model Reference",
            OrderedDict(
                [
                    ("Linear Models", "docs:models/linear_models.rst"),
                    ("Tree Models", "docs:models/tree_models.rst"),
                    ("Ensemble Models", "docs:models/ensemble_models.rst"),
                    ("Time Series Models", "docs:models/time_series.rst"),
                    ("Baseline Models", "docs:models/baseline_models.rst"),
                    ("Bayesian Models", "docs:models/bayesian_models.rst"),
                    ("Causal Models", "docs:models/causal_models.rst"),
                ]
            ),
        ),
        (
            "Examples",
            OrderedDict(
                [
                    ("Basic Regression", "docs:examples/basic_regression.rst"),
                    ("Time Series Forecasting", "docs:examples/time_series_forecasting.rst"),
                    ("Hyperparameter Tuning", "docs:examples/hyperparameter_tuning.rst"),
                    ("Conformal Prediction", "docs:examples/conformal_prediction.rst"),
                    ("Bayesian Modeling", "docs:examples/bayesian_modeling.rst"),
                    ("SHAP Interpretability", "docs:examples/shap_interpretability.rst"),
                    ("Panel Models", "docs:examples/panel_models.rst"),
                    ("Model Stacking", "docs:examples/model_stacking.rst"),
                ]
            ),
        ),
        (
            "Development",
            OrderedDict(
                [
                    ("Architecture", "docs:development/architecture.rst"),
                    ("Changelog", "docs:development/changelog.rst"),
                    ("Contributing", "docs:development/contributing.rst"),
                    ("Testing", "docs:development/testing.rst"),
                ]
            ),
        ),
    ]
)


# ---------------------------------------------------------------------------
# Helpers: flatten navigation into an ordered list of pages
# ---------------------------------------------------------------------------


def _flatten_nav(nav, section_prefix=""):
    """Return a list of (display_label, relative_md_path, section) tuples."""
    pages = []
    for label, value in nav.items():
        if isinstance(value, str):
            pages.append((label, value, section_prefix))
        elif isinstance(value, OrderedDict):
            for sub_label, sub_value in value.items():
                pages.append((sub_label, sub_value, label))
    return pages


ALL_PAGES = _flatten_nav(NAVIGATION)


def _page_index(md_path):
    """Return the index of a page in ALL_PAGES by its md_path."""
    for i, (_, p, _) in enumerate(ALL_PAGES):
        if p == md_path:
            return i
    return -1


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_page(md_path):
    """Read a markdown or RST file and return its content.

    Paths prefixed with 'docs:' are resolved relative to the Sphinx docs dir.
    RST content is lightly converted to markdown for display.
    """
    if md_path.startswith("docs:"):
        rel = md_path[5:]  # strip 'docs:' prefix
        full_path = os.path.normpath(os.path.join(DOCS_DIR, rel))
    else:
        full_path = os.path.normpath(os.path.join(TEXTBOOK_DIR, md_path))
    if not os.path.isfile(full_path):
        return None
    with open(full_path, "r", encoding="utf-8") as f:
        content = f.read()
    # Light RST → Markdown conversion for .rst files
    if full_path.endswith(".rst"):
        content = _rst_to_markdown(content)
    return content


def _rst_to_markdown(text):
    """Convert common RST constructs to Markdown for Streamlit rendering."""
    lines = text.split("\n")
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        # RST title underlines: next line is all =, -, ~, ^, "
        if i + 1 < len(lines) and lines[i + 1] and len(lines[i + 1]) >= len(line.rstrip()) and lines[i + 1].strip() and all(c == lines[i + 1].strip()[0] for c in lines[i + 1].strip()) and lines[i + 1].strip()[0] in "=-~^\"":
            char = lines[i + 1].strip()[0]
            level = {"=": "#", "-": "##", "~": "###", "^": "####", '"': "#####"}.get(char, "##")
            out.append(f"{level} {line.strip()}")
            i += 2
            continue
        # RST directives: .. directive:: → blockquote
        m = re.match(r"^\.\.\s+(note|warning|tip|important|danger|seealso|code-block|automodule|autoclass|autofunction|toctree|image)(::.*)?$", line.strip())
        if m:
            directive = m.group(1)
            arg = (m.group(2) or "").lstrip(":").strip()
            if directive == "code-block":
                lang = arg or "python"
                out.append(f"```{lang}")
                i += 1
                # Collect indented content
                while i < len(lines) and (lines[i].strip() == "" or lines[i].startswith("   ")):
                    out.append(lines[i].lstrip())
                    i += 1
                out.append("```")
                continue
            elif directive in ("note", "tip", "important"):
                out.append(f"> **{directive.title()}**: ", )
            elif directive == "warning" or directive == "danger":
                out.append(f"> **{directive.title()}**: ")
            elif directive in ("automodule", "autoclass", "autofunction"):
                out.append(f"`{arg}` — *auto-documented from source*")
            elif directive == "toctree":
                # Skip toctree directives and their indented content
                i += 1
                while i < len(lines) and (lines[i].strip() == "" or lines[i].startswith("   ")):
                    i += 1
                continue
            elif directive == "image":
                out.append(f"![{arg}]({arg})")
            i += 1
            continue
        # RST inline markup: ``code`` → `code`, :ref:`x` → **x**, :func:`x` → `x()`
        line = re.sub(r"``(.+?)``", r"`\1`", line)
        line = re.sub(r":ref:`([^`]+)`", r"**\1**", line)
        line = re.sub(r":(func|meth|class|mod|attr|exc|data):`~?([^`]+)`", r"`\2`", line)
        line = re.sub(r":py:(func|meth|class|mod|attr):`~?([^`]+)`", r"`\2`", line)
        out.append(line)
        i += 1
    return "\n".join(out)


@st.cache_data(show_spinner=False)
def build_search_index():
    """Build a simple search index mapping (label, path) -> lowercase content."""
    index = []
    for label, md_path, section in ALL_PAGES:
        content = load_page(md_path)
        if content:
            index.append(
                (label, md_path, section, content.lower())
            )
    return index


# ---------------------------------------------------------------------------
# Table-of-contents extraction
# ---------------------------------------------------------------------------


def extract_toc(content):
    """Extract headings from markdown content for a table of contents."""
    toc = []
    in_code_block = False
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        m = re.match(r"^(#{2,4})\s+(.*)", stripped)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            # Build anchor slug matching Streamlit's convention
            anchor = re.sub(r"[^\w\s-]", "", title.lower())
            anchor = re.sub(r"[\s]+", "-", anchor).strip("-")
            toc.append((level, title, anchor))
    return toc


# ---------------------------------------------------------------------------
# Markdown renderer
# ---------------------------------------------------------------------------

_CODE_BLOCK_RE = re.compile(
    r"```(\w*)\n(.*?)```", re.DOTALL
)

_ADMONITION_RE = re.compile(
    r"^!!!\s+(note|warning|tip|info|danger|important|caution|example|quote|insight|key)\s*\"?([^\"\n]*)\"?\n((?:    .*\n?)*)",
    re.MULTILINE,
)


def _rewrite_internal_links(md_text):
    """Rewrite markdown links pointing to local .md files so they are
    rendered as plain text (since we cannot navigate via raw HTML links).
    Converts [text](chapters/06-foo.md) -> **text** and similar.
    External links (http/https) are left untouched.
    """
    def _replace(m):
        text = m.group(1)
        url = m.group(2)
        if url.startswith(("http://", "https://", "#")):
            return m.group(0)
        # Internal .md link -- render as bold text
        return f"**{text}**"

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _replace, md_text)


def _render_with_images(text):
    """Render markdown text, intercepting ![alt](path) image tags for st.image()."""
    # Split on image patterns
    img_pattern = r"!\[([^\]]*)\]\(([^)]+)\)"
    segments = re.split(img_pattern, text)

    # segments alternates: text, alt, path, text, alt, path, ...
    i = 0
    while i < len(segments):
        if i + 2 < len(segments) and i % 3 == 0:
            # Text before image
            if segments[i].strip():
                st.markdown(segments[i], unsafe_allow_html=True)
            # Image: alt = segments[i+1], path = segments[i+2]
            alt = segments[i + 1]
            img_path = segments[i + 2]
            # Resolve relative to current page's directory
            current_page = st.session_state.get("current_page", "index.md")
            if current_page.startswith("docs:"):
                page_dir = os.path.dirname(os.path.join(DOCS_DIR, current_page[5:]))
            else:
                page_dir = os.path.dirname(os.path.join(TEXTBOOK_DIR, current_page))
            full_img_path = os.path.normpath(os.path.join(page_dir, img_path))
            if os.path.isfile(full_img_path):
                st.markdown(
                    '<div class="figure-frame"><div class="figure-kicker">Figure</div></div>',
                    unsafe_allow_html=True,
                )
                st.image(full_img_path, caption=alt if alt else None, use_container_width=True)
            else:
                st.markdown(f"*[Image not found: {img_path}]*")
            i += 3
        else:
            if segments[i].strip():
                st.markdown(segments[i], unsafe_allow_html=True)
            i += 1


def _parse_fence_info(info):
    """Parse a fenced-code info string into (language, optional title).

    Supports Material / MkDocs titles: ```python title="Fit a workflow"
    """
    info = (info or "").strip()
    if not info:
        return "text", None
    m = re.match(r"^(\w+)", info)
    if not m:
        return "text", None
    lang = m.group(1)
    rest = info[m.end() :]
    tm = re.search(r'title="([^"]+)"', rest)
    title = tm.group(1) if tm else None
    return lang, title


def render_markdown(content):
    """Render markdown content with proper code block handling.

    Strategy: split the content on code fences, render prose sections
    with st.markdown and code sections with st.code.
    """
    if not content:
        st.warning("Page content not found.")
        return

    # Rewrite internal .md links
    content = _rewrite_internal_links(content)

    # Convert admonitions to blockquote callouts
    content = _convert_admonitions(content)

    # Split on code fences. Info strings may include Material titles:
    # ```python title="Fit a workflow"
    parts = re.split(r"(```[^\n]*\n.*?```)", content, flags=re.DOTALL)

    for part in parts:
        m = re.match(r"```([^\n]*)\n(.*?)```", part, re.DOTALL)
        if m:
            lang, title = _parse_fence_info(m.group(1))
            code = m.group(2)

            if lang == "mermaid":
                # Render Mermaid diagrams using mermaid.js via HTML component
                import streamlit.components.v1 as components
                mermaid_html = f"""
                <div style="background: #1e293b; border-radius: 12px; padding: 1.5rem; margin: 0.5rem 0;">
                <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
                <script>mermaid.initialize({{startOnLoad:true, theme:'dark', themeVariables:{{primaryColor:'#059669', primaryTextColor:'#e2e8f0', lineColor:'#64748b', secondaryColor:'#1e293b'}}}});</script>
                <div class="mermaid">{code}</div>
                </div>
                """
                components.html(mermaid_html, height=400, scrolling=True)
            else:
                header_label = title if title else lang
                # Only show a separate language chip when a Material title is set.
                # Untitled fences keep a single label (the language), matching
                # the pre-upgrade header and avoiding "python python".
                lang_chip = (
                    f'<span class="code-lang">{lang}</span>'
                    if title and title.casefold() != lang.casefold()
                    else ""
                )
                # DDoDS code-window header (macOS terminal look)
                st.markdown(
                    f'''<div class="code-window">
    <div class="code-header">
        <div class="dots">
            <span class="dot-red"></span>
            <span class="dot-yellow"></span>
            <span class="dot-green"></span>
        </div>
        <span class="filename">{header_label}</span>
        {lang_chip}
    </div>
</div>''',
                    unsafe_allow_html=True,
                )
                st.code(code, language=lang)
        else:
            # Render normal markdown (tables, text, headings, etc.)
            if part.strip():
                # Handle embedded images: ![alt](images/path.png)
                _render_with_images(part)


_ADMONITION_CLASS_MAP = {
    "note": "callout-info",
    "info": "callout-info",
    "warning": "callout-warning",
    "caution": "callout-warning",
    "tip": "callout-key",
    "important": "callout-key",
    "key": "callout-key",
    "danger": "callout-danger",
    "example": "callout-insight",
    "insight": "callout-insight",
    "quote": "callout-info",
}

_ADMONITION_ICON_MAP = {
    "callout-info": "&#x2139;&#xFE0F;",      # info
    "callout-warning": "&#x26A0;&#xFE0F;",    # warning
    "callout-key": "&#x1F4A1;",               # tip / key
    "callout-danger": "&#x1F6A8;",            # danger
    "callout-insight": "&#x1F4DC;",           # example / insight
}


def _convert_admonitions(content):
    """Convert mkdocs-style admonitions to DDoDS callout divs.

    !!! note "Title"
        Body text here

    becomes:

    <div class="callout-info"><strong>Note -- Title</strong><br>Body text here</div>
    """

    def _replace_admonition(m):
        kind = m.group(1).lower()
        title = m.group(2).strip() if m.group(2) else ""
        body_raw = m.group(3)
        # Remove 4-space indent from body lines
        body_lines = []
        for line in body_raw.splitlines():
            if line.startswith("    "):
                body_lines.append(line[4:])
            else:
                body_lines.append(line)
        body = "\n".join(body_lines).strip()
        # Escape HTML in body but preserve basic line breaks
        body_html = body.replace("\n", "<br>")

        css_class = _ADMONITION_CLASS_MAP.get(kind, "callout-info")
        icon = _ADMONITION_ICON_MAP.get(css_class, "")
        kind_label = kind.capitalize()
        header = f"{kind_label}" if not title else f"{kind_label} -- {title}"

        return f'<div class="{css_class}">{icon} <strong>{header}</strong><br>{body_html}</div>\n'

    return _ADMONITION_RE.sub(_replace_admonition, content)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def search_pages(query):
    """Return list of (label, md_path, section) matching the query."""
    if not query or len(query) < 2:
        return []
    index = build_search_index()
    q = query.lower()
    results = []
    for label, md_path, section, text in index:
        if q in text or q in label.lower():
            results.append((label, md_path, section))
    return results


# ---------------------------------------------------------------------------
# Streamlit page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Tidy Modeling with py-tidymodels",
    page_icon=":material/menu_book:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — DDoDS Design System
# ---------------------------------------------------------------------------

# Inject the DDoDS custom.css from the restored textbook pack
# (historic repo-root ddods_styling_guide/ was removed 2026-06-23).
_css_candidates = [
    os.path.join(BASE_DIR, "..", "textbook", "ddods_styling_guide", "streamlit", "custom.css"),
    os.path.join(BASE_DIR, "textbook", "ddods_styling_guide", "streamlit", "custom.css"),
]
_css_path = next((p for p in _css_candidates if os.path.isfile(p)), None)
if _css_path:
    with open(_css_path) as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# Additional overrides specific to the docs app
st.markdown(
    """
    <style>
    /* Page title styling */
    .page-title {
        font-family: Georgia, 'Playfair Display', serif;
        border-bottom: 3px solid var(--accent-blue, #1976D2);
        padding-bottom: 0.5rem;
        margin-bottom: 1.5rem;
        color: var(--text-heading, #1a1a2e);
    }

    /* TOC styling */
    .toc-container {
        background-color: var(--bg-section-blue, #e3f2fd);
        border-left: 3px solid var(--accent-blue, #1976D2);
        border-radius: 0 0.5rem 0.5rem 0;
        padding: 1rem 1.25rem;
        margin-bottom: 1.5rem;
    }
    .toc-container a {
        text-decoration: none;
        color: var(--accent-blue, #1976D2);
    }

    /* Footer styling */
    .footer {
        margin-top: 4rem;
        padding-top: 1.5rem;
        border-top: 2px solid var(--border-light, #e0e0e0);
        text-align: center;
        font-size: 0.8rem;
        color: var(--text-muted, #757575);
    }
    .footer a {
        color: var(--accent-blue, #1976D2);
        text-decoration: none;
        font-weight: 600;
    }
    .footer a:hover {
        text-decoration: underline;
    }
    .version-badge {
        display: inline-block;
        background: var(--bg-section-blue, #e3f2fd);
        border: 1px solid rgba(33, 150, 243, 0.15);
        border-radius: 12px;
        padding: 0.15rem 0.6rem;
        font-size: 0.75rem;
        font-weight: 600;
        color: var(--accent-blue, #1976D2);
        margin-left: 0.5rem;
    }

    /* Sidebar section headers */
    .sidebar-section-header {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--accent-blue, #1976D2) !important;
        margin-top: 1rem;
        margin-bottom: 0.25rem;
        padding-left: 0.25rem;
    }

    /* Search result styling */
    .search-result-section {
        font-size: 0.7rem;
        opacity: 0.6;
    }

    /* ===== EMERALD DARK THEME OVERRIDES ===== */

    /* ----- Global dark overrides ----- */
    .stApp, .stApp .main {
        color: #e2e8f0 !important;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: #f1f5f9 !important;
    }

    /* ----- Inline code (dark theme) ----- */
    .stApp .main code,
    .stApp .main .stMarkdown code {
        background-color: rgba(5, 150, 105, 0.15) !important;
        color: #6ee7b7 !important;
        padding: 0.15rem 0.4rem !important;
        border-radius: 4px !important;
        font-size: 0.85em !important;
        font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
        border: 1px solid rgba(5, 150, 105, 0.3) !important;
    }

    /* Reset inside st.code blocks */
    .stCodeBlock code,
    [data-testid="stCodeBlock"] code {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        color: inherit !important;
        font-size: inherit !important;
    }

    /* ----- Code block / code-window integration -----
       The DDoDS design-kit custom.css is restored under
       textbook/ddods_styling_guide/streamlit/custom.css and injected above.
       Streamlit still needs a self-contained .code-window here so the header
       sits on the following st.code block. Its padding-bottom must stay >= the
       magnitude of its own negative margin-bottom, or the following code
       block will render on top of (and hide) the "python" filename text
       instead of just closing the gap beneath it. */
    .code-window {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        border-bottom: none !important;
        border-radius: 12px 12px 0 0 !important;
        padding: 0.6rem 1rem 2.2rem 1rem !important;
        margin-bottom: -2rem !important;
    }
    .code-window .code-header {
        display: flex !important;
        align-items: center !important;
        gap: 0.5rem !important;
    }
    .code-window .dots {
        display: flex !important;
        gap: 0.4rem !important;
    }
    .code-window .dots span {
        width: 0.65rem !important;
        height: 0.65rem !important;
        border-radius: 50% !important;
        display: inline-block !important;
    }
    .code-window .dot-red { background: #ff5f56 !important; }
    .code-window .dot-yellow { background: #ffbd2e !important; }
    .code-window .dot-green { background: #27c93f !important; }
    .code-window .filename {
        color: #e2e8f0 !important;
        font-size: 0.75rem !important;
        font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        max-width: 70% !important;
    }
    .code-window .code-lang {
        margin-left: auto !important;
        color: #64748b !important;
        font-size: 0.7rem !important;
        font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
        text-transform: lowercase !important;
    }
    .code-window + div .stCodeBlock,
    .code-window + div [data-testid="stCodeBlock"],
    .code-window + div [data-testid="stCode"] {
        border-top-left-radius: 0 !important;
        border-top-right-radius: 0 !important;
    }
    .stCodeBlock,
    [data-testid="stCodeBlock"],
    [data-testid="stCode"] {
        border-radius: 0 0 12px 12px !important;
    }

    /* ----- Code comments ----- */
    .stCodeBlock .hljs-comment,
    .stCodeBlock .hljs-quote,
    [data-testid="stCodeBlock"] .hljs-comment,
    [data-testid="stCodeBlock"] .hljs-quote {
        color: #8b9fc7 !important;
        font-style: italic;
    }
    .stCodeBlock .hljs-string,
    [data-testid="stCodeBlock"] .hljs-string {
        color: #a3d9a5 !important;
    }

    /* ----- Callouts on dark background ----- */
    .callout-insight, .callout-warning, .callout-key,
    .callout-danger, .callout-info {
        color: #1a1a2e !important;
    }
    .callout-insight strong, .callout-warning strong, .callout-key strong,
    .callout-danger strong, .callout-info strong {
        color: #0f172a !important;
    }

    /* ----- Tables (dark theme) ----- */
    .stApp .main table {
        color: #e2e8f0 !important;
    }
    .stApp .main th {
        color: #f1f5f9 !important;
        background-color: rgba(5, 150, 105, 0.2) !important;
        border-bottom: 2px solid #059669 !important;
    }
    .stApp .main td {
        border-bottom: 1px solid #334155 !important;
    }

    /* ----- Links ----- */
    .stApp .main a {
        color: #6ee7b7 !important;
    }
    .stApp .main a:hover {
        color: #34d399 !important;
    }

    /* ----- TOC container (dark) ----- */
    .toc-container {
        background-color: rgba(5, 150, 105, 0.1) !important;
        border-left-color: #059669 !important;
    }
    .toc-container a {
        color: #6ee7b7 !important;
    }

    /* ----- Page title (dark) ----- */
    .page-title {
        color: #f1f5f9 !important;
        border-bottom-color: #059669 !important;
    }

    /* ----- Expander/details (dark) ----- */
    .streamlit-expanderHeader,
    [data-testid="stExpander"] summary {
        background: rgba(5, 150, 105, 0.1) !important;
        color: #e2e8f0 !important;
    }

    /* ----- Footer (dark) ----- */
    .footer {
        color: #94a3b8 !important;
        border-top-color: #334155 !important;
    }
    .footer a {
        color: #6ee7b7 !important;
    }
    .version-badge {
        background: rgba(5, 150, 105, 0.15) !important;
        border-color: rgba(5, 150, 105, 0.3) !important;
        color: #6ee7b7 !important;
    }

    /* ----- Bullet points / list items ----- */
    .stApp .main li {
        color: #e2e8f0 !important;
    }

    /* ----- Blockquotes ----- */
    .stApp .main blockquote {
        border-left: 3px solid #059669 !important;
        color: #cbd5e1 !important;
    }

    /* ----- Wave C figure frames ----- */
    .figure-frame {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid #334155;
        border-left: 3px solid #059669;
        border-radius: 12px;
        padding: 0.85rem 1rem 0.35rem 1rem;
        margin: 1.1rem 0 1.4rem 0;
    }
    .figure-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #6ee7b7 !important;
        margin-bottom: 0.45rem;
    }
    [data-testid="stImage"] {
        border-radius: 10px;
        overflow: hidden;
    }
    [data-testid="stImageCaption"],
    [data-testid="stCaption"] {
        color: #94a3b8 !important;
        font-size: 0.86rem !important;
        font-style: italic;
        line-height: 1.45;
    }
    .visual-callout {
        background: rgba(5, 150, 105, 0.10);
        border: 1px solid rgba(5, 150, 105, 0.35);
        border-radius: 10px;
        padding: 0.75rem 1rem;
        color: #e2e8f0 !important;
        margin: 0.75rem 0 1.25rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

if "current_page" not in st.session_state:
    st.session_state.current_page = "index.md"

if "pages_viewed" not in st.session_state:
    st.session_state.pages_viewed = set()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    # Logo / title — DDoDS sidebar-title class
    st.markdown(
        """
        <div style="text-align:center; margin-bottom:0.5rem;">
            <div class="sidebar-title">py-tidymodels</div>
            <p style="font-size:0.8rem; color: rgba(245,245,245,0.6); margin:0;">Textbook & Guides</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Progress bar — reading progress
    _total_pages = len(ALL_PAGES)
    _viewed_count = len(st.session_state.get("pages_viewed", set()))
    _progress_pct = int((_viewed_count / _total_pages) * 100) if _total_pages > 0 else 0
    st.markdown(
        f'''
        <div class="progress-container">
            <div class="progress-label">Reading Progress</div>
            <div class="progress-bar-bg">
                <div class="progress-bar-fill" style="width: {_progress_pct}%;"></div>
            </div>
            <div class="progress-text">{_viewed_count} / {_total_pages} pages</div>
        </div>
        ''',
        unsafe_allow_html=True,
    )

    st.divider()

    # Search
    search_query = st.text_input(
        "Search pages",
        placeholder="Type to search...",
        label_visibility="collapsed",
        key="search_input",
    )

    if search_query and len(search_query) >= 2:
        results = search_pages(search_query)
        if results:
            st.caption(f"{len(results)} result(s)")
            for label, md_path, section in results[:15]:
                section_tag = f" [{section}]" if section else ""
                if st.button(
                    f"{label}",
                    key=f"search_{md_path}",
                    help=section_tag,
                    use_container_width=True,
                ):
                    st.session_state.current_page = md_path
                    st.rerun()
        else:
            st.caption("No results found.")
        st.divider()

    # Navigation tree
    for section_label, section_value in NAVIGATION.items():
        if isinstance(section_value, str):
            # Top-level page (Home)
            is_active = st.session_state.current_page == section_value
            label = f"**{section_label}**" if is_active else section_label
            if st.button(
                label,
                key=f"nav_{section_value}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.current_page = section_value
                st.rerun()
        elif isinstance(section_value, OrderedDict):
            # Expandable section
            # Determine if this section contains the active page
            section_active = any(
                st.session_state.current_page == p
                for p in section_value.values()
            )
            with st.expander(section_label, expanded=section_active):
                for page_label, page_path in section_value.items():
                    is_active = st.session_state.current_page == page_path
                    display = f"**{page_label}**" if is_active else page_label
                    if st.button(
                        display,
                        key=f"nav_{page_path}",
                        use_container_width=True,
                        type="primary" if is_active else "secondary",
                    ):
                        st.session_state.current_page = page_path
                        st.rerun()

    st.divider()

    # External links
    st.markdown(
        '<p class="sidebar-section-header">Resources</p>',
        unsafe_allow_html=True,
    )
    st.link_button(
        "GitHub Repository",
        "https://github.com/m-deane/py-tidymodels2",
        use_container_width=True,
    )
    st.link_button(
        "Sphinx API Docs",
        "https://py-tidymodels.readthedocs.io",
        use_container_width=True,
    )

    st.divider()

    # Version
    st.markdown(
        '<p style="font-size:0.7rem; color:rgba(245,245,245,0.45); text-align:center; margin-top:0.5rem;">v1.0.2 &middot; 57 models &middot; 67 engines &middot; 166 steps &middot; 20 packages</p>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Main content area
# ---------------------------------------------------------------------------

current = st.session_state.current_page
current_idx = _page_index(current)
current_label = ALL_PAGES[current_idx][0] if current_idx >= 0 else "Page"

# Track page views for progress bar
st.session_state.pages_viewed.add(current)

# Home page — DDoDS hero section
if current == "index.md":
    st.markdown(
        '''
<div class="hero-section">
    <div class="hero-title">Tidy Modeling with py-tidymodels</div>
    <div class="hero-subtitle">A practical guide to machine learning using the py-tidymodels ecosystem</div>
    <div class="stat-pills">
        <span class="stat-pill"><span class="stat-value">57</span> Models</span>
        <span class="stat-pill"><span class="stat-value">67</span> Engines</span>
        <span class="stat-pill"><span class="stat-value">166</span> Recipe Steps</span>
        <span class="stat-pill"><span class="stat-value">42</span> Chapters</span>
    </div>
</div>
        ''',
        unsafe_allow_html=True,
    )
else:
    # Page header for non-home pages
    st.markdown(
        f'<h1 class="page-title">{current_label}</h1>',
        unsafe_allow_html=True,
    )

# Load content
content = load_page(current)

if content is None:
    st.error(
        f"Could not find file: `{current}`. "
        "Make sure the textbook content is in the expected location."
    )
    st.stop()

# Table of contents (collapsible)
toc = extract_toc(content)
if toc:
    with st.expander("Table of Contents", expanded=False):
        for level, title, anchor in toc:
            indent = "&nbsp;" * ((level - 2) * 4)
            st.markdown(
                f"{indent}[{title}](#{anchor})",
                unsafe_allow_html=True,
            )

# Render the markdown content
render_markdown(content)

# ---------------------------------------------------------------------------
# Previous / Next navigation
# ---------------------------------------------------------------------------

st.markdown("---")

prev_page = ALL_PAGES[current_idx - 1] if current_idx > 0 else None
next_page = (
    ALL_PAGES[current_idx + 1] if current_idx < len(ALL_PAGES) - 1 else None
)

col1, col2, col3 = st.columns([1, 2, 1])

with col1:
    if prev_page:
        if st.button(
            f"< {prev_page[0]}",
            key="nav_prev",
            use_container_width=True,
        ):
            st.session_state.current_page = prev_page[1]
            st.rerun()

with col3:
    if next_page:
        if st.button(
            f"{next_page[0]} >",
            key="nav_next",
            use_container_width=True,
        ):
            st.session_state.current_page = next_page[1]
            st.rerun()

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="footer">
        <p>
            <strong>Tidy Modeling with py-tidymodels</strong>
            <span class="version-badge">v1.0.2</span>
        </p>
        <p>
            57 models &middot; 67 engines &middot; 166 recipe steps &middot; 20 packages
        </p>
        <p>
            <a href="https://github.com/m-deane/py-tidymodels2">GitHub</a>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
