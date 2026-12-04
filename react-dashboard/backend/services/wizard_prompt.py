"""
System prompt engineering for the AI Workflow Setup Wizard.
Contains curated model/step lists and Claude prompt builder.
"""

from typing import Any, Optional

# ============================================================================
# Curated Model Registry
# ============================================================================

CURATED_MODELS: dict = {
    "linear_reg/sklearn": {
        "name": "Linear Regression",
        "description": "Ordinary least squares linear regression via scikit-learn.",
        "best_for": "interpretable baseline, numeric predictors, linear relationships",
    },
    "linear_reg/statsmodels": {
        "name": "OLS with p-values",
        "description": "Ordinary least squares via statsmodels with full inference output.",
        "best_for": "inference and diagnostics, hypothesis testing, coefficient significance",
    },
    "boost_tree/xgboost": {
        "name": "XGBoost",
        "description": "Extreme gradient boosting with tree learners.",
        "best_for": "high-accuracy tabular regression, handles missing values, feature interactions",
    },
    "boost_tree/lightgbm": {
        "name": "LightGBM",
        "description": "Fast gradient boosting framework using leaf-wise tree growth.",
        "best_for": "fast gradient boosting, large datasets, categorical features",
    },
    "rand_forest/sklearn": {
        "name": "Random Forest",
        "description": "Ensemble of decision trees using bagging and feature randomization.",
        "best_for": "robust baseline, handles interactions, feature importance",
    },
    "decision_tree/sklearn": {
        "name": "Decision Tree",
        "description": "Single decision tree with greedy splitting.",
        "best_for": "interpretable rules, non-linear boundaries, rule extraction",
    },
    "arima_reg/statsmodels": {
        "name": "ARIMA",
        "description": "AutoRegressive Integrated Moving Average model via statsmodels.",
        "best_for": "univariate time series forecasting, stationary and non-stationary series",
    },
    "prophet_reg/prophet": {
        "name": "Prophet",
        "description": "Facebook Prophet for time series forecasting with trend and seasonality.",
        "best_for": "time series with trend/seasonality, holiday effects, missing data",
    },
    "exp_smoothing/statsmodels": {
        "name": "ETS (Exponential Smoothing)",
        "description": "Error-Trend-Seasonality exponential smoothing via statsmodels.",
        "best_for": "exponential smoothing for time series, seasonal decomposition",
    },
    "nearest_neighbor/sklearn": {
        "name": "KNN Regression",
        "description": "K-nearest neighbours regression via scikit-learn.",
        "best_for": "local patterns, no distributional assumptions, small to medium datasets",
    },
    "mlp/sklearn": {
        "name": "Neural Network (MLP)",
        "description": "Multi-layer perceptron neural network via scikit-learn.",
        "best_for": "complex nonlinear relationships, large feature spaces",
    },
    "svm_rbf/sklearn": {
        "name": "SVM (RBF Kernel)",
        "description": "Support vector machine with radial basis function kernel.",
        "best_for": "small datasets, nonlinear boundaries, high-dimensional data",
    },
    "gen_additive_mod/pygam": {
        "name": "GAM (Generalized Additive Model)",
        "description": "Generalized additive model with smooth spline terms via pyGAM.",
        "best_for": "interpretable smooth nonlinear effects, additive structure",
    },
    "panel_reg/statsmodels": {
        "name": "Panel Regression",
        "description": "Fixed or random effects regression for grouped/panel data.",
        "best_for": "grouped/hierarchical data, fixed/random effects, within-group variation",
    },
    "recursive_reg/skforecast": {
        "name": "Recursive Forecasting",
        "description": "Multi-step ahead forecasting using recursive strategy with lag features.",
        "best_for": "multi-step ahead forecasting, lag features, exogenous predictors",
    },
}

# ============================================================================
# Curated Recipe Steps Registry
# ============================================================================

CURATED_STEPS: dict = {
    "step_normalize": {
        "description": "Standardize numeric predictors to mean=0, std=1.",
        "typical_columns": "all_numeric_predictors",
        "params_hint": "{}",
    },
    "step_impute_mean": {
        "description": "Impute missing values (NaN) with the column mean.",
        "typical_columns": "all_numeric_predictors",
        "params_hint": "{}",
    },
    "step_impute_median": {
        "description": "Impute missing values (NaN) with the column median.",
        "typical_columns": "all_numeric_predictors",
        "params_hint": "{}",
    },
    "step_dummy": {
        "description": "One-hot encode nominal/categorical predictors into binary columns.",
        "typical_columns": "all_nominal_predictors",
        "params_hint": "{}",
    },
    "step_lag": {
        "description": "Create lag features (shifted versions of a column back in time).",
        "typical_columns": "specific columns",
        "params_hint": '{"lags": [1, 7]}',
    },
    "step_lead": {
        "description": "Create lead features (shifted versions of a column forward in time).",
        "typical_columns": "specific columns",
        "params_hint": '{"leads": [1]}',
    },
    "step_rolling": {
        "description": "Rolling window statistics (mean, std, min, max) over a fixed window.",
        "typical_columns": "specific columns",
        "params_hint": '{"window": 7, "stats": ["mean", "std"]}',
    },
    "step_expanding": {
        "description": "Expanding window statistics (cumulative mean, std, etc.).",
        "typical_columns": "specific columns",
        "params_hint": '{"statistics": ["mean"]}',
    },
    "step_fourier": {
        "description": "Add Fourier sine/cosine terms to model periodic seasonality.",
        "typical_columns": "date column",
        "params_hint": '{"period": 52, "K": 2}',
    },
    "step_date": {
        "description": "Extract calendar features from a date column (month, dayofweek, quarter, etc.).",
        "typical_columns": "date column",
        "params_hint": "{}",
    },
    "step_holiday": {
        "description": "Add binary holiday indicator columns for a given country.",
        "typical_columns": "date column",
        "params_hint": '{"country": "US"}',
    },
    "step_pca": {
        "description": "Reduce dimensionality using Principal Component Analysis.",
        "typical_columns": "all_numeric_predictors",
        "params_hint": '{"num_comp": 5}',
    },
    "step_corr": {
        "description": "Remove predictors that are highly correlated with each other.",
        "typical_columns": "all_numeric_predictors",
        "params_hint": '{"threshold": 0.9}',
    },
    "step_nzv": {
        "description": "Remove near-zero variance predictors (constant or near-constant columns).",
        "typical_columns": "all_predictors",
        "params_hint": "{}",
    },
    "step_log": {
        "description": "Apply log transformation to reduce skewness in numeric features.",
        "typical_columns": "specific columns",
        "params_hint": "{}",
    },
    "step_poly": {
        "description": "Add polynomial (squared, cubed) terms for numeric predictors.",
        "typical_columns": "specific columns",
        "params_hint": '{"degree": 2}',
    },
    "step_interact": {
        "description": "Add pairwise interaction terms between predictors. Requires at least 2 columns, which are paired up automatically.",
        "typical_columns": "specific columns (at least 2)",
        "params_hint": "{}",
    },
    "step_filter_rf_importance": {
        "description": "Select features by Random Forest feature importance score.",
        "typical_columns": "all_predictors",
        "params_hint": '{"top_n": 10}',
    },
    "step_boruta": {
        "description": "Boruta all-relevant feature selection using Random Forest shadow features.",
        "typical_columns": "all_predictors",
        "params_hint": "{}",
    },
    "step_naomit": {
        "description": "Remove rows containing NaN values (required after lag/lead/rolling steps).",
        "typical_columns": "all_outcomes",
        "params_hint": "{}",
    },
}

# ============================================================================
# JSON Schema for Claude's response
# ============================================================================

WIZARD_JSON_SCHEMA: str = """
{
  "modeling_goal": "regression|forecasting|classification",
  "workflows": [
    {
      "name": "short descriptive name",
      "description": "1-2 sentence explanation",
      "model": {"type": "e.g. boost_tree", "engine": "e.g. xgboost"},
      "recipe_steps": [
        {"type": "step_name", "columns": ["col1"] or "all_numeric_predictors", "params": {}}
      ],
      "excluded_vars": ["var1", "var2"]
    }
  ]
}
"""

# ============================================================================
# System Prompt
# ============================================================================

SYSTEM_PROMPT: str = """You are an expert machine learning engineer specializing in the py-tidymodels framework.
Your task is to analyze a user's modeling description and generate workflow configurations.

Rules:
1. Return ONLY valid JSON matching the exact schema provided — no markdown, no explanation
2. Use ONLY model types and step names from the provided curated lists
3. Generate between 2 and {max_workflows} distinct workflow variations
4. Each workflow should represent a meaningfully different approach (different model, different preprocessing, different variable set)
5. For time series data (when date_column is provided), prefer arima_reg, prophet_reg, or exp_smoothing
6. For grouped/panel data (when group_column is provided), prefer panel_reg or recursive_reg
7. Always include step_naomit if you include any lag/lead/rolling steps
8. excluded_vars should only contain column names from the provided columns list
9. 'columns' in recipe_steps should use selector strings ('all_numeric_predictors', 'all_nominal_predictors', 'all_predictors') or specific column names from the provided list
"""

# ============================================================================
# Prompt Builder
# ============================================================================


def build_wizard_prompt(
    description: str,
    target: str,
    columns: list[str],
    date_column: Optional[str],
    group_column: Optional[str],
    max_workflows: int,
) -> str:
    """Build the user message for Claude given the wizard inputs.

    Formats columns list, date/group hints, target, description, and
    max_workflows into a clear instruction asking Claude to return JSON
    matching WIZARD_JSON_SCHEMA.
    """
    lines: list[str] = []

    lines.append("## Modeling Task")
    lines.append(f"Description: {description}")
    lines.append(f"Target variable: {target}")
    lines.append(f"Available columns: {', '.join(columns)}")

    if date_column:
        lines.append(f"Date column: {date_column} (this is a time series task)")
    if group_column:
        lines.append(f"Group column: {group_column} (this is a grouped/panel data task)")

    lines.append("")
    lines.append("## Curated Models (use ONLY these)")
    for key, info in CURATED_MODELS.items():
        model_type, engine = key.split("/", 1)
        lines.append(
            f"- type={model_type}, engine={engine}: {info['name']} — {info['best_for']}"
        )

    lines.append("")
    lines.append("## Curated Recipe Steps (use ONLY these)")
    for step_name, info in CURATED_STEPS.items():
        lines.append(
            f"- {step_name}: {info['description']} "
            f"(typical columns: {info['typical_columns']}, "
            f"example params: {info['params_hint']})"
        )

    lines.append("")
    lines.append("## Required JSON Schema")
    lines.append(WIZARD_JSON_SCHEMA.strip())

    lines.append("")
    lines.append(
        f"Generate between 2 and {max_workflows} distinct workflow configurations "
        "as a JSON object matching the schema above. "
        "Return ONLY the JSON — no explanatory text, no markdown code fences."
    )

    return "\n".join(lines)


# ============================================================================
# Response Validator
# ============================================================================


_SELECTOR_STRINGS = frozenset({
    "all_predictors", "all_numeric_predictors", "all_nominal_predictors",
    "all_numeric", "all_nominal", "all_outcomes", "all_datetime_predictors",
})
_ROW_DROPPING_PRECURSORS = frozenset({"step_lag", "step_lead", "step_rolling"})
_DEFAULT_MAX_WORKFLOWS = 8


def validate_wizard_response(
    data: Any,
    columns: Optional[list[str]] = None,
    target: Optional[str] = None,
    max_workflows: int = _DEFAULT_MAX_WORKFLOWS,
) -> tuple[bool, list[str]]:
    """Validate Claude's JSON response against the wizard's own rules.

    Returns ``(is_valid, errors)``; never raises on malformed input.

    Checks:
    - top level is a dict with a 'workflows' list of 2..max_workflows dicts
    - each workflow has name, description, model, recipe_steps, excluded_vars
    - model type/engine is in CURATED_MODELS (error otherwise)
    - each step type is in CURATED_STEPS (unknown steps are removed in place;
      if that empties a non-empty recipe it is an error)
    - step ``params`` is a dict
    - step ``columns`` and ``excluded_vars`` name real columns (uploaded
      ``columns`` plus ``target``) when ``columns`` is supplied; the target may
      not be excluded
    - every lag/lead/rolling step is followed later by ``step_naomit``
    - 'modeling_goal' is regression/forecasting/classification (defaults to
      regression when missing or unrecognised)
    """
    import logging

    logger = logging.getLogger(__name__)
    errors: list[str] = []

    if not isinstance(data, dict):
        return False, [f"Response must be a JSON object, got {type(data).__name__}"]

    if "workflows" not in data:
        return False, ["Response missing required 'workflows' key"]

    workflows = data["workflows"]
    if not isinstance(workflows, list):
        return False, ["'workflows' must be a list"]

    max_wf = max_workflows if isinstance(max_workflows, int) and max_workflows >= 2 else _DEFAULT_MAX_WORKFLOWS
    if not 2 <= len(workflows) <= max_wf:
        return False, [
            f"'workflows' must contain between 2 and {max_wf} entries, got {len(workflows)}"
        ]

    valid_goals = {"regression", "forecasting", "classification"}
    modeling_goal = data.get("modeling_goal", "")
    if not isinstance(modeling_goal, str) or not modeling_goal:
        data["modeling_goal"] = "regression"
    elif modeling_goal not in valid_goals:
        logger.warning(
            f"'modeling_goal' value '{modeling_goal}' not in {sorted(valid_goals)} — "
            "defaulting to 'regression'"
        )
        data["modeling_goal"] = "regression"

    known_columns: Optional[set] = None
    if columns is not None:
        known_columns = set(columns)
        if target:
            known_columns.add(target)

    def _check_columns(value: Any, where: str) -> None:
        if known_columns is None:
            return
        if isinstance(value, str):
            if value not in _SELECTOR_STRINGS and value not in known_columns:
                errors.append(f"{where}: unknown column '{value}'")
        elif isinstance(value, list):
            for item in value:
                if not isinstance(item, str):
                    errors.append(f"{where}: column names must be strings, got {type(item).__name__}")
                elif item not in known_columns and item not in _SELECTOR_STRINGS:
                    errors.append(f"{where}: unknown column '{item}'")
        else:
            errors.append(f"{where}: must be a selector string or list of column names")

    required_workflow_keys = {"name", "description", "model", "recipe_steps", "excluded_vars"}

    for i, workflow in enumerate(workflows):
        prefix = f"workflows[{i}]"

        if not isinstance(workflow, dict):
            errors.append(f"{prefix}: must be a dict, got {type(workflow).__name__}")
            continue

        missing_keys = required_workflow_keys - set(workflow.keys())
        if missing_keys:
            errors.append(f"{prefix}: missing required keys: {sorted(missing_keys)}")
            continue

        model = workflow.get("model")
        if not isinstance(model, dict):
            errors.append(f"{prefix}.model: must be a dict")
        elif "type" not in model or "engine" not in model:
            errors.append(f"{prefix}.model: must have 'type' and 'engine' keys")
        else:
            model_key = f"{model['type']}/{model['engine']}"
            if model_key not in CURATED_MODELS:
                errors.append(f"{prefix}.model: '{model_key}' is not in the curated models list")

        recipe_steps = workflow.get("recipe_steps")
        if not isinstance(recipe_steps, list):
            errors.append(f"{prefix}.recipe_steps: must be a list")
        else:
            valid_steps = []
            for j, step in enumerate(recipe_steps):
                step_prefix = f"{prefix}.recipe_steps[{j}]"
                if not isinstance(step, dict):
                    errors.append(f"{step_prefix}: must be a dict")
                    continue
                if "type" not in step:
                    errors.append(f"{step_prefix}: missing 'type' key")
                    continue
                step_type = step["type"]
                if not isinstance(step_type, str) or step_type not in CURATED_STEPS:
                    logger.warning(
                        f"{step_prefix}: step type '{step_type}' not in curated steps — "
                        "removing from workflow"
                    )
                    continue
                if not isinstance(step.get("params", {}), dict):
                    errors.append(
                        f"{step_prefix}.params: must be a dict, got {type(step['params']).__name__}"
                    )
                    continue
                _check_columns(step.get("columns", "all_predictors"), f"{step_prefix}.columns")
                valid_steps.append(step)

            if recipe_steps and not valid_steps:
                errors.append(f"{prefix}.recipe_steps: every step was invalid or dropped")
            workflow["recipe_steps"] = valid_steps

            types = [st["type"] for st in valid_steps]
            for j, st_type in enumerate(types):
                if st_type in _ROW_DROPPING_PRECURSORS and "step_naomit" not in types[j + 1:]:
                    errors.append(
                        f"{prefix}.recipe_steps[{j}]: {st_type} must be followed by step_naomit"
                    )

        excluded_vars = workflow.get("excluded_vars")
        if not isinstance(excluded_vars, list):
            errors.append(f"{prefix}.excluded_vars: must be a list")
        else:
            for var in excluded_vars:
                if not isinstance(var, str):
                    errors.append(f"{prefix}.excluded_vars: entries must be strings")
                elif target and var == target:
                    errors.append(f"{prefix}.excluded_vars: cannot exclude the target '{target}'")
                elif known_columns is not None and var not in known_columns:
                    errors.append(f"{prefix}.excluded_vars: unknown column '{var}'")

        name = workflow.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"{prefix}.name: must be a non-empty string")
        description = workflow.get("description")
        if not isinstance(description, str) or not description.strip():
            errors.append(f"{prefix}.description: must be a non-empty string")

    return len(errors) == 0, errors
