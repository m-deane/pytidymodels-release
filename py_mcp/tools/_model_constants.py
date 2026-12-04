"""
Constants for MCP metadata tools.

Extracted here to break the circular import:
  metadata.py -> server.py -> resources/catalogs.py -> metadata.py

This module has no py_mcp imports, so catalogs.py can safely import from here
without triggering the circular chain.

Model and recipe-step identity (names, engines, categories, factories, modules,
supervised flags, and the description strings stored beside them) comes from
the generated catalog. Regenerate with ``python scripts/generate_catalog.py``.
"""

from py_core.catalog import load as _load_catalog

_CATALOG = _load_catalog()

MODEL_CATEGORIES = {}
for _row in _CATALOG["models"]:
    MODEL_CATEGORIES.setdefault(_row["category"], []).append(_row["name"])

MODEL_DESCRIPTIONS = {row["name"]: row["description"] for row in _CATALOG["models"]}

STEP_CATEGORIES = {}
for _row in _CATALOG["steps"]:
    STEP_CATEGORIES.setdefault(_row["category"], []).append((_row["name"], _row["description"]))

METRIC_INFO = {
    "regression": {
        "rmse": "Root mean squared error",
        "mae": "Mean absolute error",
        "mape": "Mean absolute percentage error",
        "smape": "Symmetric mean absolute percentage error",
        "mase": "Mean absolute scaled error",
        "r_squared": "R-squared (coefficient of determination)",
        "rsq_trad": "Traditional R-squared",
        "adjusted_r_squared": "Adjusted R-squared",
        "rse": "Relative squared error",
        "mda": "Mean directional accuracy",
    },
    "classification": {
        "accuracy": "Classification accuracy",
        "precision": "Precision (positive predictive value)",
        "recall": "Recall (sensitivity / true positive rate)",
        "f_meas": "F1 score (harmonic mean of precision and recall)",
        "specificity": "Specificity (true negative rate)",
        "bal_accuracy": "Balanced accuracy",
        "mcc": "Matthews correlation coefficient",
        "roc_auc": "Area under the ROC curve",
        "log_loss": "Logarithmic loss",
        "brier_score": "Brier score for probabilistic predictions",
    },
    "probabilistic": {
        "crps": "Continuous ranked probability score",
        "pinball_loss": "Pinball loss for quantile regression",
        "quantile_score": "Quantile score",
        "weighted_interval_score": "Weighted interval score (WIS; lower is better)",
    },
    "information_criteria": {
        "aic": "Akaike information criterion",
        "bic": "Bayesian information criterion",
        "hqic": "Hannan-Quinn information criterion",
    },
    "diagnostic": {
        "durbin_watson": "Durbin-Watson test for autocorrelation",
        "ljung_box": "Ljung-Box test for autocorrelation",
        "shapiro_wilk": "Shapiro-Wilk normality test",
        "adf_test": "Augmented Dickey-Fuller stationarity test",
    },
}
CONFORMAL_METHODS = {
    "split": {
        "description": "Split conformal prediction",
        "complexity": "O(1) per prediction",
        "tradeoffs": "Fastest method. Uses a held-out calibration set, so less data for training. Best for large datasets where losing some training data is acceptable.",
    },
    "cv+": {
        "description": "Cross-validation+ conformal prediction",
        "complexity": "O(K) per prediction, where K = number of folds",
        "tradeoffs": "Good balance of data efficiency and speed. Uses all data for both training and calibration through cross-validation. Better coverage than split for small-medium datasets.",
    },
    "jackknife+": {
        "description": "Jackknife+ (leave-one-out) conformal prediction",
        "complexity": "O(n) per prediction",
        "tradeoffs": "Tightest intervals and best data efficiency. Very expensive for large datasets due to n model fits. Best for small datasets where interval width matters.",
    },
    "enbpi": {
        "description": "Ensemble batch prediction intervals",
        "complexity": "O(B) per prediction, where B = ensemble size",
        "tradeoffs": "Designed specifically for time series data. Handles temporal dependencies and distribution shifts. Use for any time-ordered forecasting task.",
    },
    "auto": {
        "description": "Automatic method selection based on data and model",
        "complexity": "Varies by selected method",
        "tradeoffs": "Chooses the best method automatically: enbpi for time series, cv+ for <5000 rows, split for larger datasets. Good default choice when unsure.",
    },
}

FORECAST_FREQUENCIES = {
    "D": {"name": "Daily", "description": "One observation per day", "pandas_freq": "D"},
    "W": {"name": "Weekly", "description": "One observation per week", "pandas_freq": "W"},
    "M": {"name": "Monthly", "description": "One observation per month", "pandas_freq": "MS"},
    "Q": {"name": "Quarterly", "description": "One observation per quarter", "pandas_freq": "QS"},
    "Y": {"name": "Yearly", "description": "One observation per year", "pandas_freq": "YS"},
    "H": {"name": "Hourly", "description": "One observation per hour", "pandas_freq": "h"},
    "auto": {
        "name": "Auto-detect",
        "description": "Infer frequency from data index",
        "pandas_freq": None,
    },
}

FEATURE_SELECTION_STEPS = {
    "filter_unsupervised": {
        "description": "Remove features based on statistical properties (no target needed)",
        "steps": [
            {
                "method": "step_corr",
                "description": (
                    "Unsupervised high-correlation filter (recipes::step_corr). "
                    "No outcome. Ties drop the earlier column."
                ),
                "supervised": False,
                "key_params": "threshold (float, default 0.9), method (pearson/spearman/kendall)",
            },
            {
                "method": "step_select_corr",
                "description": (
                    "Outcome-aware correlation filter. Requires outcome. "
                    "Ties drop the later column."
                ),
                "supervised": True,
                "key_params": "outcome (str, required), threshold (float, default 0.9)",
            },
            {
                "method": "step_nzv",
                "description": "Remove near-zero-variance features",
                "supervised": False,
                "key_params": "freq_cut (float, default 19.0), unique_cut (float, default 10.0)",
            },
            {
                "method": "step_zv",
                "description": "Remove zero-variance features",
                "supervised": False,
                "key_params": "columns (selector, default all numeric)",
            },
            {
                "method": "step_filter_missing",
                "description": "Remove features with too many missing values",
                "supervised": False,
                "key_params": "threshold (float, default 0.5 = 50% missing)",
            },
        ],
    },
    "wrapper_supervised": {
        "description": "Iterative methods that train models to evaluate feature subsets",
        "steps": [
            {
                "method": "step_vif",
                "description": "Remove features with high Variance Inflation Factor (multicollinearity)",
                "supervised": False,
                "key_params": "threshold (float, default 10.0), outcome (str)",
            },
            {
                "method": "step_boruta",
                "description": "Boruta all-relevant feature selection (shadow features)",
                "supervised": True,
                "key_params": "outcome (str, required), max_iter (int, default 100), n_estimators (int, default 100)",
            },
            {
                "method": "step_rfe",
                "description": "Recursive feature elimination with cross-validation",
                "supervised": True,
                "key_params": "outcome (str, required), n_features (int), step (int, default 1)",
            },
            {
                "method": "step_pvalue",
                "description": "P-value based feature selection from linear model",
                "supervised": True,
                "key_params": "outcome (str, required), threshold (float, default 0.05)",
            },
            {
                "method": "step_vip",
                "description": "Variable Importance in Projection (PLS-based)",
                "supervised": True,
                "key_params": "outcome (str, required), threshold (float, default 1.0), num_comp (int, default 2)",
            },
            {
                "method": "step_select_lasso",
                "description": "Lasso-based feature selection (L1 regularization)",
                "supervised": True,
                "key_params": "outcome (str, required), alpha (float, default 1.0)",
            },
            {
                "method": "step_select_elastic_net",
                "description": "ElasticNet-based feature selection (L1+L2 regularization)",
                "supervised": True,
                "key_params": "outcome (str, required), alpha (float, default 1.0), l1_ratio (float, default 0.5)",
            },
            {
                "method": "step_select_sgl",
                "description": "Sparse Group LASSO feature selection (group-level + within-group sparsity)",
                "supervised": True,
                "key_params": "outcome (str, required), groups (dict), alpha (float, default 0.5), l1_ratio (float, default 0.5)",
            },
        ],
    },
    "shap_based": {
        "description": "Model-agnostic importance via SHAP values or permutation",
        "steps": [
            {
                "method": "step_select_shap",
                "description": "SHAP-based feature selection with time series CV",
                "supervised": True,
                "key_params": "outcome (str, required), model (sklearn model), top_n (int), threshold (float), cv_type (str, default 'timeseries')",
            },
            {
                "method": "step_select_permutation",
                "description": "Permutation importance with time series CV support",
                "supervised": True,
                "key_params": "outcome (str, required), model (sklearn model), top_n (int), n_repeats (int, default 10)",
            },
            {
                "method": "step_select_powershap",
                "description": "PowerSHAP feature selection with statistical power testing",
                "supervised": True,
                "key_params": "outcome (str, required), model (sklearn model), power_alpha (float, default 0.01), n_iterations (int, default 10)",
            },
            {
                "method": "step_select_shaprfecv",
                "description": "SHAP-based Recursive Feature Elimination with cross-validation",
                "supervised": True,
                "key_params": "outcome (str, required), model (sklearn model), step (int, default 1), cv (int, default 5)",
            },
        ],
    },
    "causal": {
        "description": "Causal discovery methods for time series and general data",
        "steps": [
            {
                "method": "step_select_pcmci",
                "description": "PCMCI causal discovery for time series (requires tigramite)",
                "supervised": True,
                "key_params": "outcome (str, required), tau_max (int, default 3), alpha (float, default 0.05)",
            },
            {
                "method": "step_select_varlingam",
                "description": "VARLiNGAM causal discovery for time series (requires lingam)",
                "supervised": True,
                "key_params": "outcome (str, required), lags (int, default 1), threshold (float, default 0.1)",
            },
            {
                "method": "step_select_granger",
                "description": "Granger causality feature selection (bidirectional + instantaneous)",
                "supervised": True,
                "key_params": "outcome (str, required), max_lag (int, default 4), alpha (float, default 0.05)",
            },
            {
                "method": "step_select_transfer_entropy",
                "description": "Transfer Entropy nonlinear causal detection (no extra dependencies)",
                "supervised": True,
                "key_params": "outcome (str, required), k (int, default 5), embedding_dim (int, default 1), top_n (int, default 10)",
            },
            {
                "method": "step_select_causal_impact",
                "description": "Causal Impact intervention analysis via synthetic controls",
                "supervised": True,
                "key_params": "outcome (str, required), intervention_index (int|str, required), top_n (int, default 10)",
            },
            {
                "method": "step_select_ccm",
                "description": "Convergent Cross Mapping for nonlinear dynamical systems",
                "supervised": True,
                "key_params": "outcome (str, required), embedding_dim (int, default 3), tau (int, default 1), top_n (int, default 10)",
            },
            {
                "method": "step_select_ci_tests",
                "description": "Multiple Conditional Independence tests for robust causal feature selection",
                "supervised": True,
                "key_params": "outcome (str, required), tests (list, default ['parcorr','mutual_info']), alpha (float, default 0.05), top_n (int, default 10)",
            },
            {
                "method": "step_select_ges",
                "description": "Greedy Equivalence Search (GES) score-based DAG structure learning",
                "supervised": True,
                "key_params": "outcome (str, required), score_type (str, default 'bic'), top_n (int, default 10)",
            },
            {
                "method": "step_select_dynotears",
                "description": "DYNOTEARS continuous optimization for time series DAG learning",
                "supervised": True,
                "key_params": "outcome (str, required), max_lag (int, default 1), top_n (int, default 10), lambda_1 (float, default 0.01)",
            },
            {
                "method": "step_select_dowhy",
                "description": "DoWhy causal inference framework with backdoor adjustment",
                "supervised": True,
                "key_params": "outcome (str, required), treatment_cols (list, optional), method (str, default 'backdoor'), top_n (int, default 10)",
            },
            {
                "method": "step_select_iv",
                "description": "Instrumental Variables 2SLS estimation for causal inference with unmeasured confounding",
                "supervised": True,
                "key_params": "outcome (str, required), treatment_col (str, required), instrument_cols (list, required), top_n (int, default 10)",
            },
        ],
    },
    "genetic": {
        "description": "Evolutionary optimization of feature subsets",
        "steps": [
            {
                "method": "step_select_genetic_algorithm",
                "description": "Genetic algorithm feature selection (single or multi-objective NSGA-II)",
                "supervised": True,
                "key_params": "outcome (str, required), model (ModelSpec), metric (str, default 'rmse'), top_n (int), constraints (dict)",
            },
            {
                "method": "step_select_genetic_rl",
                "description": "GA+RL hybrid feature selection — learned RL mutation policy steers the genetic algorithm",
                "supervised": True,
                "key_params": "outcome (str, required), model (ModelSpec), metric (str, default 'rmse'), generations (int), population_size (int)",
            },
        ],
    },
    "ensemble": {
        "description": "Meta-selection that combines, aggregates, or stabilizes multiple base selectors",
        "steps": [
            {
                "method": "step_select_two_stage",
                "description": "Run selector A then selector B on the remainder (e.g. VIF then Lasso)",
                "supervised": True,
                "key_params": "first (step instance), second (step instance)",
            },
            {
                "method": "step_select_screening",
                "description": "Two-stage selection: fast screening pass then a refined selector on the survivors",
                "supervised": True,
                "key_params": "outcome (str, required), screen_step (selection step), select_step (selection step)",
            },
            {
                "method": "step_select_consensus_boruta",
                "description": "Multi-run Boruta with bootstrap aggregation for robust all-relevant selection",
                "supervised": True,
                "key_params": "outcome (str, required), n_runs (int, default 10), consensus_threshold (float, default 0.5), max_iter (int, default 100)",
            },
            {
                "method": "step_select_ensemble",
                "description": "Combine multiple feature-selection methods via voting or rank aggregation",
                "supervised": True,
                "key_params": "outcome (str, required), base_steps (list of selection steps), method ('voting'/'rank'), threshold (float)",
            },
            {
                "method": "step_select_aggregator",
                "description": "Aggregate results from multiple already-prepared selection steps into a consensus set",
                "supervised": True,
                "key_params": "base_steps (list of prepared selection steps), method ('union'/'intersection'/'vote'), min_votes (int)",
            },
        ],
    },
    "timeseries_selection": {
        "description": "Time-series-aware and vintage-context-aware feature selection",
        "steps": [
            {
                "method": "step_select_autocorr_filter",
                "description": "Remove features whose ACF profile doesn't match the target's temporal dynamics",
                "supervised": True,
                "key_params": "lags (List[int], default [1,2,3]), threshold (float, default 0.5), method ('pearson'/'spearman')",
            },
            {
                "method": "step_select_ts_stability",
                "description": "Require features to be selected consistently across TimeSeriesSplit folds (wraps any base step)",
                "supervised": True,
                "key_params": "base_step (selection step instance), frequency_threshold (float, default 0.7), n_splits (int, default 5)",
            },
            {
                "method": "step_select_fold_aware_importance",
                "description": "RF importance with holdout/embargo leakage guards; aligns holdout to as_of_date in vintage mode",
                "supervised": True,
                "key_params": "top_n (int), guard ('holdout'/'embargo'/'none'), holdout_frac (float, default 0.2), n_estimators (int, default 100)",
            },
            {
                "method": "step_select_block_permutation",
                "description": "Block permutation importance — shuffles contiguous blocks to preserve autocorrelation",
                "supervised": True,
                "key_params": "top_n (int), block_size (int, default 20), n_repeats (int, default 5), n_estimators (int, default 100)",
            },
            {
                "method": "step_select_grouped",
                "description": "Two-phase panel selection: pooled RF importance then optional per-group pruning",
                "supervised": True,
                "key_params": "group_col (str, required), top_n (int), pool_mode ('pooled_then_prune'/'pooled_only'), local_threshold (float, default 0.1)",
            },
            {
                "method": "step_select_regime_aware",
                "description": "Regime-switching feature selection — selects features per detected regime in time series",
                "supervised": True,
                "key_params": "outcome (str, required), n_regimes (int, default 2), top_n (int), regime_method (str)",
            },
        ],
    },
    "statistical_guarantees": {
        "description": "Selection methods with formal statistical guarantees (FDR, nonlinearity, domain rules)",
        "steps": [
            {
                "method": "step_select_hsic_lasso",
                "description": "HSIC Lasso nonlinear feature selection — detects nonlinear dependencies (requires pip install -e '.[hsic]')",
                "supervised": True,
                "key_params": "n_features (int, default 10), B (int, default 0), kernel_type ('Gaussian'/'Delta')",
            },
            {
                "method": "step_select_knockoff",
                "description": "Knockoff FDR-controlled selection — statistical guarantee on false discovery rate (requires pip install -e '.[knockoff]')",
                "supervised": True,
                "key_params": "fdr_level (float, default 0.1), ko_type ('gaussian'/'sdp'), statistic ('lasso'/'ridge'/'dlasso')",
            },
            {
                "method": "step_select_domain_constraints",
                "description": "Enforce must_keep / forbidden / monotonicity domain rules (y optional — not a supervised step)",
                "supervised": False,
                "key_params": "must_keep (List[str]), forbidden (List[str]), monotonicity (Dict[str,str]), on_violation ('remove'/'warn'/'error')",
            },
            {
                "method": "step_select_for_model",
                "description": "Route to model-type-appropriate selection: tree→RF, linear→VIF, ts→ADF, neural→f_regression",
                "supervised": True,
                "key_params": "model_type ('tree'/'linear'/'ts'/'neural'/'unknown'), top_n (int), threshold (float)",
            },
        ],
    },
    "advanced": {
        "description": "Specialized selection for interpretability and relevance/redundancy trade-offs",
        "steps": [
            {
                "method": "step_mrmr",
                "description": "Minimum Redundancy Maximum Relevance feature selection",
                "supervised": True,
                "key_params": "outcome (str, required), n_features (int), relevance_method (str, default 'f_regression')",
            },
            {
                "method": "step_select_monotonic",
                "description": "Keep only features with a (near-)monotonic relationship to the outcome",
                "supervised": True,
                "key_params": "outcome (str, required), threshold (float), method ('spearman'/'mutual_info'), direction (str)",
            },
        ],
    },
}

AUTOML_PRESETS = {
    "quick": {
        "description": "Fast exploration with minimal tuning",
        "models": ["linear_reg", "decision_tree", "boost_tree"],
        "engines": {"linear_reg": "sklearn", "decision_tree": "sklearn", "boost_tree": "xgboost"},
        "cv_strategy": "time_series_cv(folds=3)",
        "tuning": "No tuning (default hyperparameters)",
        "estimated_time": "< 1 minute",
    },
    "interpretable": {
        "description": "Interpretable models for stakeholder-friendly results",
        "models": ["linear_reg", "decision_tree", "gen_additive_mod"],
        "engines": {
            "linear_reg": "sklearn",
            "decision_tree": "sklearn",
            "gen_additive_mod": "pygam",
        },
        "cv_strategy": "time_series_cv(folds=5)",
        "tuning": "Grid search on key parameters",
        "estimated_time": "1-5 minutes",
    },
    "full": {
        "description": "Comprehensive model comparison with tuning",
        "models": ["linear_reg", "rand_forest", "boost_tree", "svm_rbf", "mlp"],
        "engines": {
            "linear_reg": "sklearn",
            "rand_forest": "sklearn",
            "boost_tree": "xgboost",
            "svm_rbf": "sklearn",
            "mlp": "sklearn",
        },
        "cv_strategy": "time_series_cv(folds=5)",
        "tuning": "Bayesian optimization (20 iterations)",
        "estimated_time": "5-30 minutes",
    },
    "ts": {
        "description": "Time series specialist models",
        "models": ["arima_reg", "exp_smoothing", "prophet_reg", "stl_reg"],
        "engines": {
            "arima_reg": "statsmodels",
            "exp_smoothing": "statsmodels",
            "prophet_reg": "prophet",
            "stl_reg": "statsmodels",
        },
        "cv_strategy": "time_series_cv(folds=5, expanding=True)",
        "tuning": "Grid search on seasonal/order parameters",
        "estimated_time": "2-10 minutes",
    },
    "boosting": {
        "description": "Gradient boosting comparison with tuning",
        "models": ["boost_tree"],
        "engines": {"boost_tree": ["xgboost", "lightgbm", "catboost"]},
        "cv_strategy": "time_series_cv(folds=5)",
        "tuning": "Bayesian optimization per engine (30 iterations)",
        "estimated_time": "5-20 minutes",
    },
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _get_engine_registry():
    """Import and return ENGINE_REGISTRY."""
    from py_parsnip.engine_registry import ENGINE_REGISTRY

    return ENGINE_REGISTRY


def _get_engines_for_model(model_type: str) -> list[str]:
    """Return list of engine names for a model type."""
    registry = _get_engine_registry()
    return sorted([k[1] for k in registry if k[0] == model_type])
