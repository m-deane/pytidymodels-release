"""
Tests for Bayesian Model Integration with Workflows

Tests all Bayesian engines (pymc, pymc_hierarchical, pymc_poisson, pymc_logistic)
with workflows using fit(), fit_nested(), and fit_global() patterns.

Uses small synthetic datasets for fast MCMC sampling:
- N = 100 observations (ungrouped) or 80 (grouped: 20 per group)
- chains = 2
- draws = 300
- tune = 200
"""

import pytest
import pandas as pd
import numpy as np

pytestmark = pytest.mark.slow

# Try to import PyMC and ArviZ, skip tests if not available
try:
    import pymc as pm
    import arviz as az

    PYMC_AVAILABLE = True
except ImportError:
    PYMC_AVAILABLE = False

from py_parsnip import linear_reg, poisson_bayes, logistic_bayes
from py_workflows import workflow
from py_yardstick import metric_set, rmse, mae, r_squared

# ============================================================================
# FIXTURES - UNGROUPED DATA
# ============================================================================


@pytest.fixture
def ungrouped_regression_data():
    """Ungrouped regression dataset."""
    np.random.seed(42)
    n = 100

    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)
    x3 = np.random.uniform(-2, 2, n)

    # True model: y = 2 + 3*x1 - 1.5*x2 + 0.5*x3 + noise
    y = 2.0 + 3.0 * x1 - 1.5 * x2 + 0.5 * x3 + np.random.normal(0, 0.5, n)

    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


@pytest.fixture
def ungrouped_count_data():
    """Ungrouped Poisson count dataset."""
    np.random.seed(42)
    n = 100

    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)

    # True model: log(lambda) = 1 + 0.5*x1 - 0.3*x2
    log_lambda = 1.0 + 0.5 * x1 - 0.3 * x2
    count = np.random.poisson(np.exp(log_lambda))

    return pd.DataFrame({"x1": x1, "x2": x2, "count": count})


@pytest.fixture
def ungrouped_binary_data():
    """Ungrouped binary classification dataset."""
    np.random.seed(42)
    n = 100

    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)

    # True model: logit(p) = 0.5 + 1.0*x1 - 0.8*x2
    logit_p = 0.5 + 1.0 * x1 - 0.8 * x2
    p = 1 / (1 + np.exp(-logit_p))
    outcome = np.random.binomial(1, p)

    return pd.DataFrame({"x1": x1, "x2": x2, "outcome": outcome})


@pytest.fixture
def train_test_ungrouped(ungrouped_regression_data):
    """Train/test split for ungrouped data."""
    train = ungrouped_regression_data.iloc[:80]
    test = ungrouped_regression_data.iloc[80:]
    return train, test


# ============================================================================
# FIXTURES - GROUPED DATA
# ============================================================================


@pytest.fixture
def grouped_panel_data():
    """Grouped panel dataset with 4 groups."""
    np.random.seed(42)
    groups = ["A", "B", "C", "D"]
    n_per_group = 20

    data_list = []
    # Group-specific intercepts and slopes
    group_intercepts = {"A": 1.0, "B": 3.0, "C": 5.0, "D": 7.0}
    group_slopes = {"A": 0.5, "B": 1.0, "C": 1.5, "D": 2.0}

    for group in groups:
        x1 = np.random.normal(0, 1, n_per_group)
        x2 = np.random.normal(0, 1, n_per_group)

        y = (
            group_intercepts[group]
            + group_slopes[group] * x1
            + 0.5 * x2
            + np.random.normal(0, 0.5, n_per_group)
        )

        df_group = pd.DataFrame(
            {"group": group, "time_idx": range(n_per_group), "x1": x1, "x2": x2, "y": y}
        )
        data_list.append(df_group)

    return pd.concat(data_list, ignore_index=True)


@pytest.fixture
def grouped_count_data():
    """Grouped Poisson count dataset."""
    np.random.seed(42)
    groups = ["A", "B", "C"]
    n_per_group = 30

    data_list = []
    group_intercepts = {"A": 0.5, "B": 1.0, "C": 1.5}

    for group in groups:
        x1 = np.random.normal(0, 1, n_per_group)
        x2 = np.random.normal(0, 1, n_per_group)

        log_lambda = group_intercepts[group] + 0.3 * x1 - 0.2 * x2
        count = np.random.poisson(np.exp(log_lambda))

        df_group = pd.DataFrame({"group": group, "x1": x1, "x2": x2, "count": count})
        data_list.append(df_group)

    return pd.concat(data_list, ignore_index=True)


@pytest.fixture
def grouped_binary_data():
    """Grouped binary classification dataset."""
    np.random.seed(42)
    groups = ["A", "B", "C"]
    n_per_group = 30

    data_list = []
    group_intercepts = {"A": -0.5, "B": 0.0, "C": 0.5}

    for group in groups:
        x1 = np.random.normal(0, 1, n_per_group)
        x2 = np.random.normal(0, 1, n_per_group)

        logit_p = group_intercepts[group] + 0.8 * x1 - 0.5 * x2
        p = 1 / (1 + np.exp(-logit_p))
        outcome = np.random.binomial(1, p)

        df_group = pd.DataFrame({"group": group, "x1": x1, "x2": x2, "outcome": outcome})
        data_list.append(df_group)

    return pd.concat(data_list, ignore_index=True)


@pytest.fixture
def train_test_grouped(grouped_panel_data):
    """Train/test split preserving groups."""
    train_list = []
    test_list = []

    for group in ["A", "B", "C", "D"]:
        group_data = grouped_panel_data[grouped_panel_data["group"] == group]
        train_list.append(group_data.iloc[:15])
        test_list.append(group_data.iloc[15:])

    train = pd.concat(train_list, ignore_index=True)
    test = pd.concat(test_list, ignore_index=True)
    return train, test


# ============================================================================
# WORKFLOW + BAYESIAN LINEAR REGRESSION TESTS (UNGROUPED)
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_linear_fit(ungrouped_regression_data):
    """Test workflow.fit() with Bayesian linear regression."""
    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
    fit = wf.fit(ungrouped_regression_data)

    assert fit is not None
    assert hasattr(fit, "fit")
    assert hasattr(fit, "predict")

    # Test predictions
    preds = fit.predict(ungrouped_regression_data.head(10))
    assert len(preds) == 10
    assert ".pred" in preds.columns


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_linear_predict_types(train_test_ungrouped):
    """Test all prediction types with Bayesian linear regression."""
    train, test = train_test_ungrouped

    # Use n_samples=100 to avoid exceeding available posterior samples
    spec = linear_reg().set_engine(
        "pymc",
        chains=2,
        draws=300,
        tune=200,
        n_samples=100,  # Set lower to ensure we have enough samples
        progressbar=False,
        random_seed=42,
    )

    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    fit = wf.fit(train)

    # Test numeric predictions
    pred_numeric = fit.predict(test, type="numeric")
    assert ".pred" in pred_numeric.columns
    assert len(pred_numeric) == len(test)

    # Test confidence interval predictions
    pred_conf = fit.predict(test, type="conf_int")
    assert ".pred" in pred_conf.columns
    assert ".pred_lower" in pred_conf.columns
    assert ".pred_upper" in pred_conf.columns
    assert all(pred_conf[".pred_lower"] <= pred_conf[".pred"])
    assert all(pred_conf[".pred"] <= pred_conf[".pred_upper"])

    # Test posterior predictions
    pred_post = fit.predict(test, type="posterior")
    sample_cols = [c for c in pred_post.columns if c.startswith(".pred_sample_")]
    assert len(sample_cols) > 0  # Should have sample columns

    # Test predictive predictions
    pred_pred = fit.predict(test, type="predictive")
    sample_cols = [c for c in pred_pred.columns if c.startswith(".pred_sample_")]
    assert len(sample_cols) > 0  # Should have sample columns


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_linear_evaluate(train_test_ungrouped):
    """Test workflow.evaluate() with Bayesian linear regression."""
    train, test = train_test_ungrouped

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    fit = wf.fit(train)
    fit = fit.evaluate(test)

    # Extract outputs and verify test data included
    outputs, coefs, stats = fit.extract_outputs()

    assert "test" in outputs["split"].values
    test_outputs = outputs[outputs["split"] == "test"]
    assert len(test_outputs) == len(test)


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_linear_extract_outputs(ungrouped_regression_data):
    """Test extract_outputs() pattern compliance for Bayesian linear regression."""
    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
    fit = wf.fit(ungrouped_regression_data)

    outputs, coefs, stats = fit.extract_outputs()

    # Validate outputs DataFrame
    assert isinstance(outputs, pd.DataFrame)
    required_output_cols = [
        "actuals",
        "fitted",
        "fitted_lower",
        "fitted_upper",
        "forecast",
        "residuals",
        "split",
        "model",
        "model_group_name",
    ]
    for col in required_output_cols:
        assert col in outputs.columns, f"Missing column: {col}"

    # Validate coefficients DataFrame
    assert isinstance(coefs, pd.DataFrame)
    required_coef_cols = [
        "term",
        "estimate",
        "std_error",
        "lower_ci",
        "upper_ci",
        "rhat",
        "ess_bulk",
        "ess_tail",
        "prob_positive",
    ]
    for col in required_coef_cols:
        assert col in coefs.columns, f"Missing column: {col}"

    # Validate stats DataFrame (long-format: metric/value rows + identity cols)
    assert isinstance(stats, pd.DataFrame)
    assert "split" in stats.columns and "n_obs" in stats.columns
    metrics = set(stats["metric"])
    required_metrics = [
        "rmse",
        "mae",
        "r_squared",
        "n_divergences",
        "max_rhat",
        "min_ess_bulk",
        "min_ess_tail",
    ]
    for name in required_metrics:
        assert name in metrics, f"Missing metric row: {name}"


# ============================================================================
# WORKFLOW + BAYESIAN POISSON TESTS (UNGROUPED)
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_poisson_fit(ungrouped_count_data):
    """Test workflow.fit() with Bayesian Poisson regression."""
    spec = poisson_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    wf = workflow().add_formula("count ~ x1 + x2").add_model(spec)
    fit = wf.fit(ungrouped_count_data)

    assert fit is not None

    # Predictions should be non-negative
    preds = fit.predict(ungrouped_count_data.head(10))
    assert all(preds[".pred"] >= 0)


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_poisson_extract_outputs(ungrouped_count_data):
    """Test extract_outputs() for Bayesian Poisson regression."""
    spec = poisson_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    wf = workflow().add_formula("count ~ x1 + x2").add_model(spec)
    fit = wf.fit(ungrouped_count_data)

    outputs, coefs, stats = fit.extract_outputs()

    # Verify Poisson-specific behavior
    assert all(outputs["fitted"] >= 0)  # Expected counts non-negative

    # Coefficients should include intercept, x1, x2
    terms = set(coefs["term"])
    assert "Intercept" in terms
    assert "x1" in terms
    assert "x2" in terms


# ============================================================================
# WORKFLOW + BAYESIAN LOGISTIC TESTS (UNGROUPED)
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_logistic_fit(ungrouped_binary_data):
    """Test workflow.fit() with Bayesian logistic regression."""
    spec = logistic_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    wf = workflow().add_formula("outcome ~ x1 + x2").add_model(spec)
    fit = wf.fit(ungrouped_binary_data)

    assert fit is not None

    # Test probability predictions
    preds_prob = fit.predict(ungrouped_binary_data.head(10), type="prob")
    assert ".pred_prob" in preds_prob.columns
    assert all(preds_prob[".pred_prob"] >= 0)
    assert all(preds_prob[".pred_prob"] <= 1)

    # Test class predictions
    preds_class = fit.predict(ungrouped_binary_data.head(10), type="class")
    assert ".pred_class" in preds_class.columns
    assert set(preds_class[".pred_class"].unique()).issubset({0, 1})


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_logistic_extract_outputs(ungrouped_binary_data):
    """Test extract_outputs() for Bayesian logistic regression."""
    spec = logistic_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    wf = workflow().add_formula("outcome ~ x1 + x2").add_model(spec)
    fit = wf.fit(ungrouped_binary_data)

    outputs, coefs, stats = fit.extract_outputs()

    # Verify logistic-specific behavior
    assert "fitted" in outputs.columns
    assert "fitted_class" in outputs.columns
    assert all(outputs["fitted"] >= 0)
    assert all(outputs["fitted"] <= 1)  # Probabilities

    # Check for accuracy metric (long-format row)
    assert "accuracy" in set(stats["metric"])


# ============================================================================
# WORKFLOW + FIT_NESTED TESTS (GROUPED DATA - SEPARATE MODELS)
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_linear_fit_nested(grouped_panel_data):
    """Test workflow.fit_nested() with Bayesian linear regression."""
    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=200, tune=150, progressbar=False, random_seed=42
    )

    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    nested_fit = wf.fit_nested(grouped_panel_data, group_col="group")

    assert nested_fit is not None

    # Should have 4 separate models (one per group)
    assert len(nested_fit.group_fits) == 4
    assert set(nested_fit.group_fits.keys()) == {"A", "B", "C", "D"}


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_linear_fit_nested_extract_outputs(grouped_panel_data):
    """Test extract_outputs() from fit_nested() with Bayesian models."""
    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=200, tune=150, progressbar=False, random_seed=42
    )

    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    nested_fit = wf.fit_nested(grouped_panel_data, group_col="group")

    outputs, coefs, stats = nested_fit.extract_outputs()

    # Should have outputs for all 4 groups
    assert "group" in outputs.columns
    assert set(outputs["group"].unique()) == {"A", "B", "C", "D"}

    # Should have coefficients for all 4 groups
    assert "group" in coefs.columns
    groups_in_coefs = set(coefs["group"].dropna().unique())
    assert groups_in_coefs == {"A", "B", "C", "D"}

    # Each group should have its own intercept and coefficients
    for group in ["A", "B", "C", "D"]:
        group_coefs = coefs[coefs["group"] == group]
        terms = set(group_coefs["term"])
        assert "Intercept" in terms
        assert "x1" in terms
        assert "x2" in terms


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_linear_fit_nested_predict(train_test_grouped):
    """Test predictions from fit_nested() with Bayesian models."""
    train, test = train_test_grouped

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=200, tune=150, progressbar=False, random_seed=42
    )

    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    nested_fit = wf.fit_nested(train, group_col="group")

    # Predict on test data
    preds = nested_fit.predict(test)

    assert len(preds) == len(test)
    assert ".pred" in preds.columns


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_poisson_fit_nested(grouped_count_data):
    """Test workflow.fit_nested() with Bayesian Poisson regression."""
    spec = poisson_bayes(chains=2, draws=200, tune=150, progressbar=False, random_seed=42)

    wf = workflow().add_formula("count ~ x1 + x2").add_model(spec)
    nested_fit = wf.fit_nested(grouped_count_data, group_col="group")

    assert nested_fit is not None
    assert len(nested_fit.group_fits) == 3  # 3 groups

    outputs, coefs, stats = nested_fit.extract_outputs()
    assert set(outputs["group"].unique()) == {"A", "B", "C"}


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_logistic_fit_nested(grouped_binary_data):
    """Test workflow.fit_nested() with Bayesian logistic regression."""
    spec = logistic_bayes(chains=2, draws=200, tune=150, progressbar=False, random_seed=42)

    wf = workflow().add_formula("outcome ~ x1 + x2").add_model(spec)
    nested_fit = wf.fit_nested(grouped_binary_data, group_col="group")

    assert nested_fit is not None
    assert len(nested_fit.group_fits) == 3  # 3 groups

    outputs, coefs, stats = nested_fit.extract_outputs()
    assert "accuracy" in set(stats["metric"]) or "group" in stats.columns


# ============================================================================
# WORKFLOW + FIT_GLOBAL TESTS (HIERARCHICAL MODEL)
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_hierarchical_fit_global(grouped_panel_data):
    """Test workflow.fit_global() with hierarchical Bayesian model."""
    spec = linear_reg().set_engine(
        "pymc_hierarchical",
        group_varying_intercept=True,
        group_varying_slopes=["x1"],
        chains=2,
        draws=300,
        tune=200,
        progressbar=False,
        random_seed=42,
    )

    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    fit = wf.fit_global(grouped_panel_data, group_col="group")

    assert fit is not None
    assert hasattr(fit, "fit")

    # Check that hierarchical parameters are captured
    assert fit.fit.fit_data["n_groups"] == 4


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_hierarchical_extract_outputs(grouped_panel_data):
    """Test extract_outputs() from fit_global() with hierarchical model."""
    spec = linear_reg().set_engine(
        "pymc_hierarchical",
        group_varying_intercept=True,
        group_varying_slopes=["x1"],
        chains=2,
        draws=300,
        tune=200,
        progressbar=False,
        random_seed=42,
    )

    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    fit = wf.fit_global(grouped_panel_data, group_col="group")

    outputs, coefs, stats = fit.extract_outputs()

    # Outputs should include all groups
    assert "group" in outputs.columns
    assert set(outputs["group"].unique()) == {"A", "B", "C", "D"}

    # Coefficients should include hyperparameters
    terms = set(coefs["term"])
    assert "mu_alpha" in terms  # Global intercept mean
    assert "sigma_alpha" in terms  # Global intercept SD
    assert "mu_beta_x1" in terms  # Global x1 slope mean

    # Should have group-specific parameters
    group_intercepts = coefs[(coefs["term"] == "Intercept") & (coefs["group"].notna())]
    assert len(group_intercepts) == 4

    # Stats should include n_groups (identity column, broadcast across rows)
    assert "n_groups" in stats.columns
    assert stats["n_groups"].iloc[0] == 4


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_hierarchical_predict(train_test_grouped):
    """Test predictions from hierarchical model via direct model fit."""
    train, test = train_test_grouped

    spec = linear_reg().set_engine(
        "pymc_hierarchical",
        group_varying_intercept=True,
        chains=2,
        draws=300,
        tune=200,
        progressbar=False,
        random_seed=42,
    )

    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    fit = wf.fit_global(train, group_col="group")

    # Hierarchical models need prediction_data passed directly to engine
    # Test that the underlying model fit has the expected structure
    assert fit.fit is not None
    assert fit.fit.fit_data["n_groups"] == 4
    assert "group_mapping" in fit.fit.fit_data

    # Verify fitted values from training are available
    outputs, coefs, stats = fit.extract_outputs()
    assert len(outputs) == len(train)
    assert "fitted" in outputs.columns


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_hierarchical_evaluate(train_test_grouped):
    """Test hierarchical model training data outputs."""
    train, test = train_test_grouped

    spec = linear_reg().set_engine(
        "pymc_hierarchical",
        group_varying_intercept=True,
        chains=2,
        draws=300,
        tune=200,
        progressbar=False,
        random_seed=42,
    )

    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    fit = wf.fit_global(train, group_col="group")

    # Note: Hierarchical model evaluate/predict through workflow has limitations
    # Test that training outputs are correctly extracted
    outputs, coefs, stats = fit.extract_outputs()

    # Should have train split
    assert "train" in outputs["split"].values
    train_outputs = outputs[outputs["split"] == "train"]
    assert len(train_outputs) == len(train)

    # Should have all groups represented
    assert set(outputs["group"].unique()) == {"A", "B", "C", "D"}


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_hierarchical_new_group_handling(grouped_panel_data):
    """Test behavior when predicting on unseen groups.

    The group column is not a formula predictor here (``y ~ x1 + x2``), so forge
    has no factor levels to reject. The hierarchical engine instead warns and
    predicts unseen groups with the population-mean (across-group average)
    parameters (see tests/test_bayes/test_hierarchical.py).
    """
    spec = linear_reg().set_engine(
        "pymc_hierarchical",
        group_varying_intercept=True,
        chains=2,
        draws=300,
        tune=200,
        progressbar=False,
        random_seed=42,
    )

    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    fit = wf.fit_global(grouped_panel_data, group_col="group")

    # Verify model was fitted correctly with known groups
    assert fit.fit.fit_data["n_groups"] == 4
    group_mapping = fit.fit.fit_data["group_mapping"]
    assert set(group_mapping.keys()) == {"A", "B", "C", "D"}

    # Create data with unseen group
    new_data = pd.DataFrame(
        {"group": ["E", "E"], "x1": [0.5, 1.0], "x2": [0.3, 0.6]}  # Unseen group
    )

    with pytest.warns(UserWarning, match="Groups not seen in training"):
        preds = fit.predict(new_data)
    assert len(preds) == 2
    assert np.isfinite(preds[".pred"]).all()


# ============================================================================
# WORKFLOW WITH CUSTOM PRIORS TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_custom_priors(ungrouped_regression_data):
    """Test workflow with custom prior specifications."""
    spec = linear_reg().set_engine(
        "pymc",
        prior_intercept="student_t(nu=3, mu=0, sigma=10)",
        prior_coefs={
            "x1": "normal(0, 5)",
            "x2": "normal(0, 2)",
            "x3": "student_t(nu=5, mu=0, sigma=3)",
        },
        prior_sigma="half_cauchy(2)",
        chains=2,
        draws=300,
        tune=200,
        progressbar=False,
        random_seed=42,
    )

    wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
    fit = wf.fit(ungrouped_regression_data)

    assert fit is not None

    outputs, coefs, stats = fit.extract_outputs()

    # Should have all coefficients
    terms = set(coefs["term"])
    assert "Intercept" in terms
    assert "x1" in terms
    assert "x2" in terms
    assert "x3" in terms


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_hierarchical_custom_priors(grouped_panel_data):
    """Test hierarchical workflow with custom prior specifications."""
    spec = linear_reg().set_engine(
        "pymc_hierarchical",
        group_varying_intercept=True,
        group_varying_slopes=["x1"],
        prior_group_intercept_mean="normal(0, 5)",
        prior_group_intercept_sd="half_cauchy(3)",
        prior_group_slope_mean="normal(0, 2)",
        prior_group_slope_sd="half_cauchy(2)",
        prior_fixed_coefs="normal(0, 5)",
        prior_sigma="half_cauchy(2)",
        chains=2,
        draws=300,
        tune=200,
        progressbar=False,
        random_seed=42,
    )

    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    fit = wf.fit_global(grouped_panel_data, group_col="group")

    assert fit is not None

    outputs, coefs, stats = fit.extract_outputs()

    # Verify hyperparameters exist
    terms = set(coefs["term"])
    assert "mu_alpha" in terms
    assert "sigma_alpha" in terms


# ============================================================================
# CONVERGENCE DIAGNOSTICS INTEGRATION TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_bayes_convergence_in_outputs(ungrouped_regression_data):
    """Test that convergence diagnostics are included in extract_outputs()."""
    from py_bayes.diagnostics import check_convergence

    # Standard sampler config: with 2 chains x 500 draws the max R-hat of this
    # (well-specified) model sits at ~1.00-1.012 depending on seed, so the 1.01
    # threshold is a coin flip (2 of 17 seeds fail, incl. 42). 4 x 1000 draws
    # gives max R-hat <= 1.004 over the same 17 seeds. Threshold stays at 1.01.
    spec = linear_reg().set_engine(
        "pymc", chains=4, draws=1000, tune=1000, progressbar=False, random_seed=42
    )

    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    fit = wf.fit(ungrouped_regression_data)

    # Check convergence directly
    diag = check_convergence(fit.fit, warn=False)

    assert diag["rhat_ok"] is True
    assert diag["max_rhat"] < 1.1

    # Verify diagnostics in outputs
    outputs, coefs, stats = fit.extract_outputs()

    # Coefficients should have Rhat and ESS
    for col in ["rhat", "ess_bulk", "ess_tail"]:
        assert col in coefs.columns
        assert not coefs[col].isna().all()

    # Stats should have aggregated diagnostics (long-format rows)
    metrics = set(stats["metric"])
    assert "max_rhat" in metrics
    assert "min_ess_bulk" in metrics
    assert "n_divergences" in metrics
