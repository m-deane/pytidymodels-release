"""
Tests for extract_outputs() Pattern Compliance in Bayesian Models

Verifies that all Bayesian engines (pymc, pymc_hierarchical, pymc_poisson, pymc_logistic)
comply with the standard three-DataFrame extract_outputs() pattern:
1. outputs: Observation-level data (actuals, fitted, residuals, etc.)
2. coefficients: Model parameters with Bayesian diagnostics
3. stats: Model-level statistics and convergence diagnostics

Tests verify:
- Required columns are present in each DataFrame
- Bayesian-specific columns (rhat, ess, credible intervals, etc.)
- Data types and value ranges are correct
- Train/test split handling
- Group-level outputs for hierarchical models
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

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def linear_data():
    """Linear regression data."""
    np.random.seed(42)
    n = 80

    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)
    x3 = np.random.normal(0, 1, n)

    y = 2.0 + 3.0 * x1 - 1.5 * x2 + 0.5 * x3 + np.random.normal(0, 0.5, n)

    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


@pytest.fixture
def count_data():
    """Poisson count data."""
    np.random.seed(42)
    n = 80

    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)

    log_lambda = 1.0 + 0.5 * x1 - 0.3 * x2
    count = np.random.poisson(np.exp(log_lambda))

    return pd.DataFrame({"x1": x1, "x2": x2, "count": count})


@pytest.fixture
def binary_data():
    """Binary classification data."""
    np.random.seed(42)
    n = 80

    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)

    logit_p = 0.5 + 1.0 * x1 - 0.8 * x2
    p = 1 / (1 + np.exp(-logit_p))
    outcome = np.random.binomial(1, p)

    return pd.DataFrame({"x1": x1, "x2": x2, "outcome": outcome})


@pytest.fixture
def grouped_data():
    """Grouped panel data for hierarchical models."""
    np.random.seed(42)
    groups = ["A", "B", "C"]
    n_per_group = 25

    data_list = []
    group_intercepts = {"A": 1.0, "B": 3.0, "C": 5.0}
    group_slopes = {"A": 0.5, "B": 1.0, "C": 1.5}

    for group in groups:
        x1 = np.random.normal(0, 1, n_per_group)
        x2 = np.random.normal(0, 1, n_per_group)

        y = (
            group_intercepts[group]
            + group_slopes[group] * x1
            + 0.5 * x2
            + np.random.normal(0, 0.5, n_per_group)
        )

        df = pd.DataFrame({"group": group, "x1": x1, "x2": x2, "y": y})
        data_list.append(df)

    return pd.concat(data_list, ignore_index=True)


@pytest.fixture
def train_test_linear(linear_data):
    """Train/test split for linear data."""
    train = linear_data.iloc[:60]
    test = linear_data.iloc[60:]
    return train, test


# ============================================================================
# HELPER FUNCTIONS FOR VALIDATION
# ============================================================================


def validate_outputs_dataframe(outputs, model_type, has_test=False):
    """Validate the outputs DataFrame structure."""
    # Required columns for all models
    required_cols = ["actuals", "fitted", "residuals", "split", "model", "model_group_name"]

    for col in required_cols:
        assert col in outputs.columns, f"Missing required column: {col}"

    # Check Bayesian-specific columns (credible intervals)
    if model_type in ["linear_reg", "poisson_bayes"]:
        assert "fitted_lower" in outputs.columns, "Missing fitted_lower for credible intervals"
        assert "fitted_upper" in outputs.columns, "Missing fitted_upper for credible intervals"

    # Check forecast column (should be combination of actuals and fitted)
    assert "forecast" in outputs.columns, "Missing forecast column"

    # Check split values
    if has_test:
        assert set(outputs["split"].unique()) == {"train", "test"}, "Missing train/test splits"
    else:
        assert "train" in outputs["split"].values, "Missing train split"

    # Check data types
    assert outputs["actuals"].dtype in [np.float64, np.float32, np.int64], "Invalid actuals dtype"
    assert outputs["fitted"].dtype in [np.float64, np.float32], "Invalid fitted dtype"

    return True


def validate_coefficients_dataframe(coefs, expected_terms):
    """Validate the coefficients DataFrame structure."""
    # Required columns
    required_cols = [
        "term",
        "estimate",
        "std_error",
        "lower_ci",
        "upper_ci",
        "model",
        "model_group_name",
    ]

    for col in required_cols:
        assert col in coefs.columns, f"Missing required column: {col}"

    # Bayesian-specific columns
    bayesian_cols = ["rhat", "ess_bulk", "ess_tail", "prob_positive"]
    for col in bayesian_cols:
        assert col in coefs.columns, f"Missing Bayesian diagnostic column: {col}"

    # Check expected terms are present
    terms = set(coefs["term"])
    for term in expected_terms:
        assert term in terms, f"Missing expected term: {term}"

    # Validate value ranges
    for _, row in coefs.iterrows():
        # Rhat should be close to 1.0
        if not pd.isna(row["rhat"]):
            assert 0.8 <= row["rhat"] <= 2.0, f"Rhat out of range: {row['rhat']}"

        # ESS should be positive
        if not pd.isna(row["ess_bulk"]):
            assert row["ess_bulk"] > 0, f"ESS bulk should be positive: {row['ess_bulk']}"
        if not pd.isna(row["ess_tail"]):
            assert row["ess_tail"] > 0, f"ESS tail should be positive: {row['ess_tail']}"

        # prob_positive should be in [0, 1]
        if not pd.isna(row["prob_positive"]):
            assert (
                0 <= row["prob_positive"] <= 1
            ), f"prob_positive out of range: {row['prob_positive']}"

        # Credible intervals should be ordered
        if not pd.isna(row["lower_ci"]) and not pd.isna(row["upper_ci"]):
            assert row["lower_ci"] <= row["upper_ci"], "lower_ci should be <= upper_ci"

    return True


def has_metric(stats, name):
    """True when ``name`` is present as a row in the long-format stats frame."""
    return name in set(stats["metric"])


def get_stat(stats, name):
    """Fetch a metric value from the long-format stats frame (or NaN if absent).

    B1 (ultra-review 2026-06-12): the Bayesian engines now emit ``stats`` in the
    contractual LONG format (``metric``/``value`` columns) rather than a wide
    one-row frame, so metrics are read by row rather than by column.
    """
    sel = stats.loc[stats["metric"] == name, "value"]
    return sel.iloc[0] if len(sel) else np.nan


def validate_stats_dataframe(stats, model_type):
    """Validate the long-format stats DataFrame structure."""
    # Long-format contract: metric/value columns plus identity columns.
    assert "metric" in stats.columns, "Missing 'metric' column (long-format contract)"
    assert "value" in stats.columns, "Missing 'value' column (long-format contract)"
    assert "split" in stats.columns, "Missing 'split' identity column"
    assert "model" in stats.columns, "Missing 'model' identity column"
    assert "model_group_name" in stats.columns, "Missing 'model_group_name' identity column"

    # Wide-format leakage guard: metrics must NOT be top-level columns.
    assert "rmse" not in stats.columns, "rmse should be a metric row, not a column"
    assert "mae" not in stats.columns, "mae should be a metric row, not a column"

    # n_obs is an identity column (broadcast across rows), not a metric row.
    assert "n_obs" in stats.columns, "Missing 'n_obs' identity column"

    # Required metrics (now rows)
    for name in ["rmse", "mae"]:
        assert has_metric(stats, name), f"Missing required metric row: {name}"

    # Bayesian-specific diagnostics (now rows)
    bayesian_diag_metrics = ["n_divergences", "max_rhat", "min_ess_bulk", "min_ess_tail"]
    for name in bayesian_diag_metrics:
        assert has_metric(stats, name), f"Missing Bayesian diagnostic metric: {name}"

    # Model-specific metrics
    if model_type == "linear_reg":
        assert has_metric(stats, "r_squared"), "Missing r_squared for linear_reg"

    if model_type == "logistic_bayes":
        assert has_metric(stats, "accuracy"), "Missing accuracy for logistic_bayes"

    # Validate value ranges
    assert stats["n_obs"].iloc[0] > 0, "n_obs should be positive"
    assert get_stat(stats, "rmse") >= 0, "RMSE should be non-negative"
    assert get_stat(stats, "mae") >= 0, "MAE should be non-negative"

    n_div = get_stat(stats, "n_divergences")
    if not pd.isna(n_div):
        assert n_div >= 0, "n_divergences should be non-negative"

    return True


# ============================================================================
# BAYESIAN LINEAR REGRESSION EXTRACT_OUTPUTS TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_linear_extract_outputs_structure(linear_data):
    """Test extract_outputs structure for Bayesian linear regression."""
    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    fit = spec.fit(linear_data, "y ~ x1 + x2 + x3")
    outputs, coefs, stats = fit.extract_outputs()

    # Validate all three DataFrames
    validate_outputs_dataframe(outputs, "linear_reg", has_test=False)
    validate_coefficients_dataframe(coefs, ["Intercept", "x1", "x2", "x3"])
    validate_stats_dataframe(stats, "linear_reg")


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_linear_extract_outputs_with_test(train_test_linear):
    """Test extract_outputs with train/test split for linear regression."""
    train, test = train_test_linear

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    fit = spec.fit(train, "y ~ x1 + x2")
    fit = fit.evaluate(test)

    outputs, coefs, stats = fit.extract_outputs()

    # Validate with test data
    validate_outputs_dataframe(outputs, "linear_reg", has_test=True)

    # Check correct number of observations
    train_rows = outputs[outputs["split"] == "train"]
    test_rows = outputs[outputs["split"] == "test"]
    assert len(train_rows) == len(train), "Train rows mismatch"
    assert len(test_rows) == len(test), "Test rows mismatch"


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_linear_extract_outputs_credible_intervals(linear_data):
    """Test credible intervals in extract_outputs."""
    spec = linear_reg().set_engine(
        "pymc",
        chains=2,
        draws=300,
        tune=200,
        level=0.95,  # 95% credible intervals
        progressbar=False,
        random_seed=42,
    )

    fit = spec.fit(linear_data, "y ~ x1 + x2")
    outputs, coefs, stats = fit.extract_outputs()

    # Check fitted value credible intervals
    assert all(outputs["fitted_lower"] <= outputs["fitted"]), "Lower CI > fitted"
    assert all(outputs["fitted"] <= outputs["fitted_upper"]), "Fitted > upper CI"

    # Check coefficient credible intervals
    for _, row in coefs.iterrows():
        if not pd.isna(row["lower_ci"]) and not pd.isna(row["upper_ci"]):
            assert (
                row["lower_ci"] <= row["estimate"] <= row["upper_ci"]
            ), f"Estimate not within CI for {row['term']}"


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_linear_extract_outputs_convergence_diagnostics(linear_data):
    """Test convergence diagnostics in extract_outputs."""
    spec = linear_reg().set_engine(
        "pymc",
        chains=2,
        draws=500,  # More draws for better convergence
        tune=300,
        progressbar=False,
        random_seed=42,
    )

    fit = spec.fit(linear_data, "y ~ x1 + x2")
    outputs, coefs, stats = fit.extract_outputs()

    # Check Rhat values (should be close to 1.0 for convergence)
    for _, row in coefs.iterrows():
        if not pd.isna(row["rhat"]):
            assert row["rhat"] < 1.1, f"Poor convergence for {row['term']}: Rhat={row['rhat']}"

    # Check stats convergence summary
    assert get_stat(stats, "max_rhat") < 1.1, "max_rhat indicates poor convergence"
    assert get_stat(stats, "n_divergences") == 0, "Divergences detected"


# ============================================================================
# BAYESIAN POISSON REGRESSION EXTRACT_OUTPUTS TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_poisson_extract_outputs_structure(count_data):
    """Test extract_outputs structure for Bayesian Poisson regression."""
    spec = poisson_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    fit = spec.fit(count_data, "count ~ x1 + x2")
    outputs, coefs, stats = fit.extract_outputs()

    # Validate all three DataFrames
    validate_outputs_dataframe(outputs, "poisson_bayes", has_test=False)
    validate_coefficients_dataframe(coefs, ["Intercept", "x1", "x2"])
    validate_stats_dataframe(stats, "poisson_bayes")


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_poisson_extract_outputs_non_negative(count_data):
    """Test that Poisson fitted values are non-negative."""
    spec = poisson_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    fit = spec.fit(count_data, "count ~ x1 + x2")
    outputs, coefs, stats = fit.extract_outputs()

    # Fitted values (expected counts) should be non-negative
    assert all(outputs["fitted"] >= 0), "Poisson fitted values should be non-negative"

    # Credible intervals should also be non-negative
    if "fitted_lower" in outputs.columns:
        assert all(outputs["fitted_lower"] >= 0), "Poisson lower CI should be non-negative"


# ============================================================================
# BAYESIAN LOGISTIC REGRESSION EXTRACT_OUTPUTS TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_logistic_extract_outputs_structure(binary_data):
    """Test extract_outputs structure for Bayesian logistic regression."""
    spec = logistic_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    fit = spec.fit(binary_data, "outcome ~ x1 + x2")
    outputs, coefs, stats = fit.extract_outputs()

    # Validate base structure
    validate_outputs_dataframe(outputs, "logistic_bayes", has_test=False)
    validate_coefficients_dataframe(coefs, ["Intercept", "x1", "x2"])
    validate_stats_dataframe(stats, "logistic_bayes")


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_logistic_extract_outputs_probability_range(binary_data):
    """Test that logistic fitted values are probabilities in [0, 1]."""
    spec = logistic_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    fit = spec.fit(binary_data, "outcome ~ x1 + x2")
    outputs, coefs, stats = fit.extract_outputs()

    # Fitted values should be probabilities
    assert all(outputs["fitted"] >= 0), "Logistic fitted should be >= 0"
    assert all(outputs["fitted"] <= 1), "Logistic fitted should be <= 1"


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_logistic_extract_outputs_class_predictions(binary_data):
    """Test that logistic model includes class predictions."""
    spec = logistic_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    fit = spec.fit(binary_data, "outcome ~ x1 + x2")
    outputs, coefs, stats = fit.extract_outputs()

    # Should have fitted_class column
    assert "fitted_class" in outputs.columns, "Missing fitted_class column"

    # Class predictions should be 0 or 1
    assert set(outputs["fitted_class"].unique()).issubset(
        {0, 1}
    ), "Class predictions should be 0 or 1"


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_logistic_extract_outputs_accuracy(binary_data):
    """Test that logistic stats includes accuracy."""
    spec = logistic_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    fit = spec.fit(binary_data, "outcome ~ x1 + x2")
    outputs, coefs, stats = fit.extract_outputs()

    # Accuracy should be in stats
    assert has_metric(stats, "accuracy"), "Missing accuracy in stats"

    # Accuracy should be in [0, 1]
    accuracy = get_stat(stats, "accuracy")
    assert 0 <= accuracy <= 1, f"Accuracy out of range: {accuracy}"


# ============================================================================
# HIERARCHICAL MODEL EXTRACT_OUTPUTS TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_hierarchical_extract_outputs_structure(grouped_data):
    """Test extract_outputs structure for hierarchical Bayesian model."""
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
    fit = wf.fit_global(grouped_data, group_col="group")

    outputs, coefs, stats = fit.extract_outputs()

    # Basic structure validation
    assert isinstance(outputs, pd.DataFrame)
    assert isinstance(coefs, pd.DataFrame)
    assert isinstance(stats, pd.DataFrame)


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_hierarchical_extract_outputs_group_column(grouped_data):
    """Test that hierarchical model outputs include group column."""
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
    fit = wf.fit_global(grouped_data, group_col="group")

    outputs, coefs, stats = fit.extract_outputs()

    # Outputs should have group column
    assert "group" in outputs.columns, "Missing group column in outputs"
    assert set(outputs["group"].unique()) == {"A", "B", "C"}, "Missing groups in outputs"


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_hierarchical_extract_outputs_hyperparameters(grouped_data):
    """Test that hierarchical coefficients include hyperparameters."""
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
    fit = wf.fit_global(grouped_data, group_col="group")

    outputs, coefs, stats = fit.extract_outputs()

    # Should have hyperparameters
    terms = set(coefs["term"])
    assert "mu_alpha" in terms, "Missing mu_alpha hyperparameter"
    assert "sigma_alpha" in terms, "Missing sigma_alpha hyperparameter"
    assert "mu_beta_x1" in terms, "Missing mu_beta_x1 hyperparameter"


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_hierarchical_extract_outputs_group_coefficients(grouped_data):
    """Test that hierarchical coefficients include group-specific parameters."""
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
    fit = wf.fit_global(grouped_data, group_col="group")

    outputs, coefs, stats = fit.extract_outputs()

    # Should have group-specific intercepts
    group_intercepts = coefs[(coefs["term"] == "Intercept") & (coefs["group"].notna())]
    assert len(group_intercepts) == 3, "Should have 3 group-specific intercepts"

    # Should have group-specific x1 slopes
    group_x1_slopes = coefs[(coefs["term"] == "x1") & (coefs["group"].notna())]
    assert len(group_x1_slopes) == 3, "Should have 3 group-specific x1 slopes"

    # x2 should be fixed (shared across groups)
    x2_coefs = coefs[coefs["term"] == "x2"]
    # Either single row with group=None or one per group
    assert len(x2_coefs) >= 1, "Should have x2 coefficient"


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_hierarchical_extract_outputs_n_groups(grouped_data):
    """Test that hierarchical stats includes n_groups."""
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
    fit = wf.fit_global(grouped_data, group_col="group")

    outputs, coefs, stats = fit.extract_outputs()

    # Stats should include n_groups (identity column, broadcast across rows)
    assert "n_groups" in stats.columns, "Missing n_groups in stats"
    assert stats["n_groups"].iloc[0] == 3, "n_groups should be 3"


# ============================================================================
# WORKFLOW EXTRACT_OUTPUTS TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflow_extract_outputs_linear(linear_data):
    """Test extract_outputs via workflow for linear Bayesian model."""
    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
    fit = wf.fit(linear_data)

    outputs, coefs, stats = fit.extract_outputs()

    # Should work the same as direct model fit
    validate_outputs_dataframe(outputs, "linear_reg", has_test=False)
    validate_coefficients_dataframe(coefs, ["Intercept", "x1", "x2", "x3"])
    validate_stats_dataframe(stats, "linear_reg")


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_fit_nested_extract_outputs(grouped_data):
    """Test extract_outputs from fit_nested()."""
    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=200, tune=150, progressbar=False, random_seed=42
    )

    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    nested_fit = wf.fit_nested(grouped_data, group_col="group")

    outputs, coefs, stats = nested_fit.extract_outputs()

    # Should have outputs for all groups
    assert "group" in outputs.columns
    assert set(outputs["group"].unique()) == {"A", "B", "C"}

    # Should have coefficients for all groups
    assert "group" in coefs.columns
    groups_in_coefs = set(coefs["group"].dropna().unique())
    assert groups_in_coefs == {"A", "B", "C"}


# ============================================================================
# WAIC/LOO MODEL COMPARISON TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_extract_outputs_waic_loo(linear_data):
    """Test that WAIC and LOO are included in stats when available."""
    spec = linear_reg().set_engine(
        "pymc",
        chains=2,
        draws=500,  # More draws for better WAIC/LOO estimation
        tune=300,
        progressbar=False,
        random_seed=42,
    )

    fit = spec.fit(linear_data, "y ~ x1 + x2")
    outputs, coefs, stats = fit.extract_outputs()

    # WAIC and LOO may or may not be present depending on model
    # Just verify they're numeric if present
    if has_metric(stats, "waic"):
        waic = get_stat(stats, "waic")
        if not pd.isna(waic):
            assert isinstance(waic, (int, float, np.floating)), "WAIC should be numeric"

    if has_metric(stats, "loo"):
        loo = get_stat(stats, "loo")
        if not pd.isna(loo):
            assert isinstance(loo, (int, float, np.floating)), "LOO should be numeric"


# ============================================================================
# EDGE CASES AND ERROR HANDLING
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_extract_outputs_single_predictor(linear_data):
    """Test extract_outputs with single predictor."""
    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    fit = spec.fit(linear_data, "y ~ x1")
    outputs, coefs, stats = fit.extract_outputs()

    # Should have only Intercept and x1
    terms = set(coefs["term"])
    assert terms == {"Intercept", "x1"}, f"Unexpected terms: {terms}"


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_extract_outputs_many_predictors(linear_data):
    """Test extract_outputs with all available predictors."""
    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    fit = spec.fit(linear_data, "y ~ x1 + x2 + x3")
    outputs, coefs, stats = fit.extract_outputs()

    # Should have all terms
    terms = set(coefs["term"])
    assert "Intercept" in terms
    assert "x1" in terms
    assert "x2" in terms
    assert "x3" in terms
    assert len(coefs) == 4  # Intercept + 3 predictors


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_extract_outputs_returns_copies(linear_data):
    """Test that extract_outputs returns copies, not views."""
    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    fit = spec.fit(linear_data, "y ~ x1 + x2")

    outputs1, coefs1, stats1 = fit.extract_outputs()
    outputs2, coefs2, stats2 = fit.extract_outputs()

    # Modifying one should not affect the other
    outputs1.loc[0, "fitted"] = -999
    assert outputs2.loc[0, "fitted"] != -999, "extract_outputs should return copies"


# ============================================================================
# LOG-LIKELIHOOD REGRESSION TESTS (FIX-12 / F-081)
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_linear_trace_has_log_likelihood(linear_data):
    """pymc linear_reg trace must carry a log_likelihood group.

    Regression for FIX-12 (F-081): pm.sample now passes
    idata_kwargs={"log_likelihood": True}. Without it the trace has no
    log_likelihood group, so az.waic / az.loo silently fail and WAIC/LOO
    are permanently None (breaking compare_models).
    """
    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=50, tune=50, progressbar=False, random_seed=42
    )

    fit = spec.fit(linear_data, "y ~ x1 + x2")

    trace = fit.fit_data["posterior_samples"]
    assert (
        "log_likelihood" in trace.groups()
    ), "trace must include a log_likelihood group for WAIC/LOO"
    assert hasattr(trace, "log_likelihood")


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_linear_waic_loo_finite(linear_data):
    """pymc linear_reg stats must expose finite (non-None) WAIC and LOO.

    Regression for FIX-12 (F-081): with log_likelihood now enabled,
    compute_ic_stats can populate WAIC/LOO instead of leaving them None.
    """
    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=50, tune=50, progressbar=False, random_seed=42
    )

    fit = spec.fit(linear_data, "y ~ x1 + x2")
    outputs, coefs, stats = fit.extract_outputs()

    assert has_metric(stats, "waic"), "WAIC metric row should be present in stats"
    assert has_metric(stats, "loo"), "LOO metric row should be present in stats"

    waic = get_stat(stats, "waic")
    loo = get_stat(stats, "loo")
    assert not pd.isna(waic), "WAIC should not be None/NaN now that log_likelihood is enabled"
    assert not pd.isna(loo), "LOO should not be None/NaN now that log_likelihood is enabled"
    assert np.isfinite(waic), "WAIC should be finite"
    assert np.isfinite(loo), "LOO should be finite"
