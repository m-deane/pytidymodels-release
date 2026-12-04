"""
Tests for Bayesian Model Integration with Recipes

Tests all Bayesian engines with various recipe preprocessing steps.
Verifies that Bayesian models work correctly with:
- Normalization (StepNormalize, StepCenter, StepScale)
- Polynomial features (StepPoly)
- Dimensionality reduction (StepPCA)
- Imputation (StepImputeMean)
- Interactions (StepInteract)

Uses small synthetic datasets for fast MCMC sampling.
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
from py_recipes import Recipe
from py_recipes.steps import (
    StepNormalize,
    StepCenter,
    StepScale,
    StepPoly,
    StepPCA,
    StepImputeMean,
    StepInteract,
    StepLog,
    StepRange,
)

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def regression_data():
    """Regression dataset."""
    np.random.seed(42)
    n = 100

    x1 = np.random.normal(10, 2, n)  # Not centered
    x2 = np.random.normal(50, 10, n)  # Different scale
    x3 = np.random.uniform(1, 5, n)

    y = 2.0 + 0.5 * x1 - 0.02 * x2 + 1.0 * x3 + np.random.normal(0, 0.5, n)

    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


@pytest.fixture
def count_data():
    """Count data for Poisson models."""
    np.random.seed(42)
    n = 100

    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)

    log_lambda = 1.0 + 0.5 * x1 - 0.3 * x2
    count = np.random.poisson(np.exp(log_lambda))

    return pd.DataFrame({"x1": x1, "x2": x2, "count": count})


@pytest.fixture
def binary_data():
    """Binary classification data."""
    np.random.seed(42)
    n = 100

    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)

    logit_p = 0.5 + 1.0 * x1 - 0.8 * x2
    p = 1 / (1 + np.exp(-logit_p))
    outcome = np.random.binomial(1, p)

    return pd.DataFrame({"x1": x1, "x2": x2, "outcome": outcome})


@pytest.fixture
def data_with_missing():
    """Data with missing values."""
    np.random.seed(42)
    n = 100

    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)
    x3 = np.random.normal(0, 1, n)

    # Introduce missing values
    x1[np.random.choice(n, 10, replace=False)] = np.nan
    x2[np.random.choice(n, 5, replace=False)] = np.nan

    y = 2.0 + 3.0 * x1 - 1.5 * x2 + 0.5 * x3

    # Fill NaN in y based on available x values
    y = np.where(np.isnan(x1) | np.isnan(x2), np.nan, y)
    y = np.where(np.isnan(y), np.nanmean(y), y)
    y += np.random.normal(0, 0.5, n)

    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


@pytest.fixture
def grouped_data():
    """Grouped panel data."""
    np.random.seed(42)
    groups = ["A", "B", "C"]
    n_per_group = 30

    data_list = []
    for i, group in enumerate(groups):
        x1 = np.random.normal(10 + i * 5, 2, n_per_group)  # Different means
        x2 = np.random.normal(50 + i * 10, 10, n_per_group)

        y = (1 + i) + 0.5 * x1 - 0.02 * x2 + np.random.normal(0, 0.5, n_per_group)

        df = pd.DataFrame({"group": group, "x1": x1, "x2": x2, "y": y})
        data_list.append(df)

    return pd.concat(data_list, ignore_index=True)


@pytest.fixture
def train_test_split(regression_data):
    """Train/test split."""
    train = regression_data.iloc[:80]
    test = regression_data.iloc[80:]
    return train, test


# ============================================================================
# BASIC RECIPE + BAYESIAN LINEAR REGRESSION TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_normalize_bayes_linear(regression_data):
    """Test recipe with normalization + Bayesian linear regression."""
    rec = Recipe(regression_data, "y ~ x1 + x2 + x3")
    rec = rec.add_step(StepNormalize(["x1", "x2", "x3"]))

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(regression_data)

    assert fit is not None

    # Predictions should work
    preds = fit.predict(regression_data.head(10))
    assert len(preds) == 10
    assert ".pred" in preds.columns


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_center_scale_bayes_linear(regression_data):
    """Test recipe with centering and scaling + Bayesian linear regression."""
    rec = Recipe(regression_data, "y ~ x1 + x2 + x3")
    rec = rec.add_step(StepCenter(["x1", "x2", "x3"]))
    rec = rec.add_step(StepScale(["x1", "x2", "x3"]))

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(regression_data)

    outputs, coefs, stats = fit.extract_outputs()

    # Verify Bayesian diagnostics present
    assert "rhat" in coefs.columns
    assert "ess_bulk" in coefs.columns


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_poly_bayes_linear(regression_data):
    """Test recipe with polynomial features + Bayesian linear regression."""
    rec = Recipe(regression_data, "y ~ x1 + x2")
    rec = rec.add_step(StepNormalize(["x1", "x2"]))
    rec = rec.add_step(StepPoly("x1", degree=2))

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(regression_data)

    outputs, coefs, stats = fit.extract_outputs()

    # Should have polynomial terms in coefficients
    terms = list(coefs["term"])
    assert len(terms) >= 3  # Intercept + x1 terms + x2


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_pca_bayes_linear(regression_data):
    """Test recipe with PCA + Bayesian linear regression."""
    rec = Recipe(regression_data, "y ~ x1 + x2 + x3")
    rec = rec.add_step(StepNormalize(["x1", "x2", "x3"]))
    rec = rec.add_step(StepPCA(["x1", "x2", "x3"], num_comp=2))

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(regression_data)

    outputs, coefs, stats = fit.extract_outputs()

    # Should have PC terms in coefficients
    terms = list(coefs["term"])
    pc_terms = [t for t in terms if "PC" in str(t)]
    assert len(pc_terms) >= 1


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_interact_bayes_linear(regression_data):
    """Test recipe with interactions + Bayesian linear regression."""
    rec = Recipe(regression_data, "y ~ x1 + x2")
    rec = rec.add_step(StepNormalize(["x1", "x2"]))
    rec = rec.add_step(StepInteract(terms=[("x1", "x2")]))

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(regression_data)

    outputs, coefs, stats = fit.extract_outputs()

    # Should have interaction term
    terms = list(coefs["term"])
    assert len(terms) >= 4  # Intercept + x1 + x2 + interaction


# ============================================================================
# RECIPE + BAYESIAN POISSON TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_normalize_bayes_poisson(count_data):
    """Test recipe with normalization + Bayesian Poisson regression."""
    rec = Recipe(count_data, "count ~ x1 + x2")
    rec = rec.add_step(StepNormalize(["x1", "x2"]))

    spec = poisson_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(count_data)

    assert fit is not None

    # Predictions should be non-negative
    preds = fit.predict(count_data.head(10))
    assert all(preds[".pred"] >= 0)


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_poly_bayes_poisson(count_data):
    """Test recipe with polynomial features + Bayesian Poisson regression."""
    rec = Recipe(count_data, "count ~ x1 + x2")
    rec = rec.add_step(StepNormalize(["x1", "x2"]))
    rec = rec.add_step(StepPoly("x1", degree=2))

    spec = poisson_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(count_data)

    outputs, coefs, stats = fit.extract_outputs()

    # Verify outputs structure
    assert "fitted" in outputs.columns
    assert all(outputs["fitted"] >= 0)


# ============================================================================
# RECIPE + BAYESIAN LOGISTIC TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_normalize_bayes_logistic(binary_data):
    """Test recipe with normalization + Bayesian logistic regression."""
    rec = Recipe(binary_data, "outcome ~ x1 + x2")
    rec = rec.add_step(StepNormalize(["x1", "x2"]))

    spec = logistic_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(binary_data)

    assert fit is not None

    # Probability predictions should be in [0, 1]
    preds = fit.predict(binary_data.head(10), type="prob")
    assert all(preds[".pred_prob"] >= 0)
    assert all(preds[".pred_prob"] <= 1)


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_poly_bayes_logistic(binary_data):
    """Test recipe with polynomial features + Bayesian logistic regression."""
    rec = Recipe(binary_data, "outcome ~ x1 + x2")
    rec = rec.add_step(StepNormalize(["x1", "x2"]))
    rec = rec.add_step(StepPoly("x1", degree=2))

    spec = logistic_bayes(chains=2, draws=300, tune=200, progressbar=False, random_seed=42)

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(binary_data)

    outputs, coefs, stats = fit.extract_outputs()

    # Verify logistic-specific outputs
    assert "fitted" in outputs.columns
    assert "fitted_class" in outputs.columns


# ============================================================================
# RECIPE + IMPUTATION + BAYESIAN TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_impute_bayes_linear(data_with_missing):
    """Test recipe with imputation + Bayesian linear regression."""
    rec = Recipe(data_with_missing, "y ~ x1 + x2 + x3")
    rec = rec.add_step(StepImputeMean(["x1", "x2"]))
    rec = rec.add_step(StepNormalize(["x1", "x2", "x3"]))

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(data_with_missing)

    assert fit is not None

    outputs, coefs, stats = fit.extract_outputs()

    # Should complete without NaN issues
    assert not outputs["fitted"].isna().all()


# ============================================================================
# RECIPE + HIERARCHICAL BAYESIAN TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_normalize_bayes_hierarchical(grouped_data):
    """Test recipe with normalization + hierarchical Bayesian model."""
    rec = Recipe(grouped_data, "y ~ x1 + x2")
    rec = rec.add_step(StepNormalize(["x1", "x2"]))

    spec = linear_reg().set_engine(
        "pymc_hierarchical",
        group_varying_intercept=True,
        chains=2,
        draws=300,
        tune=200,
        progressbar=False,
        random_seed=42,
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit_global(grouped_data, group_col="group")

    assert fit is not None

    outputs, coefs, stats = fit.extract_outputs()

    # Should have hierarchical parameters
    terms = set(coefs["term"])
    assert "mu_alpha" in terms


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_pca_bayes_hierarchical(grouped_data):
    """Test recipe with PCA + hierarchical Bayesian model."""
    rec = Recipe(grouped_data, "y ~ x1 + x2")
    rec = rec.add_step(StepNormalize(["x1", "x2"]))
    rec = rec.add_step(StepPCA(["x1", "x2"], num_comp=1))

    spec = linear_reg().set_engine(
        "pymc_hierarchical",
        group_varying_intercept=True,
        chains=2,
        draws=300,
        tune=200,
        progressbar=False,
        random_seed=42,
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit_global(grouped_data, group_col="group")

    outputs, coefs, stats = fit.extract_outputs()

    # Should work with reduced dimensionality
    assert "group" in outputs.columns
    assert set(outputs["group"].unique()) == {"A", "B", "C"}


# ============================================================================
# RECIPE + FIT_NESTED BAYESIAN TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_normalize_fit_nested_bayes(grouped_data):
    """Test recipe with normalization + fit_nested Bayesian models."""
    rec = Recipe(grouped_data, "y ~ x1 + x2")
    rec = rec.add_step(StepNormalize(["x1", "x2"]))

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=200, tune=150, progressbar=False, random_seed=42
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    nested_fit = wf.fit_nested(grouped_data, group_col="group")

    assert nested_fit is not None
    assert len(nested_fit.group_fits) == 3

    outputs, coefs, stats = nested_fit.extract_outputs()

    # Should have all groups
    assert set(outputs["group"].unique()) == {"A", "B", "C"}


# ============================================================================
# RECIPE EXTRACT OUTPUTS PATTERN COMPLIANCE TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_extract_outputs_compliance(regression_data):
    """Test that recipe + Bayesian models comply with extract_outputs pattern."""
    rec = Recipe(regression_data, "y ~ x1 + x2 + x3")
    rec = rec.add_step(StepNormalize(["x1", "x2", "x3"]))
    rec = rec.add_step(StepPoly("x1", degree=2))

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(regression_data)

    outputs, coefs, stats = fit.extract_outputs()

    # Validate outputs DataFrame
    required_output_cols = ["actuals", "fitted", "residuals", "split", "model"]
    for col in required_output_cols:
        assert col in outputs.columns, f"Missing column: {col}"

    # Bayesian-specific columns
    assert "fitted_lower" in outputs.columns
    assert "fitted_upper" in outputs.columns

    # Validate coefficients DataFrame
    required_coef_cols = [
        "term",
        "estimate",
        "std_error",
        "lower_ci",
        "upper_ci",
        "rhat",
        "ess_bulk",
        "ess_tail",
    ]
    for col in required_coef_cols:
        assert col in coefs.columns, f"Missing column: {col}"

    # Validate stats DataFrame (long-format: metric/value rows + identity cols)
    assert "split" in stats.columns, "Missing identity column: split"
    assert "n_obs" in stats.columns, "Missing identity column: n_obs"
    metrics = set(stats["metric"])
    for name in ["rmse", "mae"]:
        assert name in metrics, f"Missing metric row: {name}"


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_evaluate_with_test_data(train_test_split):
    """Test recipe + Bayesian model with evaluate on test data."""
    train, test = train_test_split

    rec = Recipe(train, "y ~ x1 + x2 + x3")
    rec = rec.add_step(StepNormalize(["x1", "x2", "x3"]))

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(train)
    fit = fit.evaluate(test)

    outputs, coefs, stats = fit.extract_outputs()

    # Should have both train and test
    assert "train" in outputs["split"].values
    assert "test" in outputs["split"].values

    train_outputs = outputs[outputs["split"] == "train"]
    test_outputs = outputs[outputs["split"] == "test"]

    assert len(train_outputs) == len(train)
    assert len(test_outputs) == len(test)


# ============================================================================
# COMPLEX RECIPE PIPELINE TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_complex_pipeline_bayes(regression_data):
    """Test complex recipe pipeline with Bayesian model."""
    rec = Recipe(regression_data, "y ~ x1 + x2 + x3")
    rec = (
        rec.add_step(StepCenter(["x1", "x2", "x3"]))
        .add_step(StepScale(["x1", "x2", "x3"]))
        .add_step(StepPoly("x1", degree=2))
        .add_step(StepInteract(terms=[("x2", "x3")]))
    )

    spec = linear_reg().set_engine(
        "pymc",
        prior_coefs="normal(0, 2)",  # Slightly informative prior
        chains=2,
        draws=300,
        tune=200,
        progressbar=False,
        random_seed=42,
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(regression_data)

    outputs, coefs, stats = fit.extract_outputs()

    # Should have multiple terms from the complex pipeline
    assert len(coefs) >= 5  # Intercept + x1 terms + x2 + x3 + interaction


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_range_scaling_bayes(regression_data):
    """Test recipe with range scaling + Bayesian model."""
    rec = Recipe(regression_data, "y ~ x1 + x2 + x3")
    rec = rec.add_step(StepRange(["x1", "x2", "x3"], min_val=0, max_val=1))

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(regression_data)

    assert fit is not None

    preds = fit.predict(regression_data.head(10))
    assert len(preds) == 10


# ============================================================================
# RECIPE PREDICTION TYPES TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_recipe_all_prediction_types(train_test_split):
    """Test all prediction types with recipe + Bayesian model."""
    train, test = train_test_split

    rec = Recipe(train, "y ~ x1 + x2")
    rec = rec.add_step(StepNormalize(["x1", "x2"]))

    spec = linear_reg().set_engine(
        "pymc", chains=2, draws=300, tune=200, progressbar=False, random_seed=42
    )

    wf = workflow().add_recipe(rec).add_model(spec)
    fit = wf.fit(train)

    # Test numeric predictions
    pred_numeric = fit.predict(test, type="numeric")
    assert ".pred" in pred_numeric.columns

    # Test confidence interval predictions
    pred_conf = fit.predict(test, type="conf_int")
    assert ".pred_lower" in pred_conf.columns
    assert ".pred_upper" in pred_conf.columns

    # Test posterior samples
    pred_post = fit.predict(test, type="posterior")
    sample_cols = [c for c in pred_post.columns if c.startswith(".pred_sample_")]
    assert len(sample_cols) > 0  # Should have sample columns

    # Test predictive samples
    pred_pred = fit.predict(test, type="predictive")
    sample_cols = [c for c in pred_pred.columns if c.startswith(".pred_sample_")]
    assert len(sample_cols) > 0  # Should have sample columns
