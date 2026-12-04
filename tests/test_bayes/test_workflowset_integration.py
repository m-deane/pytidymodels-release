"""
Tests for Bayesian Model Integration with WorkflowSets

Tests all Bayesian engines with WorkflowSets:
- fit_resamples() for cross-validation comparison
- fit_nested() for grouped model comparison
- fit_global() for hierarchical model comparison
- Comparison between Bayesian and frequentist models

Uses small synthetic datasets and minimal MCMC settings for fast execution.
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
from py_workflowsets import WorkflowSet
from py_rsample import vfold_cv, initial_time_split
from py_yardstick import metric_set, rmse, mae, r_squared

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def regression_data():
    """Regression dataset for workflowset tests."""
    np.random.seed(42)
    n = 120

    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)
    x3 = np.random.uniform(-2, 2, n)

    y = 2.0 + 3.0 * x1 - 1.5 * x2 + 0.5 * x3 + np.random.normal(0, 0.5, n)

    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


@pytest.fixture
def count_data():
    """Poisson count dataset."""
    np.random.seed(42)
    n = 120

    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)

    log_lambda = 1.0 + 0.5 * x1 - 0.3 * x2
    count = np.random.poisson(np.exp(log_lambda))

    return pd.DataFrame({"x1": x1, "x2": x2, "count": count})


@pytest.fixture
def binary_data():
    """Binary classification dataset."""
    np.random.seed(42)
    n = 120

    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)

    logit_p = 0.5 + 1.0 * x1 - 0.8 * x2
    p = 1 / (1 + np.exp(-logit_p))
    outcome = np.random.binomial(1, p)

    return pd.DataFrame({"x1": x1, "x2": x2, "outcome": outcome})


@pytest.fixture
def grouped_data():
    """Grouped panel dataset."""
    np.random.seed(42)
    groups = ["A", "B", "C", "D"]
    n_per_group = 30

    data_list = []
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
def cv_splits(regression_data):
    """Create CV splits for testing."""
    return vfold_cv(regression_data, v=3, seed=42)


# ============================================================================
# WORKFLOWSET CREATION TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_create_bayes_workflows():
    """Test creating WorkflowSet with multiple Bayesian workflows."""
    # Create Bayesian workflows with different priors
    wf1 = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(linear_reg().set_engine("pymc", prior_coefs="normal(0, 10)"))
    )
    wf2 = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(linear_reg().set_engine("pymc", prior_coefs="normal(0, 1)"))
    )
    wf3 = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(linear_reg().set_engine("pymc", prior_coefs="student_t(nu=3, mu=0, sigma=5)"))
    )

    wf_set = WorkflowSet.from_workflows(
        [wf1, wf2, wf3], ids=["bayes_weak", "bayes_strong", "bayes_robust"]
    )

    assert len(wf_set.workflows) == 3
    assert set(wf_set.workflows.keys()) == {"bayes_weak", "bayes_strong", "bayes_robust"}


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_create_mixed_bayes_frequentist():
    """Test creating WorkflowSet mixing Bayesian and frequentist models."""
    wf_sklearn = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn"))
    wf_bayes = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("pymc"))

    wf_set = WorkflowSet.from_workflows([wf_sklearn, wf_bayes], ids=["frequentist", "bayesian"])

    assert len(wf_set.workflows) == 2


# ============================================================================
# WORKFLOWSET FIT_RESAMPLES TESTS (CROSS-VALIDATION)
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_fit_resamples_single_bayes(regression_data, cv_splits):
    """Test fit_resamples() with single Bayesian model."""
    wf = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc", chains=2, draws=200, tune=150, progressbar=False, random_seed=42
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf], ids=["bayesian"])
    results = wf_set.fit_resamples(cv_splits, metrics=metric_set(rmse, mae))

    assert results is not None

    # Collect metrics
    metrics_df = results.collect_metrics()
    assert isinstance(metrics_df, pd.DataFrame)
    assert len(metrics_df) > 0
    assert "wflow_id" in metrics_df.columns


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_fit_resamples_multiple_bayes(regression_data, cv_splits):
    """Test fit_resamples() comparing multiple Bayesian specifications."""
    wf_weak = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc",
                prior_coefs="normal(0, 10)",
                chains=2,
                draws=200,
                tune=150,
                progressbar=False,
                random_seed=42,
            )
        )
    )

    wf_strong = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc",
                prior_coefs="normal(0, 1)",
                chains=2,
                draws=200,
                tune=150,
                progressbar=False,
                random_seed=42,
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf_weak, wf_strong], ids=["weak_prior", "strong_prior"])

    results = wf_set.fit_resamples(cv_splits, metrics=metric_set(rmse, mae))

    metrics_df = results.collect_metrics()

    # Should have metrics for both workflows
    wflow_ids = set(metrics_df["wflow_id"].unique())
    assert "weak_prior" in wflow_ids
    assert "strong_prior" in wflow_ids


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_fit_resamples_bayes_vs_frequentist(regression_data, cv_splits):
    """Test comparing Bayesian and frequentist models via fit_resamples()."""
    wf_sklearn = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn"))

    wf_bayes = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc", chains=2, draws=200, tune=150, progressbar=False, random_seed=42
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf_sklearn, wf_bayes], ids=["sklearn", "bayesian"])

    results = wf_set.fit_resamples(cv_splits, metrics=metric_set(rmse, mae, r_squared))

    metrics_df = results.collect_metrics()

    # Should have metrics for both
    assert "sklearn" in metrics_df["wflow_id"].values
    assert "bayesian" in metrics_df["wflow_id"].values


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_fit_resamples_rank_results(regression_data, cv_splits):
    """Test ranking results from Bayesian models."""
    wf1 = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc",
                prior_coefs="normal(0, 10)",
                chains=2,
                draws=200,
                tune=150,
                progressbar=False,
                random_seed=42,
            )
        )
    )

    wf2 = (
        workflow()
        .add_formula("y ~ x1 + x2 + x3")
        .add_model(
            linear_reg().set_engine(
                "pymc",
                prior_coefs="normal(0, 5)",
                chains=2,
                draws=200,
                tune=150,
                progressbar=False,
                random_seed=42,
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf1, wf2], ids=["simple", "complex"])
    results = wf_set.fit_resamples(cv_splits, metrics=metric_set(rmse, mae))

    # Rank by RMSE
    ranked = results.rank_results(metric="rmse")
    assert isinstance(ranked, pd.DataFrame)
    assert "rank" in ranked.columns


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_fit_resamples_show_best(regression_data, cv_splits):
    """Test selecting the best workflow (rank_results(n=1)) for Bayesian results.

    WorkflowSetResults has no show_best(); rank_results(metric=, n=) is the
    equivalent (show_best lives on py_tune TuneResults).
    """
    wf1 = (
        workflow()
        .add_formula("y ~ x1")
        .add_model(
            linear_reg().set_engine(
                "pymc", chains=2, draws=200, tune=150, progressbar=False, random_seed=42
            )
        )
    )

    wf2 = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc", chains=2, draws=200, tune=150, progressbar=False, random_seed=42
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf1, wf2], ids=["model_1", "model_2"])
    results = wf_set.fit_resamples(cv_splits, metrics=metric_set(rmse, mae))

    # Get best workflow
    best = results.rank_results(metric="rmse", n=1)
    assert isinstance(best, pd.DataFrame)
    assert len(best) == 1


# ============================================================================
# WORKFLOWSET FIT_NESTED TESTS (GROUPED DATA - SEPARATE MODELS)
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_fit_nested_bayes(grouped_data):
    """Test WorkflowSet.fit_nested() with Bayesian models."""
    wf = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc", chains=2, draws=150, tune=100, progressbar=False, random_seed=42
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf], ids=["bayesian"])
    results = wf_set.fit_nested(grouped_data, group_col="group")

    assert results is not None

    # Collect metrics
    # fit_global returns WorkflowSetResults, whose collect_metrics has no
    # by_group (only the nested results class does).
    metrics_df = results.collect_metrics()
    assert isinstance(metrics_df, pd.DataFrame)

    # Should have metrics for all 4 groups
    groups_in_metrics = set(metrics_df["group"].unique())
    assert groups_in_metrics == {"A", "B", "C", "D"}


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_fit_nested_multiple_bayes(grouped_data):
    """Test fit_nested() comparing multiple Bayesian models."""
    wf1 = (
        workflow()
        .add_formula("y ~ x1")
        .add_model(
            linear_reg().set_engine(
                "pymc", chains=2, draws=150, tune=100, progressbar=False, random_seed=42
            )
        )
    )

    wf2 = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc", chains=2, draws=150, tune=100, progressbar=False, random_seed=42
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf1, wf2], ids=["simple", "full"])
    results = wf_set.fit_nested(grouped_data, group_col="group")

    metrics_df = results.collect_metrics(by_group=False)

    # Should have both workflows
    wflow_ids = set(metrics_df["wflow_id"].unique())
    assert "simple" in wflow_ids
    assert "full" in wflow_ids


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_fit_nested_extract_outputs(grouped_data):
    """Test extract_outputs() from fit_nested() workflowset results."""
    wf = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc", chains=2, draws=150, tune=100, progressbar=False, random_seed=42
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf], ids=["bayesian"])
    results = wf_set.fit_nested(grouped_data, group_col="group")

    # Extract outputs from first result
    nested_fit = results.get_fit("bayesian")
    outputs, coefs, stats = nested_fit.extract_outputs()

    # Verify outputs have all groups
    assert "group" in outputs.columns
    assert set(outputs["group"].unique()) == {"A", "B", "C", "D"}

    # Verify coefficients have Bayesian diagnostics
    assert "rhat" in coefs.columns
    assert "ess_bulk" in coefs.columns


# ============================================================================
# WORKFLOWSET FIT_GLOBAL TESTS (HIERARCHICAL MODEL)
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_fit_global_hierarchical(grouped_data):
    """Test WorkflowSet.fit_global() with hierarchical Bayesian model."""
    wf = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc_hierarchical",
                group_varying_intercept=True,
                chains=2,
                draws=200,
                tune=150,
                progressbar=False,
                random_seed=42,
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf], ids=["hierarchical"])
    results = wf_set.fit_global(grouped_data, group_col="group")

    assert results is not None

    # Collect metrics
    # fit_global returns WorkflowSetResults, whose collect_metrics has no
    # by_group (only the nested results class does).
    metrics_df = results.collect_metrics()
    assert isinstance(metrics_df, pd.DataFrame)


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_fit_global_hierarchical_extract_outputs(grouped_data):
    """Test extract_outputs() from hierarchical model via fit_global()."""
    wf = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc_hierarchical",
                group_varying_intercept=True,
                group_varying_slopes=["x1"],
                chains=2,
                draws=200,
                tune=150,
                progressbar=False,
                random_seed=42,
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf], ids=["hierarchical"])
    results = wf_set.fit_global(grouped_data, group_col="group")

    # Get the fitted workflow
    global_fit = results.get_fit("hierarchical")
    outputs, coefs, stats = global_fit.extract_outputs()

    # Should have hierarchical hyperparameters
    terms = set(coefs["term"])
    assert "mu_alpha" in terms
    assert "sigma_alpha" in terms

    # Should have group-specific parameters
    group_intercepts = coefs[(coefs["term"] == "Intercept") & (coefs["group"].notna())]
    assert len(group_intercepts) == 4


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_compare_nested_vs_global(grouped_data):
    """Compare fit_nested (separate models) vs fit_global (hierarchical)."""
    wf_separate = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc", chains=2, draws=150, tune=100, progressbar=False, random_seed=42
            )
        )
    )

    wf_hierarchical = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc_hierarchical",
                group_varying_intercept=True,
                chains=2,
                draws=200,
                tune=150,
                progressbar=False,
                random_seed=42,
            )
        )
    )

    # Fit separate models per group
    wf_set_nested = WorkflowSet.from_workflows([wf_separate], ids=["separate"])
    nested_results = wf_set_nested.fit_nested(grouped_data, group_col="group")

    # Fit hierarchical model
    wf_set_global = WorkflowSet.from_workflows([wf_hierarchical], ids=["hierarchical"])
    global_results = wf_set_global.fit_global(grouped_data, group_col="group")

    # Both should produce valid metrics
    nested_metrics = nested_results.collect_metrics(by_group=False)
    global_metrics = global_results.collect_metrics()

    assert len(nested_metrics) > 0
    assert len(global_metrics) > 0


# ============================================================================
# WORKFLOWSET WITH POISSON AND LOGISTIC MODELS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_fit_resamples_poisson(count_data):
    """Test fit_resamples() with Bayesian Poisson model."""
    cv = vfold_cv(count_data, v=3, seed=42)

    wf = (
        workflow()
        .add_formula("count ~ x1 + x2")
        .add_model(poisson_bayes(chains=2, draws=200, tune=150, progressbar=False, random_seed=42))
    )

    wf_set = WorkflowSet.from_workflows([wf], ids=["poisson"])
    results = wf_set.fit_resamples(cv, metrics=metric_set(rmse, mae))

    metrics_df = results.collect_metrics()
    assert len(metrics_df) > 0


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_fit_resamples_logistic(binary_data):
    """Test fit_resamples() with Bayesian logistic model."""
    cv = vfold_cv(binary_data, v=3, seed=42)

    wf = (
        workflow()
        .add_formula("outcome ~ x1 + x2")
        .add_model(logistic_bayes(chains=2, draws=200, tune=150, progressbar=False, random_seed=42))
    )

    wf_set = WorkflowSet.from_workflows([wf], ids=["logistic"])
    results = wf_set.fit_resamples(cv, metrics=metric_set(rmse, mae))

    metrics_df = results.collect_metrics()
    assert len(metrics_df) > 0


# ============================================================================
# WORKFLOWSET COLLECT AND ANALYZE METHODS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_collect_metrics_summarize(regression_data, cv_splits):
    """Test collect_metrics with summarize=True."""
    wf = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc", chains=2, draws=200, tune=150, progressbar=False, random_seed=42
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf], ids=["bayesian"])
    results = wf_set.fit_resamples(cv_splits, metrics=metric_set(rmse, mae))

    # Summarized metrics
    metrics_summary = results.collect_metrics(summarize=True)
    assert "mean" in metrics_summary.columns or any(
        "mean" in str(c) for c in metrics_summary.columns
    )


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_collect_metrics_raw(regression_data, cv_splits):
    """Test collect_metrics with summarize=False (raw per-fold)."""
    wf = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc", chains=2, draws=200, tune=150, progressbar=False, random_seed=42
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf], ids=["bayesian"])
    results = wf_set.fit_resamples(cv_splits, metrics=metric_set(rmse, mae))

    # Raw metrics per fold
    metrics_raw = results.collect_metrics(summarize=False)
    # Should have multiple rows per workflow (one per fold)
    assert len(metrics_raw) >= 3  # At least 3 folds


# ============================================================================
# ERROR HANDLING TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_handles_convergence_issues(regression_data, cv_splits):
    """Test that workflowset handles convergence issues gracefully."""
    # Use very few iterations to potentially trigger issues
    wf = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc",
                chains=2,
                draws=50,  # Very few
                tune=50,  # Very few
                progressbar=False,
                random_seed=42,
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf], ids=["minimal"])

    # Should still complete without crashing
    results = wf_set.fit_resamples(cv_splits, metrics=metric_set(rmse, mae))
    assert results is not None


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_empty_raises_error():
    """An empty WorkflowSet is a valid, empty container (it does not raise).

    The library tolerates ``from_workflows([])`` (tests/test_backtest relies on
    it); fitting it yields empty results rather than an error.
    """
    empty = WorkflowSet.from_workflows([])
    assert len(empty.workflows) == 0
    results = empty.fit_global(pd.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0]}), group_col="x")
    assert results.results == []


# ============================================================================
# WORKFLOWSET PREDICTIONS TESTS
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_workflowset_predictions_saved(regression_data, cv_splits):
    """Test that predictions can be saved and retrieved."""
    wf = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            linear_reg().set_engine(
                "pymc", chains=2, draws=200, tune=150, progressbar=False, random_seed=42
            )
        )
    )

    wf_set = WorkflowSet.from_workflows([wf], ids=["bayesian"])
    results = wf_set.fit_resamples(
        cv_splits, metrics=metric_set(rmse, mae), control={"save_pred": True}
    )

    # Check if predictions are available
    # This depends on the control parameter being respected
    assert results is not None
