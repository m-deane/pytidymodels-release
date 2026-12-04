"""
Smoke tests for extended causal feature selection methods.

These are basic tests to verify that all methods can be instantiated
and run without errors on simple synthetic data.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe


@pytest.fixture
def simple_timeseries_data():
    """Create simple time series data for testing."""
    np.random.seed(42)
    n = 200

    # Create causal structure: x1 -> x2 -> y
    x1 = np.random.randn(n)
    x2 = 0.5 * x1 + np.random.randn(n) * 0.1
    x3 = np.random.randn(n)  # Noise variable
    y = 0.7 * x2 + np.random.randn(n) * 0.1

    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture
def intervention_data():
    """Create data with intervention for causal impact testing."""
    np.random.seed(42)
    n = 150

    x1 = np.random.randn(n)
    x2 = np.random.randn(n)

    # Pre-intervention: y depends on x1 and x2
    y = np.zeros(n)
    y[:100] = 0.5 * x1[:100] + 0.3 * x2[:100] + np.random.randn(100) * 0.1

    # Post-intervention: different relationship
    y[100:] = 0.8 * x1[100:] + 0.1 * x2[100:] + np.random.randn(50) * 0.1

    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


class TestTransferEntropy:
    """Smoke tests for Transfer Entropy step."""

    def test_basic_functionality(self, simple_timeseries_data):
        """Test basic Transfer Entropy step."""
        rec = recipe().step_select_transfer_entropy(
            outcome="y",
            k=3,  # Fewer bins for small dataset
            embedding_dim=1,
            top_n=2,
            n_permutations=10,  # Fewer permutations for speed
        )

        prepped = rec.prep(simple_timeseries_data)
        result = prepped.bake(simple_timeseries_data)

        # Should have outcome + some selected features (or all if none pass significance)
        assert "y" in result.columns
        assert len(result.columns) >= 1
        # When top_n features pass significance: at most top_n + outcome columns.
        # When no features pass significance, bake() falls back to returning all
        # original columns (pass-through behaviour), so we just check the upper bound.
        assert len(result.columns) <= len(simple_timeseries_data.columns)

    def test_with_workflow(self, simple_timeseries_data):
        """Test Transfer Entropy in workflow context."""
        from py_workflows import workflow
        from py_parsnip import linear_reg

        rec = recipe().step_select_transfer_entropy(outcome="y", k=3, top_n=2, n_permutations=10)

        wf = workflow().add_recipe(rec).add_model(linear_reg())
        fit = wf.fit(simple_timeseries_data)

        # Should complete without errors
        assert fit is not None

    def test_warns_when_falling_back_to_unfiltered_passthrough(self):
        """Regression test: when no feature clears the significance threshold,
        bake() falls back to an unfiltered passthrough of all original columns
        (documented, intentional behavior) -- but this must not happen
        silently. A UserWarning must be raised so a caller can tell their
        causal filter selected nothing rather than assuming it worked."""
        np.random.seed(0)
        n = 100
        df = pd.DataFrame(
            {
                "y": np.random.randn(n),
                "x1": np.random.randn(n),  # pure noise, unrelated to y
            }
        )

        rec = recipe().step_select_transfer_entropy(
            outcome="y",
            k=3,
            top_n=1,
            n_permutations=10,
            significance_level=0.001,
        )

        with pytest.warns(UserWarning, match="Keeping all features"):
            prepped = rec.prep(df)

        result = prepped.bake(df)
        assert "x1" in result.columns  # confirms the passthrough actually happened


class TestCausalImpact:
    """Smoke tests for Causal Impact step."""

    def test_basic_functionality(self, intervention_data):
        """Test basic Causal Impact step."""
        rec = recipe().step_select_causal_impact(
            outcome="y", intervention_index=100, top_n=2, n_samples=100  # Fewer samples for speed
        )

        prepped = rec.prep(intervention_data)
        result = prepped.bake(intervention_data)

        # Should have outcome + selected features
        assert "y" in result.columns
        assert len(result.columns) >= 1


class TestCCM:
    """Smoke tests for CCM step."""

    def test_basic_functionality(self, simple_timeseries_data):
        """Test basic CCM step."""
        rec = recipe().step_select_ccm(outcome="y", embedding_dim=2, tau=1, top_n=2)

        prepped = rec.prep(simple_timeseries_data)
        result = prepped.bake(simple_timeseries_data)

        # Should have outcome + selected features
        assert "y" in result.columns
        assert len(result.columns) >= 1

    def test_series_shorter_than_embedding_does_not_crash(self):
        """Regression test: when the series is too short for the requested
        embedding ((embedding_dim - 1) * tau >= len(series)), the bounds
        guard in _ccm_at_lib_size must reject the library size BEFORE
        _create_shadow_manifold sizes an array with a negative dimension.
        Previously this raised 'ValueError: negative dimensions are not
        allowed' straight out of prep() instead of degrading gracefully."""
        rng = np.random.default_rng(0)
        n = 3
        df = pd.DataFrame(
            {
                "y": rng.normal(size=n),
                "x1": rng.normal(size=n),
            }
        )

        rec = recipe().step_select_ccm(outcome="y", embedding_dim=5, tau=1)  # (5-1)*1 = 4 > n=3

        prepped = rec.prep(df)  # must not raise

        # No feature can pass the causality bar with an embedding that
        # doesn't fit the data, so CCM score falls back to 0.0 for all.
        step_obj = prepped.steps[0] if hasattr(prepped, "steps") else prepped
        assert step_obj.ccm_scores["x1"] == 0.0


class TestCITests:
    """Smoke tests for Conditional Independence Tests step."""

    def test_basic_functionality(self, simple_timeseries_data):
        """Test basic CI Tests step."""
        rec = recipe().step_select_ci_tests(
            outcome="y",
            tests=["parcorr", "mutual_info"],
            alpha=0.1,  # More lenient for small dataset
            top_n=2,
        )

        prepped = rec.prep(simple_timeseries_data)
        result = prepped.bake(simple_timeseries_data)

        # Should have outcome + selected features
        assert "y" in result.columns
        assert len(result.columns) >= 1


class TestGES:
    """Smoke tests for GES step."""

    def test_basic_functionality(self, simple_timeseries_data):
        """Test basic GES step."""
        rec = recipe().step_select_ges(outcome="y", score_type="bic", top_n=2, max_parents=3)

        prepped = rec.prep(simple_timeseries_data)
        result = prepped.bake(simple_timeseries_data)

        # Should have outcome + selected features
        assert "y" in result.columns
        assert len(result.columns) >= 1


class TestDYNOTEARS:
    """Smoke tests for DYNOTEARS step."""

    def test_basic_functionality(self, simple_timeseries_data):
        """Test basic DYNOTEARS step."""
        rec = recipe().step_select_dynotears(
            outcome="y", max_lag=1, top_n=2, max_iter=20  # Fewer iterations for speed
        )

        prepped = rec.prep(simple_timeseries_data)
        result = prepped.bake(simple_timeseries_data)

        # Should have outcome + selected features
        assert "y" in result.columns
        assert len(result.columns) >= 1


class TestDoWhy:
    """Smoke tests for DoWhy step."""

    def test_basic_functionality(self, simple_timeseries_data):
        """Test basic DoWhy step."""
        rec = recipe().step_select_dowhy(
            outcome="y", treatment_cols=["x1", "x2"], method="backdoor", top_n=2
        )

        prepped = rec.prep(simple_timeseries_data)
        result = prepped.bake(simple_timeseries_data)

        # Should have outcome + selected features
        assert "y" in result.columns
        assert len(result.columns) >= 1


class TestIV:
    """Smoke tests for Instrumental Variables step."""

    @pytest.fixture
    def iv_data(self):
        """Create data with instrumental variables."""
        np.random.seed(42)
        n = 200

        # z1, z2: instruments
        z1 = np.random.randn(n)
        z2 = np.random.randn(n)

        # treatment: affected by instruments
        treatment = 0.5 * z1 + 0.3 * z2 + np.random.randn(n) * 0.1

        # x1, x2: covariates
        x1 = np.random.randn(n)
        x2 = np.random.randn(n)

        # y: outcome
        y = 0.7 * treatment + 0.2 * x1 + 0.3 * x2 + np.random.randn(n) * 0.1

        return pd.DataFrame(
            {"y": y, "treatment": treatment, "z1": z1, "z2": z2, "x1": x1, "x2": x2}
        )

    def test_basic_functionality(self, iv_data):
        """Test basic IV step."""
        rec = recipe().step_select_iv(
            outcome="y", treatment_col="treatment", instrument_cols=["z1", "z2"], top_n=2
        )

        prepped = rec.prep(iv_data)
        result = prepped.bake(iv_data)

        # Should have outcome + treatment + selected covariates
        assert "y" in result.columns
        assert len(result.columns) >= 1

    def test_bake_always_retains_treatment_and_instruments(self, iv_data):
        """Regression test: treatment_col/instrument_cols must never be dropped
        by bake(), since they are inputs to this step (not selectable outputs)
        and are required by any downstream causal-effect estimator."""
        rec = recipe().step_select_iv(
            outcome="y", treatment_col="treatment", instrument_cols=["z1", "z2"], top_n=1
        )

        prepped = rec.prep(iv_data)
        result = prepped.bake(iv_data)

        assert "treatment" in result.columns
        assert "z1" in result.columns
        assert "z2" in result.columns

    def test_iv_estimates_reflect_covariates_own_effect(self):
        """Regression test: iv_estimates must rank covariates by their OWN
        second-stage coefficient, not by the treatment's IV-corrected effect
        (which barely varies with which covariate happens to be included).
        Constructs a covariate with a strong own-effect on y (x_strong) and
        one with ~zero own-effect (x_weak, pure noise unrelated to y or the
        treatment) and checks the strong one is ranked higher."""
        np.random.seed(0)
        n = 500

        z1 = np.random.randn(n)
        z2 = np.random.randn(n)
        treatment = 0.6 * z1 + 0.5 * z2 + np.random.randn(n) * 0.2
        x_strong = np.random.randn(n)
        x_weak = np.random.randn(n)  # unrelated to y or treatment
        y = 0.8 * treatment + 1.5 * x_strong + np.random.randn(n) * 0.1

        df = pd.DataFrame(
            {
                "y": y,
                "treatment": treatment,
                "z1": z1,
                "z2": z2,
                "x_strong": x_strong,
                "x_weak": x_weak,
            }
        )

        rec = recipe().step_select_iv(
            outcome="y",
            treatment_col="treatment",
            instrument_cols=["z1", "z2"],
            top_n=5,
            min_f_stat=0.0,
        )
        prepped = rec.prep(df)
        step_obj = prepped.steps[0] if hasattr(prepped, "steps") else prepped

        assert step_obj.iv_estimates["x_strong"] > step_obj.iv_estimates["x_weak"]
        # The old (buggy) behavior stored the treatment's own IV effect under
        # every covariate's key, so every value was ~identical regardless of
        # the covariate's true relationship to y.
        assert abs(step_obj.iv_estimates["x_strong"] - step_obj.iv_estimates["x_weak"]) > 0.5


class TestPCMCIPlus:
    """Smoke test for PCMCI+ algorithm variant."""

    def test_pcmci_plus_algorithm(self, simple_timeseries_data):
        """Test PCMCI+ variant."""
        rec = recipe().step_select_pcmci(
            outcome="y",
            tau_max=2,
            pc_alpha=0.1,
            top_n=2,
            algorithm="pcmci+",  # Test PCMCI+ variant
            verbosity=0,
        )

        prepped = rec.prep(simple_timeseries_data)
        result = prepped.bake(simple_timeseries_data)

        # Should have outcome + selected features
        assert "y" in result.columns
        assert len(result.columns) >= 1

    def test_pcmci_standard_algorithm(self, simple_timeseries_data):
        """Test standard PCMCI algorithm still works."""
        rec = recipe().step_select_pcmci(
            outcome="y",
            tau_max=2,
            pc_alpha=0.1,
            top_n=2,
            algorithm="pcmci",  # Standard variant
            verbosity=0,
        )

        prepped = rec.prep(simple_timeseries_data)
        result = prepped.bake(simple_timeseries_data)

        # Should have outcome + selected features
        assert "y" in result.columns
        assert len(result.columns) >= 1


class TestSequentialCausalSteps:
    """Test combining multiple causal steps."""

    def test_sequential_application(self, simple_timeseries_data):
        """Test applying multiple causal steps in sequence."""
        rec = (
            recipe()
            .step_select_ci_tests(outcome="y", top_n=3, alpha=0.2)
            .step_select_transfer_entropy(outcome="y", top_n=2, k=3, n_permutations=10)
        )

        prepped = rec.prep(simple_timeseries_data)
        result = prepped.bake(simple_timeseries_data)

        # Should preserve outcome and narrow down features
        assert "y" in result.columns
        assert len(result.columns) >= 1
        assert len(result.columns) <= 4  # y + up to 3 features max from first step
