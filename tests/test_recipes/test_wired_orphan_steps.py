"""Real prep+bake round-trip tests for the 12 newly-wired orphan Recipe steps.

The package was reinstalled wiring up 12 previously-orphaned Recipe methods plus a
new ``bidirectional=`` argument on ``step_select_granger``. This module exercises each
wired method with an actual ``prep`` + ``bake`` round-trip on a tiny synthetic frame
(``target ~ .`` formula), supplying ``outcome=`` for supervised selection steps.

Steps that need an uninstalled optional dependency (tsfresh, PyWavelets/pywt) are
skipped only after an importability check — they are still real round-trips wherever
the dependency is present.
"""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from py_recipes import Recipe

# Newly-wired methods (the 12 orphans). Granger's bidirectional flag is tested
# separately at the bottom of the module.
WIRED_METHODS = [
    "step_cyclic_encode",
    "step_lag_auto",
    "step_select_aggregator",
    "step_select_consensus_boruta",
    "step_select_ensemble",
    "step_select_genetic_rl",
    "step_select_monotonic",
    "step_select_regime_aware",
    "step_select_screening",
    "step_spectral",
    "step_tsfresh",
    "step_wavelet",
]


def _dep_available(module_name: str) -> bool:
    """True if an optional dependency can be imported in this environment."""
    return importlib.util.find_spec(module_name) is not None


@pytest.fixture
def synthetic_df():
    """Tiny synthetic frame: 3 numeric predictors + a linear target."""
    rng = np.random.default_rng(0)
    n = 80
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
        }
    )
    df["target"] = 2.0 * df["x1"] - 1.5 * df["x2"] + rng.normal(scale=0.3, size=n)
    return df


# ---------------------------------------------------------------------------
# Wiring sanity: every method exists as a bound Recipe method.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method_name", WIRED_METHODS)
def test_method_is_wired(method_name):
    """Each orphan step is now a callable method on Recipe."""
    method = getattr(Recipe, method_name, None)
    assert method is not None, f"{method_name} is not wired onto Recipe"
    assert callable(method), f"{method_name} is not callable"


# ---------------------------------------------------------------------------
# Helpers for round-trip assertions.
# ---------------------------------------------------------------------------


def _roundtrip(recipe: Recipe, df: pd.DataFrame) -> pd.DataFrame:
    """Run a real prep + bake and return the baked frame."""
    prepared = recipe.prep(df)
    baked = prepared.bake(df)
    assert isinstance(baked, pd.DataFrame)
    assert len(baked) == len(df)
    return baked


def _prepared_selection_step(df: pd.DataFrame, builder):
    """Prep a single-step recipe and return its prepared step.

    The aggregator meta-step consumes *already-prepared* selection steps that
    expose ``_selected_features``; this produces one from a real prep pass.
    """
    recipe = builder(Recipe("target ~ ."))
    prepared = recipe.prep(df)
    step = prepared.steps[-1]
    assert hasattr(step, "_selected_features")
    return step


# ---------------------------------------------------------------------------
# Per-step round-trip tests.
# ---------------------------------------------------------------------------


def test_step_cyclic_encode_roundtrip(synthetic_df):
    """Cyclic (sin/cos) encoding of a column produces new feature columns."""
    rec = Recipe("target ~ .").step_cyclic_encode("x1")
    baked = _roundtrip(rec, synthetic_df)
    sincos = [c for c in baked.columns if c.startswith("x1_") and ("_sin" in c or "_cos" in c)]
    assert sincos, f"expected sin/cos columns from x1, got {list(baked.columns)}"


def test_step_lag_auto_roundtrip(synthetic_df):
    """Auto-lag selection builds lag features from the chosen columns."""
    rec = Recipe("target ~ .").step_lag_auto(outcome="target", max_lag=5)
    baked = _roundtrip(rec, synthetic_df)
    lag_cols = [c for c in baked.columns if "_lag_" in c]
    assert lag_cols, f"expected lag columns, got {list(baked.columns)}"


def test_step_select_aggregator_roundtrip(synthetic_df):
    """Aggregator combines selections from already-prepared selection steps."""
    s1 = _prepared_selection_step(
        synthetic_df,
        lambda r: r.step_select_monotonic(outcome="target", threshold=0.1),
    )
    s2 = _prepared_selection_step(
        synthetic_df,
        lambda r: r.step_select_screening(outcome="target", screening_top_n=3, refined_top_n=2),
    )
    rec = Recipe("target ~ .").step_select_aggregator(
        outcome="target", steps=[s1, s2], aggregation="union"
    )
    baked = _roundtrip(rec, synthetic_df)
    # Outcome is always retained; at least one informative predictor survives.
    assert "target" in baked.columns
    assert "x1" in baked.columns


def test_step_select_consensus_boruta_roundtrip(synthetic_df):
    """Consensus-Boruta runs multiple Boruta passes and keeps the outcome."""
    rec = Recipe("target ~ .").step_select_consensus_boruta(
        outcome="target", n_runs=2, max_iter=10, random_state=0
    )
    baked = _roundtrip(rec, synthetic_df)
    assert "target" in baked.columns


def test_step_select_ensemble_roundtrip(synthetic_df):
    """Ensemble selection votes across methods and keeps the outcome."""
    rec = Recipe("target ~ .").step_select_ensemble(outcome="target", top_n=2, random_state=0)
    baked = _roundtrip(rec, synthetic_df)
    assert "target" in baked.columns


def test_step_select_genetic_rl_roundtrip(synthetic_df):
    """Genetic + offline-RL selection round-trips with a tiny GA budget.

    ``ga_step`` requires an outcome and a model; RL training is disabled to keep
    the test fast (the GA core path is what we exercise).
    """
    from py_parsnip import linear_reg
    from py_recipes.steps.genetic_selection import StepSelectGeneticAlgorithm

    ga_step = StepSelectGeneticAlgorithm(
        outcome="target",
        model=linear_reg().set_engine("sklearn"),
        population_size=6,
        generations=2,
        cv_folds=2,
        random_state=0,
    )
    rec = Recipe("target ~ .").step_select_genetic_rl(
        ga_step=ga_step,
        rl_offline_train=False,
        rl_online_train=False,
        rl_offline_epochs=1,
    )
    baked = _roundtrip(rec, synthetic_df)
    assert "target" in baked.columns


def test_step_select_monotonic_roundtrip(synthetic_df):
    """Monotonic-relationship selection keeps the outcome + monotone features."""
    rec = Recipe("target ~ .").step_select_monotonic(outcome="target", threshold=0.1)
    baked = _roundtrip(rec, synthetic_df)
    assert "target" in baked.columns
    # x1/x2 are linearly (hence monotonically) related to target.
    assert "x1" in baked.columns


def test_step_select_regime_aware_roundtrip(synthetic_df):
    """Regime-aware selection partitions into regimes and aggregates picks."""
    rec = Recipe("target ~ .").step_select_regime_aware(
        outcome="target",
        n_regimes=2,
        min_regime_samples=10,
        top_n_per_regime=2,
        random_state=0,
    )
    baked = _roundtrip(rec, synthetic_df)
    assert "target" in baked.columns


def test_step_select_screening_roundtrip(synthetic_df):
    """Two-stage screen-then-refine selection keeps the outcome."""
    rec = Recipe("target ~ .").step_select_screening(
        outcome="target", screening_top_n=3, refined_top_n=2, random_state=0
    )
    baked = _roundtrip(rec, synthetic_df)
    assert "target" in baked.columns


def test_step_spectral_roundtrip(synthetic_df):
    """Spectral features (FFT magnitudes, dominant freqs) are appended."""
    rec = Recipe("target ~ .").step_spectral(["x1"], fft_coefficients=3, dominant_frequencies=2)
    baked = _roundtrip(rec, synthetic_df)
    spectral_cols = [c for c in baked.columns if c.startswith("x1_fft") or c.startswith("x1_dom")]
    assert spectral_cols, f"expected spectral columns, got {list(baked.columns)}"


@pytest.mark.skipif(
    not _dep_available("tsfresh"),
    reason="tsfresh optional dependency not installed",
)
def test_step_tsfresh_roundtrip(synthetic_df):
    """tsfresh feature extraction round-trips when the dependency is present."""
    rec = Recipe("target ~ .").step_tsfresh(["x1"], feature_set="minimal", select_features=False)
    baked = _roundtrip(rec, synthetic_df)
    assert baked.shape[1] >= synthetic_df.shape[1]


@pytest.mark.skipif(
    not _dep_available("pywt"),
    reason="PyWavelets (pywt) optional dependency not installed",
)
def test_step_wavelet_roundtrip(synthetic_df):
    """Wavelet-decomposition features round-trip when PyWavelets is present."""
    rec = Recipe("target ~ .").step_wavelet(["x1"], level=2)
    baked = _roundtrip(rec, synthetic_df)
    assert baked.shape[1] >= synthetic_df.shape[1]


# ---------------------------------------------------------------------------
# Granger bidirectional argument.
# ---------------------------------------------------------------------------


def test_step_select_granger_bidirectional_flag():
    """step_select_granger accepts bidirectional= and stores it on the step."""
    rec = Recipe("target ~ .").step_select_granger(outcome="target", bidirectional=True)
    step = rec.steps[-1]
    assert step.bidirectional is True


def test_step_select_granger_bidirectional_roundtrip(synthetic_df):
    """A bidirectional Granger selection prep+bakes and retains the outcome."""
    rec = Recipe("target ~ .").step_select_granger(outcome="target", max_lag=2, bidirectional=True)
    baked = _roundtrip(rec, synthetic_df)
    assert "target" in baked.columns
