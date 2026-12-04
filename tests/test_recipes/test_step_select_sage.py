"""
Tests for StepSelectSAGE — SAGE feature selection step.

Tests that call the sage library (smoke, grouped, import-error) are skipped
when ``sage-importance`` is not installed.  Validation and no-op tests run
unconditionally since they never actually invoke sage.
"""

import importlib.util
import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch

from py_recipes.steps.sage_selection import StepSelectSAGE

# Mark tests that actually require sage-importance
_requires_sage = pytest.mark.skipif(
    importlib.util.find_spec("sage") is None,
    reason="sage-importance not installed — run: pip install sage-importance",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_data(n: int = 50, n_features: int = 4, seed: int = 0) -> pd.DataFrame:
    """Create simple synthetic regression data."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n_features))
    y = X[:, 0] * 2.0 + X[:, 1] * 0.5 + rng.standard_normal(n) * 0.1
    cols = [f"x{i+1}" for i in range(n_features)] + ["y"]
    return pd.DataFrame(np.column_stack([X, y]), columns=cols)


# ---------------------------------------------------------------------------
# Test 1: smoke test — basic selection with top_n=1
# ---------------------------------------------------------------------------


@_requires_sage
def test_sage_smoke():
    """StepSelectSAGE with top_n=1 should return outcome + exactly 1 feature."""
    from sklearn.ensemble import RandomForestRegressor

    data = _make_data(n=50, n_features=4)
    model = RandomForestRegressor(n_estimators=10, random_state=0)
    # Fit the model first so SAGE can call it without needing internal fit
    model.fit(data[["x1", "x2", "x3", "x4"]].values, data["y"].values)

    step = StepSelectSAGE(
        outcome="y",
        estimator=model,
        loss="mse",
        top_n=1,
        n_background=20,
        n_permutations=32,
        random_state=0,
    )

    prepared = step.prep(data, training=True)

    assert prepared._is_prepared is True
    assert len(prepared._selected_features) == 1
    assert prepared._selected_features[0] in ["x1", "x2", "x3", "x4"]
    assert isinstance(prepared._sage_values, dict)
    assert len(prepared._sage_values) == 4  # one entry per feature

    baked = prepared.bake(data)
    # bake() must contain outcome + 1 feature (= 2 numeric cols; may also include
    # non-numeric passthrough columns, but there are none here)
    numeric_cols = [c for c in baked.columns if pd.api.types.is_numeric_dtype(baked[c])]
    assert (
        len(numeric_cols) == 2
    ), f"Expected 2 numeric columns (outcome + 1 feature), got {numeric_cols}"
    assert "y" in baked.columns


# ---------------------------------------------------------------------------
# Test 2: grouped SAGE — group-level selection
# ---------------------------------------------------------------------------


@_requires_sage
def test_sage_grouped():
    """Group-level SAGE should select a group and return all its columns."""
    from sklearn.ensemble import RandomForestRegressor

    data = _make_data(n=60, n_features=3)
    model = RandomForestRegressor(n_estimators=10, random_state=0)
    model.fit(data[["x1", "x2", "x3"]].values, data["y"].values)

    feature_groups = {"grp1": ["x1", "x2"], "grp2": ["x3"]}

    step = StepSelectSAGE(
        outcome="y",
        estimator=model,
        loss="mse",
        top_n=1,
        feature_groups=feature_groups,
        n_background=20,
        n_permutations=32,
        random_state=0,
    )

    prepared = step.prep(data, training=True)

    assert prepared._is_prepared is True
    # _sage_values should be keyed by group names
    assert set(prepared._sage_values.keys()).issubset({"grp1", "grp2"})

    baked = prepared.bake(data)
    # At least the outcome column must be present
    assert "y" in baked.columns
    # The selected features must all be present in baked output
    for col in prepared._selected_features:
        assert col in baked.columns, f"Expected '{col}' in baked output; got {list(baked.columns)}"


# ---------------------------------------------------------------------------
# Test 3: ImportError message for missing sage-importance
# ---------------------------------------------------------------------------


@_requires_sage
def test_sage_import_error_message():
    """When sage-importance is not importable, the error must name the install command."""
    import builtins

    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "sage":
            raise ImportError("No module named 'sage'")
        return real_import(name, *args, **kwargs)

    from sklearn.ensemble import RandomForestRegressor

    data = _make_data(n=40, n_features=3)
    model = RandomForestRegressor(n_estimators=5, random_state=0)
    model.fit(data[["x1", "x2", "x3"]].values, data["y"].values)

    step = StepSelectSAGE(
        outcome="y",
        estimator=model,
        top_n=1,
        n_background=10,
        n_permutations=16,
        random_state=0,
    )

    with patch("builtins.__import__", side_effect=mock_import):
        with pytest.raises(ImportError, match="pip install sage-importance"):
            step.prep(data, training=True)


# ---------------------------------------------------------------------------
# Additional: validation errors in __post_init__
# ---------------------------------------------------------------------------


def test_sage_invalid_loss():
    with pytest.raises(ValueError, match="loss must be one of"):
        StepSelectSAGE(outcome="y", loss="rmse")


def test_sage_invalid_n_background():
    with pytest.raises(ValueError, match="n_background must be >= 1"):
        StepSelectSAGE(outcome="y", n_background=0)


def test_sage_invalid_embargo_rows():
    with pytest.raises(ValueError, match="embargo_rows must be >= 0"):
        StepSelectSAGE(outcome="y", embargo_rows=-1)


def test_sage_no_estimator_raises():
    """prep() without an estimator should raise ValueError immediately."""
    data = _make_data(n=30)
    step = StepSelectSAGE(outcome="y", top_n=1)
    with pytest.raises(ValueError, match="estimator is required"):
        step.prep(data, training=True)


# ---------------------------------------------------------------------------
# Additional: skip / not-training no-op
# ---------------------------------------------------------------------------


def test_sage_skip():
    """step.skip=True → prep() returns self unchanged and bake() is identity."""
    data = _make_data(n=30)
    step = StepSelectSAGE(outcome="y", top_n=1, skip=True)
    result = step.prep(data, training=True)
    assert result is step
    baked = step.bake(data)
    assert list(baked.columns) == list(data.columns)


def test_sage_not_training():
    """training=False → prep() returns self unchanged."""
    data = _make_data(n=30)
    step = StepSelectSAGE(outcome="y", top_n=1)
    result = step.prep(data, training=False)
    assert result is step


# ---------------------------------------------------------------------------
# Additional: immutability — prep() does not mutate original instance
# ---------------------------------------------------------------------------


@_requires_sage
def test_sage_prep_immutable():
    """prep() must return a new instance, not mutate self."""
    from sklearn.ensemble import RandomForestRegressor

    data = _make_data(n=50, n_features=3)
    model = RandomForestRegressor(n_estimators=10, random_state=0)
    model.fit(data[["x1", "x2", "x3"]].values, data["y"].values)

    step = StepSelectSAGE(
        outcome="y",
        estimator=model,
        top_n=1,
        n_background=15,
        n_permutations=16,
        random_state=0,
    )

    prepared = step.prep(data, training=True)
    assert prepared is not step
    assert step._is_prepared is False, "Original instance must NOT be mutated by prep()"
    assert prepared._is_prepared is True
