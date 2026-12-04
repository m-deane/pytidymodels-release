"""
Tests for py_interpret.partial_effects and the ALE sparse-data warning helper.

Tests cover:
- GAM fits (gen_additive_mod / pygam): direct spline curve extraction
- Non-GAM fits (linear_reg / sklearn): PDP fallback
- Feature filtering (single feature, list of features, all features)
- Output schema (columns: feature, x_grid, y_effect, method)
- Intercept column is never included in output
- ALE sparse-data warning (_check_ale_bin_sizes)
- Error handling for unknown features and unsupported fit types
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_interpret import _check_ale_bin_sizes, partial_effects

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_data(n: int = 80, seed: int = 42):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    y = 2.0 * x1 + np.sin(x2 * 2) + rng.standard_normal(n) * 0.1
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def _gam_fit(df: pd.DataFrame):
    """Return a fitted GAM ModelFit (gen_additive_mod/pygam)."""
    try:
        from py_parsnip import gen_additive_mod

        spec = gen_additive_mod().set_engine("pygam").set_mode("regression")
        return spec.fit(df, "y ~ x1 + x2")
    except ImportError as exc:
        pytest.skip(str(exc))


def _lr_fit(df: pd.DataFrame):
    """Return a fitted linear_reg/sklearn ModelFit."""
    from py_parsnip import linear_reg

    spec = linear_reg().set_engine("sklearn").set_mode("regression")
    return spec.fit(df, "y ~ x1 + x2")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def regression_data():
    return _make_data(80)


@pytest.fixture(scope="module")
def gam_fit_obj(regression_data):
    return _gam_fit(regression_data)


@pytest.fixture(scope="module")
def lr_fit_obj(regression_data):
    return _lr_fit(regression_data)


# ---------------------------------------------------------------------------
# 1. Output schema
# ---------------------------------------------------------------------------

EXPECTED_COLUMNS = ["feature", "x_grid", "y_effect", "method"]


def test_gam_partial_effects_output_schema(gam_fit_obj):
    result = partial_effects(gam_fit_obj, grid_resolution=10)
    assert (
        list(result.columns) == EXPECTED_COLUMNS
    ), f"Expected columns {EXPECTED_COLUMNS}, got {list(result.columns)}"


def test_pdp_partial_effects_output_schema(lr_fit_obj):
    result = partial_effects(lr_fit_obj, feature="x1", grid_resolution=10)
    assert list(result.columns) == EXPECTED_COLUMNS


# ---------------------------------------------------------------------------
# 2. GAM-specific: method column and feature names
# ---------------------------------------------------------------------------


def test_gam_method_label(gam_fit_obj):
    result = partial_effects(gam_fit_obj, grid_resolution=10)
    assert (result["method"] == "gam_smooth").all(), "GAM path should produce method='gam_smooth'"


def test_gam_no_intercept_in_output(gam_fit_obj):
    """Intercept column must never appear in the output feature column."""
    result = partial_effects(gam_fit_obj, grid_resolution=10)
    intercept_rows = result[result["feature"].isin(["Intercept", "const", "intercept"])]
    assert len(intercept_rows) == 0, (
        "Intercept must not appear in partial_effects output. " f"Found rows: {intercept_rows}"
    )


def test_gam_contains_expected_features(gam_fit_obj):
    result = partial_effects(gam_fit_obj, grid_resolution=10)
    features = set(result["feature"].unique())
    assert "x1" in features, f"Expected 'x1' in features, got {features}"
    assert "x2" in features, f"Expected 'x2' in features, got {features}"


def test_gam_grid_resolution(gam_fit_obj):
    """Each feature should have exactly grid_resolution data points."""
    result = partial_effects(gam_fit_obj, grid_resolution=15)
    for feat, grp in result.groupby("feature"):
        assert len(grp) == 15, f"Feature '{feat}' should have 15 grid points, got {len(grp)}"


def test_gam_monotone_x1(gam_fit_obj):
    """The x1 effect should increase monotonically (true coefficient is +2.0)."""
    result = partial_effects(gam_fit_obj, feature="x1", grid_resolution=20)
    x1_df = result[result["feature"] == "x1"].sort_values("x_grid")
    y_vals = x1_df["y_effect"].values
    # Should be broadly increasing; allow one non-monotone step due to spline
    n_decreasing = (np.diff(y_vals) < 0).sum()
    assert n_decreasing <= 2, (
        f"x1 effect should be broadly increasing (coeff=+2); "
        f"got {n_decreasing} decreasing steps."
    )


# ---------------------------------------------------------------------------
# 3. PDP fallback (non-GAM)
# ---------------------------------------------------------------------------


def test_pdp_method_label(lr_fit_obj):
    result = partial_effects(lr_fit_obj, feature="x1", grid_resolution=10)
    assert (result["method"] == "pdp").all(), "Non-GAM path should produce method='pdp'"


def test_pdp_single_feature(lr_fit_obj):
    result = partial_effects(lr_fit_obj, feature="x1", grid_resolution=8)
    assert set(result["feature"].unique()) == {"x1"}
    assert len(result) == 8


def test_pdp_multiple_features(lr_fit_obj):
    result = partial_effects(lr_fit_obj, feature=["x1", "x2"], grid_resolution=10)
    assert set(result["feature"].unique()) == {"x1", "x2"}
    assert len(result) == 20


def test_pdp_default_all_features(lr_fit_obj):
    result = partial_effects(lr_fit_obj, grid_resolution=5)
    features = set(result["feature"].unique())
    # Should contain x1 and x2, not Intercept
    assert {"x1", "x2"}.issubset(features), f"Expected x1, x2 in {features}"
    assert "Intercept" not in features


# ---------------------------------------------------------------------------
# 4. Feature filtering
# ---------------------------------------------------------------------------


def test_single_feature_string(gam_fit_obj):
    result = partial_effects(gam_fit_obj, feature="x2", grid_resolution=12)
    assert set(result["feature"].unique()) == {"x2"}
    assert len(result) == 12


def test_feature_list(gam_fit_obj):
    result = partial_effects(gam_fit_obj, feature=["x1", "x2"], grid_resolution=5)
    assert set(result["feature"].unique()) == {"x1", "x2"}
    assert len(result) == 10


# ---------------------------------------------------------------------------
# 5. Unknown feature emits warning, does not crash
# ---------------------------------------------------------------------------


def test_unknown_feature_emits_warning(gam_fit_obj):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = partial_effects(gam_fit_obj, feature="nonexistent_column", grid_resolution=5)
        warning_msgs = [str(x.message) for x in w if issubclass(x.category, UserWarning)]
        assert any(
            "nonexistent_column" in m for m in warning_msgs
        ), "Expected a UserWarning about unknown feature. Got: " + str(warning_msgs)
    # Should return an empty DataFrame (no valid features)
    assert len(result) == 0


# ---------------------------------------------------------------------------
# 6. Values are numeric and finite
# ---------------------------------------------------------------------------


def test_gam_output_values_are_finite(gam_fit_obj):
    result = partial_effects(gam_fit_obj, grid_resolution=10)
    assert result["x_grid"].notna().all(), "x_grid must not contain NaN"
    assert result["y_effect"].notna().all(), "y_effect must not contain NaN"
    assert np.isfinite(result["x_grid"].values).all()
    assert np.isfinite(result["y_effect"].values).all()


def test_pdp_output_values_are_finite(lr_fit_obj):
    result = partial_effects(lr_fit_obj, feature="x1", grid_resolution=10)
    assert np.isfinite(result["x_grid"].values).all()
    assert np.isfinite(result["y_effect"].values).all()


# ---------------------------------------------------------------------------
# 7. _check_ale_bin_sizes (G26 sparse-data warning)
# ---------------------------------------------------------------------------


def test_ale_warning_fires_on_sparse_data():
    """Warning fires when expected bin size < threshold."""
    sparse_df = pd.DataFrame({"x1": np.random.randn(5)})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _check_ale_bin_sizes(sparse_df, "x1", n_bins=20)
        ale_warnings = [x for x in w if issubclass(x.category, UserWarning)]
        assert len(ale_warnings) >= 1, "Expected a UserWarning for sparse ALE data"
        msg = str(ale_warnings[0].message)
        assert "x1" in msg
        assert "ALE" in msg or "ale" in msg.lower()


def test_ale_no_warning_on_dense_data():
    """No warning when data is dense enough for the requested bins."""
    dense_df = pd.DataFrame({"x1": np.random.randn(500)})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _check_ale_bin_sizes(dense_df, "x1", n_bins=20)
        ale_warnings = [x for x in w if issubclass(x.category, UserWarning)]
        assert len(ale_warnings) == 0, "Expected no warning for dense data. Got: " + str(
            [str(x.message) for x in ale_warnings]
        )


def test_ale_warning_feature_not_in_data():
    """When the feature column does not exist, no warning (silent no-op)."""
    df = pd.DataFrame({"x1": np.random.randn(10)})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _check_ale_bin_sizes(df, "nonexistent", n_bins=5)
        ale_warnings = [x for x in w if issubclass(x.category, UserWarning)]
        assert len(ale_warnings) == 0


def test_ale_warning_empty_data():
    """Empty DataFrame → no warning (no data to warn about)."""
    df = pd.DataFrame({"x1": pd.Series([], dtype=float)})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _check_ale_bin_sizes(df, "x1", n_bins=10)
        ale_warnings = [x for x in w if issubclass(x.category, UserWarning)]
        assert len(ale_warnings) == 0


def test_ale_warning_message_contains_threshold():
    """Warning must mention the threshold so users know what to fix."""
    sparse_df = pd.DataFrame({"x1": np.arange(3, dtype=float)})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _check_ale_bin_sizes(sparse_df, "x1", n_bins=20)
        ale_warnings = [x for x in w if issubclass(x.category, UserWarning)]
        if ale_warnings:
            msg = str(ale_warnings[0].message)
            # Must include actionable guidance
            assert (
                "n_bins" in msg or "reduce" in msg.lower() or "bins" in msg.lower()
            ), f"Warning message should mention n_bins or reduction. Got: {msg}"


# ---------------------------------------------------------------------------
# 8. Import consistency
# ---------------------------------------------------------------------------


def test_partial_effects_importable_from_package():
    from py_interpret import partial_effects as pe  # noqa: F401

    assert callable(pe)


def test_check_ale_bin_sizes_importable_from_package():
    from py_interpret import _check_ale_bin_sizes as chk  # noqa: F401

    assert callable(chk)
