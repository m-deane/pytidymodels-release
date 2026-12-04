"""
Property-Based Invariant Tests (Theme-B)

Uses Hypothesis to verify structural invariants that must hold for ALL valid
inputs, not just hand-picked examples:

1. mold/forge: forge(new_data, blueprint) produces same column set as mold()
2. Recipe prep/bake: bake(data) columns are deterministic across calls
3. Resampler: train + test indices cover all rows with no overlap
4. ModelSpec: frozen dataclass equality is reflexive after construction
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("hypothesis")
from hypothesis import given, settings, assume, HealthCheck  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from py_hardhat import mold, forge
from py_parsnip import linear_reg
from py_recipes import Recipe
from py_rsample import initial_time_split
from py_workflows import Workflow

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


@st.composite
def numeric_dataframes(draw, min_rows=10, max_rows=100, min_cols=2, max_cols=6):
    """Generate DataFrames with numeric columns and a 'y' outcome."""
    n_rows = draw(st.integers(min_value=min_rows, max_value=max_rows))
    n_cols = draw(st.integers(min_value=min_cols, max_value=max_cols))

    cols = {}
    for i in range(n_cols):
        col_name = f"x{i + 1}"
        cols[col_name] = draw(
            st.lists(
                st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
                min_size=n_rows,
                max_size=n_rows,
            )
        )

    y_values = draw(
        st.lists(
            st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    cols["y"] = y_values

    return pd.DataFrame(cols)


@st.composite
def split_props(draw):
    """Generate valid train/test split proportions."""
    return draw(st.floats(min_value=0.2, max_value=0.9))


# ---------------------------------------------------------------------------
# mold/forge invariants
# ---------------------------------------------------------------------------


class TestMoldForgeInvariants:
    """Property: forge produces the same predictor columns as mold."""

    @given(df=numeric_dataframes())
    @settings(max_examples=30, deadline=30000, suppress_health_check=[HealthCheck.too_slow])
    def test_forge_preserves_predictor_columns(self, df):
        """forge(new_data, blueprint).predictors has the same columns as mold().predictors."""
        molded = mold("y ~ .", df)
        forged = forge(df, molded.blueprint, outcomes=False)

        assert list(forged.predictors.columns) == list(molded.predictors.columns)

    @given(df=numeric_dataframes())
    @settings(max_examples=30, deadline=30000, suppress_health_check=[HealthCheck.too_slow])
    def test_forge_preserves_row_count(self, df):
        """forge output has the same number of rows as input."""
        molded = mold("y ~ .", df)
        forged = forge(df, molded.blueprint, outcomes=False)

        assert len(forged.predictors) == len(df)

    @given(df=numeric_dataframes())
    @settings(max_examples=30, deadline=30000, suppress_health_check=[HealthCheck.too_slow])
    def test_mold_outcomes_match_y(self, df):
        """mold().outcomes contains exactly the 'y' column."""
        molded = mold("y ~ .", df)

        assert "y" in molded.outcomes.columns
        np.testing.assert_array_equal(molded.outcomes["y"].values, df["y"].values)

    @given(df=numeric_dataframes())
    @settings(max_examples=20, deadline=30000, suppress_health_check=[HealthCheck.too_slow])
    def test_mold_predictors_exclude_outcome(self, df):
        """mold().predictors never contains the outcome column."""
        molded = mold("y ~ .", df)

        assert "y" not in molded.predictors.columns


# ---------------------------------------------------------------------------
# Recipe prep/bake invariants
# ---------------------------------------------------------------------------


class TestRecipeBakeInvariants:
    """Property: bake() is deterministic and preserves row count."""

    @given(df=numeric_dataframes(min_rows=20))
    @settings(max_examples=20, deadline=30000, suppress_health_check=[HealthCheck.too_slow])
    def test_bake_deterministic(self, df):
        """Two bake() calls on the same data produce identical results."""
        predictor_cols = [c for c in df.columns if c != "y"]
        rec = Recipe("y ~ .", df).step_normalize(predictor_cols)
        prepped = rec.prep(df)

        baked1 = prepped.bake(df)
        baked2 = prepped.bake(df)

        pd.testing.assert_frame_equal(baked1, baked2)

    @given(df=numeric_dataframes(min_rows=20))
    @settings(max_examples=20, deadline=30000, suppress_health_check=[HealthCheck.too_slow])
    def test_bake_preserves_row_count(self, df):
        """bake() output has the same number of rows as input."""
        predictor_cols = [c for c in df.columns if c != "y"]
        rec = Recipe("y ~ .", df).step_normalize(predictor_cols)
        prepped = rec.prep(df)
        baked = prepped.bake(df)

        assert len(baked) == len(df)


# ---------------------------------------------------------------------------
# Resampler invariants
# ---------------------------------------------------------------------------


class TestResamplerInvariants:
    """Property: train/test indices partition the data without overlap or gaps."""

    @given(df=numeric_dataframes(min_rows=20), prop=split_props())
    @settings(max_examples=30, deadline=30000, suppress_health_check=[HealthCheck.too_slow])
    def test_split_covers_all_rows(self, df, prop):
        """train rows + test rows = total rows."""
        split = initial_time_split(df, prop=prop)
        train = split.training()
        test = split.testing()

        assert len(train) + len(test) == len(df)

    @given(df=numeric_dataframes(min_rows=20), prop=split_props())
    @settings(max_examples=30, deadline=30000, suppress_health_check=[HealthCheck.too_slow])
    def test_split_no_overlap(self, df, prop):
        """Train and test index sets are disjoint."""
        split = initial_time_split(df, prop=prop)
        train_idx = set(split.split.in_id)
        test_idx = set(split.split.out_id)

        assert train_idx.isdisjoint(test_idx)

    @given(df=numeric_dataframes(min_rows=20), prop=split_props())
    @settings(max_examples=20, deadline=30000, suppress_health_check=[HealthCheck.too_slow])
    def test_split_prop_approximately_correct(self, df, prop):
        """Actual train proportion is within ±1 row of requested."""
        split = initial_time_split(df, prop=prop)
        train = split.training()
        expected_n = int(len(df) * prop)

        assert abs(len(train) - expected_n) <= 1


# ---------------------------------------------------------------------------
# ModelSpec invariants
# ---------------------------------------------------------------------------


class TestModelSpecInvariants:
    """Property: ModelSpec frozen dataclass contract."""

    @given(
        penalty=st.floats(min_value=0.0, max_value=10.0, allow_nan=False),
        mixture=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    )
    @settings(max_examples=30, deadline=10000)
    def test_spec_equality_reflexive(self, penalty, mixture):
        """A ModelSpec equals itself regardless of parameter values."""
        spec = linear_reg().set_engine("sklearn", penalty=penalty, mixture=mixture)
        assert spec == spec

    @given(
        penalty=st.floats(min_value=0.0, max_value=10.0, allow_nan=False),
        mixture=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    )
    @settings(max_examples=30, deadline=10000)
    def test_spec_args_round_trip(self, penalty, mixture):
        """Args survive the MappingProxyType freeze."""
        spec = linear_reg().set_engine("sklearn", penalty=penalty, mixture=mixture)
        assert float(spec.args["penalty"]) == penalty
        assert float(spec.args["mixture"]) == mixture
