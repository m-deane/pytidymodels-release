"""
Tests for:
- #11  product_type hint on VintagedForecast, ForwardCurve, Settlements, and
       align() auto-steering for spread/margin products.
- #16  from_long_dataframe convenience constructors.
- #17  Constructor signature harmonisation (backward-compatible).
- #18  value_col / column-mapping naming consistency.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from py_signals.core.alignment import align
from py_signals.core.forward_curve import ForwardCurve
from py_signals.core.settlements import Settlements
from py_signals.core.vintaged_forecast import VintagedForecast
from py_signals.exceptions import ConfigurationError

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _make_fund_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "observation_date": ["2025-01-15", "2025-01-16"],
            "data_vintage": ["2025-01-10", "2025-01-15"],
            "target_period": ["2025-03", "2025-03"],
            "value": [5.0, 4.5],
        }
    )


def _make_fwd_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "observation_date": ["2025-01-15", "2025-01-16"],
            "target_period": ["2025-03", "2025-03"],
            "price": [3.0, -1.0],  # negative value to test zero-crossing risk
        }
    )


# ===========================================================================
# Issue #11 — product_type hint and auto-steering
# ===========================================================================


class TestProductTypeOnVintagedForecast:
    def test_default_is_outright(self):
        fc = VintagedForecast.from_dataframe(_make_fund_df())
        assert fc.product_type == "outright"

    def test_spread_accepted(self):
        fc = VintagedForecast.from_dataframe(_make_fund_df(), product_type="spread")
        assert fc.product_type == "spread"

    def test_margin_accepted(self):
        fc = VintagedForecast.from_dataframe(_make_fund_df(), product_type="margin")
        assert fc.product_type == "margin"

    def test_invalid_product_type_raises(self):
        with pytest.raises(ConfigurationError, match="product_type"):
            VintagedForecast.from_dataframe(
                _make_fund_df(), product_type="futures"  # type: ignore[arg-type]
            )

    def test_product_type_preserved_by_as_of(self):
        fc = VintagedForecast.from_dataframe(_make_fund_df(), product_type="spread")
        filtered = fc.as_of("2025-01-15")
        assert filtered.product_type == "spread"

    def test_product_type_preserved_by_at_target(self):
        fc = VintagedForecast.from_dataframe(_make_fund_df(), product_type="margin")
        filtered = fc.at_target("2025-03")
        assert filtered.product_type == "margin"

    def test_init_directly_with_product_type(self):
        """VintagedForecast.__init__ accepts product_type keyword."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [5.0],
            }
        )
        fc = VintagedForecast(df, validate=True, product_type="spread")
        assert fc.product_type == "spread"


class TestProductTypeOnForwardCurve:
    def test_default_is_outright(self):
        curve = ForwardCurve.from_dataframe(
            _make_fwd_df(),
            observation_date="observation_date",
            target_period="target_period",
            value_col="price",
        )
        assert curve.product_type == "outright"

    def test_spread_accepted(self):
        curve = ForwardCurve.from_dataframe(
            _make_fwd_df(),
            observation_date="observation_date",
            target_period="target_period",
            value_col="price",
            product_type="spread",
        )
        assert curve.product_type == "spread"

    def test_invalid_product_type_raises(self):
        with pytest.raises(ConfigurationError, match="product_type"):
            ForwardCurve.from_dataframe(
                _make_fwd_df(),
                observation_date="observation_date",
                target_period="target_period",
                value_col="price",
                product_type="crack",  # type: ignore[arg-type]
            )

    def test_product_type_preserved_by_as_of(self):
        curve = ForwardCurve.from_dataframe(
            _make_fwd_df(),
            observation_date="observation_date",
            target_period="target_period",
            value_col="price",
            product_type="margin",
        )
        filtered = curve.as_of("2025-01-15")
        assert filtered.product_type == "margin"

    def test_product_type_preserved_by_at_target(self):
        curve = ForwardCurve.from_dataframe(
            _make_fwd_df(),
            observation_date="observation_date",
            target_period="target_period",
            value_col="price",
            product_type="spread",
        )
        filtered = curve.at_target("2025-03")
        assert filtered.product_type == "spread"

    def test_init_directly_with_product_type(self):
        """ForwardCurve.__init__ accepts product_type keyword."""
        curve = ForwardCurve(
            data=_make_fwd_df(),
            observation_date_col="observation_date",
            target_period_col="target_period",
            value_col="price",
            product_type="spread",
        )
        assert curve.product_type == "spread"


class TestProductTypeOnSettlements:
    def test_default_is_outright(self):
        df = pd.DataFrame({"month": ["2025-01", "2025-02"], "price": [5.0, 4.5]})
        s = Settlements.from_dataframe(df, settlement_period="month", value_col="price")
        assert s.product_type == "outright"

    def test_spread_accepted(self):
        df = pd.DataFrame({"month": ["2025-01"], "price": [0.5]})
        s = Settlements.from_dataframe(
            df,
            settlement_period="month",
            value_col="price",
            product_type="spread",
        )
        assert s.product_type == "spread"

    def test_invalid_product_type_raises(self):
        df = pd.DataFrame({"month": ["2025-01"], "price": [0.5]})
        with pytest.raises(ConfigurationError, match="product_type"):
            Settlements.from_dataframe(
                df,
                settlement_period="month",
                value_col="price",
                product_type="other",  # type: ignore[arg-type]
            )

    def test_init_directly_with_product_type(self):
        """Settlements.__init__ accepts product_type keyword."""
        internal = pd.DataFrame({"settlement_period": ["2025-01"], "value": [5.0]})
        s = Settlements(internal, product_type="margin")
        assert s.product_type == "margin"


class TestAlignAutoSteerForSpreadMargin:
    """align() must auto-steer percentage/log → simple for spread/margin."""

    def _make_inputs(self, product_type: str):
        """Return (fundamentals, forwards) pair with given product_type."""
        fund_df = _make_fund_df()
        fwd_df = _make_fwd_df()
        fundamentals = VintagedForecast.from_dataframe(fund_df, product_type=product_type)
        forwards = ForwardCurve.from_dataframe(
            fwd_df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="price",
        )
        return fundamentals, forwards

    @pytest.mark.parametrize("method", ["percentage", "log"])
    @pytest.mark.parametrize("pt", ["spread", "margin"])
    def test_percentage_and_log_auto_steered_on_fund_side(self, method, pt):
        fundamentals, forwards = self._make_inputs(pt)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            panel = align(
                fundamentals,
                forwards,
                compute_divergence=method,
                validate=False,
            )
        # Should have emitted a UserWarning mentioning auto-steering
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert any("auto-steering" in str(w.message).lower() for w in user_warnings), (
            f"Expected auto-steering UserWarning for {pt}/{method}, got: "
            f"{[str(w.message) for w in user_warnings]}"
        )
        # Divergence should be simple (fund - fwd), not NaN or inf
        div = panel.to_dataframe()["divergence"]
        assert div.notna().all(), "Divergence should be non-NaN after simple fallback"

    @pytest.mark.parametrize("method", ["percentage", "log"])
    @pytest.mark.parametrize("pt", ["spread", "margin"])
    def test_percentage_and_log_auto_steered_on_fwd_side(self, method, pt):
        fund_df = _make_fund_df()
        fwd_df = _make_fwd_df()
        fundamentals = VintagedForecast.from_dataframe(fund_df)
        forwards = ForwardCurve.from_dataframe(
            fwd_df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="price",
            product_type=pt,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            panel = align(
                fundamentals,
                forwards,
                compute_divergence=method,
                validate=False,
            )
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert any("auto-steering" in str(w.message).lower() for w in user_warnings)
        div = panel.to_dataframe()["divergence"]
        assert div.notna().all()

    def test_outright_percentage_no_auto_steer_warning(self):
        """For outright products, no auto-steer warning (values are positive)."""
        fund_df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [50.0],
            }
        )
        fwd_df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "target_period": ["2025-03"],
                "price": [45.0],
            }
        )
        fundamentals = VintagedForecast.from_dataframe(fund_df)
        forwards = ForwardCurve.from_dataframe(
            fwd_df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="price",
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            align(fundamentals, forwards, compute_divergence="percentage")
        autosteer_warnings = [
            w
            for w in caught
            if issubclass(w.category, UserWarning) and "auto-steering" in str(w.message).lower()
        ]
        assert len(autosteer_warnings) == 0

    def test_simple_method_no_warning_for_spread(self):
        """simple method should never trigger the auto-steer warning."""
        fundamentals, forwards = self._make_inputs("spread")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            align(
                fundamentals,
                forwards,
                compute_divergence="simple",
                validate=False,
            )
        autosteer_warnings = [
            w
            for w in caught
            if issubclass(w.category, UserWarning) and "auto-steering" in str(w.message).lower()
        ]
        assert len(autosteer_warnings) == 0


# ===========================================================================
# Issue #16 — from_long_dataframe convenience constructors
# ===========================================================================


class TestFromLongDataframeVintagedForecast:
    def test_basic_usage(self):
        df = pd.DataFrame(
            {
                "fd": ["2025-01-15", "2025-01-16"],
                "dm": ["2025-03", "2025-03"],
                "fv": [45.2, 45.5],
                "da": ["2025-01-10", "2025-01-15"],
            }
        )
        fc = VintagedForecast.from_long_dataframe(
            df,
            observation_date="fd",
            target_period="dm",
            value_col="fv",
            data_vintage="da",
        )
        assert fc.n_rows == 2
        assert fc.product_type == "outright"

    def test_with_product_type(self):
        df = pd.DataFrame(
            {
                "fd": ["2025-01-15"],
                "dm": ["2025-03"],
                "fv": [2.5],
                "da": ["2025-01-10"],
            }
        )
        fc = VintagedForecast.from_long_dataframe(
            df,
            observation_date="fd",
            target_period="dm",
            value_col="fv",
            data_vintage="da",
            product_type="spread",
        )
        assert fc.product_type == "spread"

    def test_with_vintage_lag(self):
        df = pd.DataFrame(
            {
                "fd": ["2025-01-15"],
                "dm": ["2025-03"],
                "fv": [5.0],
            }
        )
        fc = VintagedForecast.from_long_dataframe(
            df,
            observation_date="fd",
            target_period="dm",
            value_col="fv",
            data_vintage_lag=5,
        )
        assert fc.n_rows == 1

    def test_missing_column_raises(self):
        df = pd.DataFrame(
            {
                "fd": ["2025-01-15"],
                "dm": ["2025-03"],
                "da": ["2025-01-10"],
                # value_col 'fv' is absent
            }
        )
        with pytest.raises(ConfigurationError):
            VintagedForecast.from_long_dataframe(
                df,
                observation_date="fd",
                target_period="dm",
                value_col="fv",
                data_vintage="da",
            )


class TestFromLongDataframeForwardCurve:
    def test_basic_usage(self):
        df = pd.DataFrame(
            {
                "obs_date": ["2025-01-15", "2025-01-15"],
                "delivery": ["2025-03", "2025-04"],
                "px": [75.50, 76.25],
            }
        )
        curve = ForwardCurve.from_long_dataframe(
            df,
            observation_date="obs_date",
            target_period="delivery",
            value_col="px",
        )
        assert curve.n_rows == 2
        assert curve.product_type == "outright"

    def test_with_product_type(self):
        df = pd.DataFrame(
            {
                "obs_date": ["2025-01-15"],
                "delivery": ["2025-03"],
                "px": [1.5],
            }
        )
        curve = ForwardCurve.from_long_dataframe(
            df,
            observation_date="obs_date",
            target_period="delivery",
            value_col="px",
            product_type="margin",
        )
        assert curve.product_type == "margin"

    def test_missing_column_raises(self):
        df = pd.DataFrame(
            {
                "obs_date": ["2025-01-15"],
                "delivery": ["2025-03"],
                # 'px' absent
            }
        )
        with pytest.raises(ConfigurationError):
            ForwardCurve.from_long_dataframe(
                df,
                observation_date="obs_date",
                target_period="delivery",
                value_col="px",
            )


# ===========================================================================
# Issue #17 — constructor signature harmonisation (backward-compatible)
# ===========================================================================


class TestConstructorSignatureBackwardCompatibility:
    """Existing positional and keyword call patterns must still work."""

    def test_vintaged_forecast_init_data_only(self):
        """VintagedForecast(data=df) still works."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [5.0],
            }
        )
        fc = VintagedForecast(data=df)
        assert fc.n_rows == 1

    def test_vintaged_forecast_init_validate_kwarg(self):
        """VintagedForecast(data, validate=False) backward-compat."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [5.0],
            }
        )
        fc = VintagedForecast(df, validate=False)
        assert fc.n_rows == 1

    def test_forward_curve_init_positional(self):
        """ForwardCurve(data, obs_col, tgt_col, val_col) positional call."""
        df = _make_fwd_df()
        curve = ForwardCurve(df, "observation_date", "target_period", "price")
        assert curve.n_rows == 2

    def test_forward_curve_init_keyword_cols(self):
        """ForwardCurve with keyword col args still works."""
        df = _make_fwd_df()
        curve = ForwardCurve(
            data=df,
            observation_date_col="observation_date",
            target_period_col="target_period",
            value_col="price",
        )
        assert curve.n_rows == 2

    def test_settlements_init_no_product_type(self):
        """Settlements(data) positional call (no product_type) still works."""
        internal = pd.DataFrame({"settlement_period": ["2025-01"], "value": [5.0]})
        s = Settlements(internal)
        assert s.n_rows == 1
        assert s.product_type == "outright"

    def test_from_dataframe_old_call_pattern_vintaged_forecast(self):
        """All-keyword from_dataframe with explicit col names."""
        df = pd.DataFrame(
            {
                "fdate": ["2025-01-15"],
                "dmon": ["2025-03"],
                "fval": [45.2],
                "dv": ["2025-01-10"],
            }
        )
        fc = VintagedForecast.from_dataframe(
            df,
            observation_date="fdate",
            target_period="dmon",
            value_col="fval",
            data_vintage="dv",
        )
        assert fc.n_rows == 1

    def test_from_dataframe_old_call_pattern_forward_curve(self):
        """ForwardCurve.from_dataframe with explicit keyword-only col names."""
        df = _make_fwd_df()
        curve = ForwardCurve.from_dataframe(
            df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="price",
        )
        assert curve.n_rows == 2


# ===========================================================================
# Issue #18 — value_col naming consistency
# ===========================================================================


class TestValueColNamingConsistency:
    """value_col parameter must be consistent; old names must still work."""

    def test_vintaged_forecast_value_col_accepted(self):
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "fair_value": [45.2],
            }
        )
        fc = VintagedForecast.from_dataframe(df, value_col="fair_value")
        assert fc.values.iloc[0] == pytest.approx(45.2)

    def test_forward_curve_value_col_accepted(self):
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "target_period": ["2025-03"],
                "my_price": [75.50],
            }
        )
        curve = ForwardCurve.from_dataframe(
            df,
            observation_date="observation_date",
            target_period="target_period",
            value_col="my_price",
        )
        assert curve.values.iloc[0] == pytest.approx(75.50)

    def test_settlements_value_col_accepted(self):
        df = pd.DataFrame({"month": ["2025-01"], "settle_px": [42.5]})
        s = Settlements.from_dataframe(df, settlement_period="month", value_col="settle_px")
        assert s.get_settlement("2025-01") == pytest.approx(42.5)

    def test_vintaged_forecast_internal_column_is_value(self):
        """Internal storage always uses 'value' regardless of input col name."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "fair_value": [45.2],
            }
        )
        fc = VintagedForecast.from_dataframe(df, value_col="fair_value")
        assert "value" in fc._data.columns

    def test_forward_curve_missing_value_col_raises(self):
        """Missing value_col raises ConfigurationError."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "target_period": ["2025-03"],
                "price": [75.50],
            }
        )
        with pytest.raises(ConfigurationError):
            ForwardCurve.from_dataframe(
                df,
                observation_date="observation_date",
                target_period="target_period",
                value_col="missing_col",  # does not exist
            )
