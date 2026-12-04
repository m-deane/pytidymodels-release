"""DASH-EXEC-GOD slice 3: catalog coercion lives in catalog_params.py.

``workflow_executor.py`` re-exports ``coerce_model_params``,
``ENGINE_EXTRA_ARGS``, ``CAUSAL_MODEL_TYPES``,
``EXECUTOR_HANDLED_MODEL_PARAMS``, and ``_parse_int_list`` so
``from services.workflow_executor import coerce_model_params`` and
catalog-parity / residuals imports stay valid.

``MODEL_FACTORIES`` stays on the executor. ``catalog_params`` must not
import it at module level (circular-import risk). The recursive_reg
branch lazy-imports the table.

End-to-end catalog round-trips stay in ``test_catalog_parity.py`` and
``test_causal_treatment_plumbing.py``. These tests lock the extracted
helpers themselves.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services import catalog_params as cat_mod  # noqa: E402
from services.catalog_params import (  # noqa: E402
    CAUSAL_MODEL_TYPES as CAUSAL_MODEL_TYPES_MOD,
    ENGINE_EXTRA_ARGS as ENGINE_EXTRA_ARGS_MOD,
    EXECUTOR_HANDLED_MODEL_PARAMS as EXECUTOR_HANDLED_MODEL_PARAMS_MOD,
    _parse_int_list as _parse_int_list_mod,
    coerce_model_params as coerce_model_params_mod,
)
from services.workflow_executor import (  # noqa: E402
    CAUSAL_MODEL_TYPES,
    ENGINE_EXTRA_ARGS,
    EXECUTOR_HANDLED_MODEL_PARAMS,
    MODEL_FACTORIES,
    _parse_int_list,
    coerce_model_params,
)

CATALOG_PARAMS_SRC = (
    Path(__file__).parent.parent / "backend" / "services" / "catalog_params.py"
).read_text()


# --------------------------------------------------------------------------- #
# DASH-EXEC-GOD slice 3: helpers live in catalog_params.py, re-exported
# --------------------------------------------------------------------------- #
class TestCatalogParamsModuleReexport:
    def test_coerce_helper_is_same_object(self):
        assert coerce_model_params is coerce_model_params_mod

    def test_engine_extra_args_is_same_object(self):
        assert ENGINE_EXTRA_ARGS is ENGINE_EXTRA_ARGS_MOD

    def test_causal_types_is_same_object(self):
        assert CAUSAL_MODEL_TYPES is CAUSAL_MODEL_TYPES_MOD

    def test_executor_handled_params_is_same_object(self):
        assert EXECUTOR_HANDLED_MODEL_PARAMS is EXECUTOR_HANDLED_MODEL_PARAMS_MOD

    def test_parse_int_list_is_same_object(self):
        assert _parse_int_list is _parse_int_list_mod

    def test_activation_signal_remains_on_executor_module(self):
        import services.workflow_executor as executor_mod

        assert hasattr(executor_mod, "coerce_model_params")
        assert hasattr(executor_mod, "ENGINE_EXTRA_ARGS")
        assert hasattr(executor_mod, "CAUSAL_MODEL_TYPES")
        assert hasattr(executor_mod, "EXECUTOR_HANDLED_MODEL_PARAMS")
        assert hasattr(executor_mod, "_parse_int_list")
        assert executor_mod.coerce_model_params is coerce_model_params_mod

    def test_model_factories_stays_on_executor(self):
        import services.workflow_executor as executor_mod

        assert hasattr(executor_mod, "MODEL_FACTORIES")
        assert not hasattr(cat_mod, "MODEL_FACTORIES")
        assert MODEL_FACTORIES is executor_mod.MODEL_FACTORIES


def test_no_module_level_executor_import():
    """Lock the circular-import avoidance: catalog_params may lazy-import
    MODEL_FACTORIES inside a function, never at module level."""
    tree = ast.parse(CATALOG_PARAMS_SRC)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and "workflow_executor" in node.module:
            pytest.fail(
                "module-level import of workflow_executor from catalog_params "
                "would cycle (executor imports catalog_params)"
            )
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "workflow_executor" in alias.name:
                    pytest.fail(
                        "module-level import of workflow_executor from "
                        "catalog_params would cycle"
                    )


# --------------------------------------------------------------------------- #
# _parse_int_list
# --------------------------------------------------------------------------- #
class TestParseIntList:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            (None, None),
            (12, [12]),
            ("12", [12]),
            ("12,24", [12, 24]),
            ("[12, 24]", [12, 24]),
            ([12, 24], [12, 24]),
            ((7, 14), [7, 14]),
            ("12.0, 24", [12, 24]),
        ],
    )
    def test_coercion(self, raw, expected):
        assert _parse_int_list(raw) == expected


# --------------------------------------------------------------------------- #
# coerce_model_params — catalog name remaps / strips / extras
# --------------------------------------------------------------------------- #
class TestCoerceModelParams:
    def test_strips_treatment_col(self):
        coerced, params, extra = coerce_model_params(
            "slearner_reg", {"treatment_col": "W", "engine": "sklearn"}
        )
        assert coerced == "slearner_reg"
        assert "treatment_col" not in params
        assert "treatment_col" not in extra
        assert params.get("engine") == "sklearn"

    def test_strips_quantile_mode_params(self):
        _, params, extra = coerce_model_params(
            "boost_tree",
            {"trees": 20, "mode": "quantile regression", "quantile_levels": "0.1,0.5,0.9"},
        )
        assert params == {"trees": 20}
        assert extra == {}

    def test_quantiles_csv_to_floats(self):
        _, params, _ = coerce_model_params("boost_tree", {"quantiles": "0.1,0.5,0.9"})
        assert params["quantiles"] == [0.1, 0.5, 0.9]

    def test_quantiles_invalid_dropped(self):
        _, params, _ = coerce_model_params("boost_tree", {"quantiles": "not-a-quantile"})
        assert "quantiles" not in params

    def test_sarimax_redirects_to_arima(self):
        coerced, params, extra = coerce_model_params("sarimax_reg", {"engine": "pmdarima"})
        assert coerced == "arima_reg"
        assert params["engine"] == "pmdarima"
        assert extra == {}

    def test_exp_smoothing_none_and_smooth_drop(self):
        _, params, _ = coerce_model_params(
            "exp_smoothing",
            {
                "trend": "none",
                "season": "additive",
                "season_period": 12,
                "smooth_level": 0.2,
            },
        )
        assert params["trend"] is None
        assert params["season"] == "additive"
        assert params["seasonal_period"] == 12
        assert "season_period" not in params
        assert "smooth_level" not in params

    def test_ets_boost_seasonal_remap_and_extra_args(self):
        _, params, extra = coerce_model_params(
            "ets_boost",
            {
                "seasonal": "additive",
                "seasonal_period": 12,
                "damping": True,
                "mtry": 3,
            },
        )
        assert "seasonal" not in params
        assert "seasonal_period" not in params
        assert extra.get("season") == "additive"
        assert extra.get("season_period") == 12
        assert extra.get("damping") is True
        assert params.get("mtry") == 3
        assert "season" not in params
        assert "season_period" not in params
        assert "damping" not in params

    def test_gam_boost_n_splines_remap(self):
        _, params, extra = coerce_model_params(
            "gam_boost", {"n_splines": 8, "select_features": True}
        )
        assert "n_splines" not in params
        assert "select_features" not in params
        assert extra["adjust_deg_free"] == 8
        assert extra["select_splines"] is True

    def test_stl_boost_seasonal_period_alias(self):
        _, params, _ = coerce_model_params("stl_boost", {"seasonal_period": 7})
        assert params["season_period"] == 7
        assert "seasonal_period" not in params

    def test_tbats_periods_to_both_keys(self):
        _, params, extra = coerce_model_params("tbats_reg", {"seasonal_period": "12,24"})
        assert params["seasonal_period"] == [12, 24]
        assert extra["seasonal_periods"] == [12, 24]

    def test_theta_drops_unsupported_theta(self):
        _, params, _ = coerce_model_params("theta_reg", {"theta": 2, "seasonal_period": 12})
        assert "theta" not in params
        assert params["seasonal_period"] == 12

    def test_prophet_boost_drops_stop_iter(self):
        _, params, _ = coerce_model_params("prophet_boost", {"stop_iter": 10})
        assert "stop_iter" not in params

    def test_naive_bayes_var_smoothing_alias(self):
        _, params, _ = coerce_model_params("naive_bayes", {"var_smoothing": 1e-9})
        assert params["smoothness"] == 1e-9
        assert "var_smoothing" not in params

    def test_panel_reg_random_effects_and_slope_var(self):
        _, params, extra = coerce_model_params(
            "panel_reg", {"random_effects": "none", "slope_var": 0.5}
        )
        assert params["random_effects"] is None
        assert extra["slope_var"] == 0.5
        assert "slope_var" not in params

        _, params_true, _ = coerce_model_params("panel_reg", {"random_effects": True})
        assert params_true["random_effects"] == "intercept"

        _, params_false, _ = coerce_model_params("panel_reg", {"random_effects": False})
        assert params_false["random_effects"] is None

    def test_dynamic_reg_mcmc_knobs_are_extra_args(self):
        _, params, extra = coerce_model_params(
            "dynamic_reg",
            {"draws": 200, "chains": 2, "tune": 100, "target_accept": 0.9},
        )
        assert extra == {"draws": 200, "chains": 2, "tune": 100, "target_accept": 0.9}
        assert params == {}

    def test_recursive_reg_defaults_base_model_to_linear_reg(self):
        _, params, _ = coerce_model_params("recursive_reg", {})
        assert params["base_model"].model_type == "linear_reg"

    def test_recursive_reg_resolves_string_base_model(self):
        _, params, _ = coerce_model_params("recursive_reg", {"base_model": "decision_tree"})
        assert params["base_model"].model_type == "decision_tree"

    def test_passthrough_unknown_params_stay_in_factory_params(self):
        _, params, extra = coerce_model_params("linear_reg", {"penalty": 0.1, "engine": "lm"})
        assert extra == {}
        assert params["penalty"] == 0.1
        assert params["engine"] == "lm"


def test_helpers_are_defined_on_catalog_params_module():
    """Lock the sibling-module home so a later slice cannot silently
    inline these helpers back into workflow_executor.py."""
    assert cat_mod.coerce_model_params.__module__ == "services.catalog_params"
    assert cat_mod._parse_int_list.__module__ == "services.catalog_params"
