"""Guards for the #209 model expansion that the Space catalog must honour.

``garch_reg``, ``markov_switch_reg``, ``neural_forecast_reg``, ``survival_reg``,
and ``unobs_comp_reg`` are registered in all three dashboard catalogs. The
neural / survival / garch packages stay optional extras and are not pip-installed
on the Space image. ``dynamic_reg`` trend/seasonal factory kwargs must stay
factory params (MCMC knobs stay in ENGINE_EXTRA_ARGS).

These checks parse source with ``ast`` so they run without FastAPI/PyMC.
Runtime coerce + factory wiring is covered when pandas is importable.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXPOSED_MODELS = (
    "garch_reg",
    "markov_switch_reg",
    "neural_forecast_reg",
    "survival_reg",
    "unobs_comp_reg",
)
DYNAMIC_STATE_PARAMS = (
    "trend",
    "damped_trend",
    "seasonal",
    "seasonal_period",
)
DYNAMIC_MCMC_PARAMS = ("draws", "chains", "tune", "target_accept")


def _parse(rel: str) -> ast.AST:
    return ast.parse((REPO / rel).read_text(encoding="utf-8"), filename=rel)


def _binding_value(node: ast.AST, name: str) -> ast.expr | None:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == name:
                return node.value
    if (
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == name
    ):
        return node.value
    return None


def _dict_assign_keys(tree: ast.AST, name: str) -> set[str]:
    keys: set[str] = set()
    for node in ast.walk(tree):
        value = _binding_value(node, name)
        if isinstance(value, ast.Dict):
            for key in value.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    keys.add(key.value)
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == name
                    and isinstance(target.slice, ast.Constant)
                    and isinstance(target.slice.value, str)
                ):
                    keys.add(target.slice.value)
    return keys


def _call_kwarg_list(node: ast.Call, kw: str) -> list[ast.expr]:
    for keyword in node.keywords:
        if keyword.arg == kw and isinstance(keyword.value, ast.List):
            return list(keyword.value.elts)
    return []


def _dynamic_reg_catalog_param_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        value = _binding_value(node, "MODEL_DEFINITIONS")
        if not isinstance(value, ast.Dict):
            continue
        for key, item in zip(value.keys, value.values):
            if not (
                isinstance(key, ast.Constant)
                and key.value == "dynamic_reg"
                and isinstance(item, ast.Call)
            ):
                continue
            for param in _call_kwarg_list(item, "params"):
                if not isinstance(param, ast.Call):
                    continue
                for keyword in param.keywords:
                    if keyword.arg == "name" and isinstance(keyword.value, ast.Constant):
                        names.add(keyword.value.value)
    return names


def test_exposed_models_are_in_executor_factories():
    rel = "react-dashboard/backend/services/workflow_executor.py"
    keys = _dict_assign_keys(_parse(rel), "MODEL_FACTORIES")
    source = (REPO / rel).read_text(encoding="utf-8")
    if not keys and "list_models" in source:
        catalog = json.loads((REPO / "py_core" / "catalog.json").read_text(encoding="utf-8"))
        keys = {row["name"] for row in catalog["models"]}
    missing = [name for name in EXPOSED_MODELS if name not in keys]
    assert missing == [], f"MODEL_FACTORIES is missing {missing}"


def test_exposed_models_are_in_backend_catalog():
    keys = _dict_assign_keys(
        _parse("react-dashboard/backend/api/routes/models.py"),
        "MODEL_DEFINITIONS",
    )
    missing = [name for name in EXPOSED_MODELS if name not in keys]
    assert missing == [], f"MODEL_DEFINITIONS is missing {missing}"


def test_exposed_models_are_in_frontend_catalog():
    src = (REPO / "react-dashboard/frontend/src/data/modelDefinitions.ts").read_text(
        encoding="utf-8"
    )
    missing = [name for name in EXPOSED_MODELS if not re.search(rf"type:\s*['\"]{name}['\"]", src)]
    assert missing == [], f"modelDefinitions.ts is missing {missing}"


def test_dynamic_reg_state_params_are_in_backend_catalog():
    names = _dynamic_reg_catalog_param_names(_parse("react-dashboard/backend/api/routes/models.py"))
    missing = [p for p in DYNAMIC_STATE_PARAMS if p not in names]
    assert missing == [], f"backend dynamic_reg catalog missing factory params: {missing}"
    for mcmc in DYNAMIC_MCMC_PARAMS:
        assert mcmc in names


def test_dynamic_reg_state_params_are_in_frontend_catalog():
    src = (REPO / "react-dashboard/frontend/src/data/modelDefinitions.ts").read_text(
        encoding="utf-8"
    )
    start = src.index("type: 'dynamic_reg'")
    nxt = src.find("\n  {\n    type:", start + 1)
    block = src[start : nxt if nxt != -1 else None]
    missing = [p for p in DYNAMIC_STATE_PARAMS if f"name: '{p}'" not in block]
    assert missing == [], f"frontend dynamic_reg catalog missing factory params: {missing}"


def test_dynamic_reg_mcmc_knobs_only_in_engine_extra_args():
    extras = _dict_assign_keys(
        _parse("react-dashboard/backend/services/catalog_params.py"),
        "ENGINE_EXTRA_ARGS",
    )
    assert "dynamic_reg" in extras

    tree = _parse("react-dashboard/backend/services/catalog_params.py")
    dyn_keys: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        for key, value in zip(node.value.keys, node.value.values):
            if (
                isinstance(key, ast.Constant)
                and key.value == "dynamic_reg"
                and isinstance(value, ast.Set)
            ):
                dyn_keys = {
                    elt.value
                    for elt in value.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                }
    assert dyn_keys == set(DYNAMIC_MCMC_PARAMS), (
        "dynamic_reg ENGINE_EXTRA_ARGS must be MCMC knobs only so trend/seasonal "
        f"reach the factory; got {sorted(dyn_keys)}"
    )
    leaked = [p for p in DYNAMIC_STATE_PARAMS if p in dyn_keys]
    assert leaked == [], f"state params wrongly routed as engine extras: {leaked}"


def test_boost_tree_constraints_are_engine_extra_args():
    tree = _parse("react-dashboard/backend/services/catalog_params.py")
    boost_keys: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        for key, value in zip(node.value.keys, node.value.values):
            if (
                isinstance(key, ast.Constant)
                and key.value == "boost_tree"
                and isinstance(value, ast.Set)
            ):
                boost_keys = {
                    elt.value
                    for elt in value.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                }
    assert {
        "monotone_constraints",
        "interaction_constraints",
        "device",
    } <= boost_keys


def _load_coerce_model_params():
    """Load coerce_model_params without importing the py_parsnip package.

    ``catalog_params.py`` only needs ``linear_reg`` for the recursive_reg
    string-base_model branch. Stubbing it keeps these routing tests
    independent of sklearn/formulaic.
    """
    import logging
    from typing import Any, Dict, List, Optional

    src = (REPO / "react-dashboard/backend/services/catalog_params.py").read_text(encoding="utf-8")
    src = src.replace(
        "from py_parsnip.models.linear_reg import linear_reg\n",
        "linear_reg = None\n",
    )
    ns: dict = {
        "logging": logging,
        "Any": Any,
        "Dict": Dict,
        "List": List,
        "Optional": Optional,
    }
    exec(compile(src, "catalog_params.py", "exec"), ns)
    return ns["coerce_model_params"]


def test_coerce_keeps_dynamic_reg_states_on_the_factory():
    coerce_model_params = _load_coerce_model_params()

    _, params, extra = coerce_model_params(
        "dynamic_reg",
        {
            "trend": True,
            "damped_trend": True,
            "seasonal": True,
            "seasonal_period": 12,
            "prior_level_drift": "half_cauchy(0.2)",
            "draws": 200,
            "chains": 2,
            "tune": 100,
            "target_accept": 0.9,
        },
    )
    assert extra == {"draws": 200, "chains": 2, "tune": 100, "target_accept": 0.9}
    assert params["trend"] is True
    assert params["damped_trend"] is True
    assert params["seasonal"] is True
    assert params["seasonal_period"] == 12
    assert params["prior_level_drift"] == "half_cauchy(0.2)"
    assert "draws" not in params


def test_coerce_routes_boost_tree_constraints_to_set_args():
    coerce_model_params = _load_coerce_model_params()

    _, params, extra = coerce_model_params(
        "boost_tree",
        {
            "trees": 80,
            "monotone_constraints": '{"x1": 1}',
            "interaction_constraints": '[["x1"], ["x2"]]',
            "device": "cpu",
        },
    )
    assert params["trees"] == 80
    assert "monotone_constraints" not in params
    assert extra["monotone_constraints"] == '{"x1": 1}'
    assert extra["interaction_constraints"] == '[["x1"], ["x2"]]'
    assert extra["device"] == "cpu"
