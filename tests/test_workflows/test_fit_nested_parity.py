"""One fit_nested owner, with the public defaults left in place.

ModelSpec, Workflow, and WorkflowSet delegate to
``py_workflows.nested_fit.fit_nested``. ModelSpec does that through importlib
so a static import of py_workflows never appears in py_parsnip.
"""

import ast
import importlib
import inspect
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_parsnip.model_spec import ModelSpec
from py_recipes import Recipe
from py_workflows import Workflow
from py_workflows.nested_fit import fit_nested as owner_fit_nested
from py_workflowsets import WorkflowSet

# ``import py_workflows.workflow`` binds the workflow() factory, not the module.
workflow_mod = importlib.import_module("py_workflows.workflow")
workflowset_mod = importlib.import_module("py_workflowsets.workflowset")

_ROOT = Path(__file__).resolve().parents[2]


def _panel(n_per_group=40, groups=("A", "B")):
    rng = np.random.default_rng(0)
    frames = []
    for shift, group in enumerate(groups):
        x = np.arange(n_per_group, dtype=float)
        frames.append(
            pd.DataFrame(
                {
                    "group": group,
                    "x": x,
                    "y": (1.5 + shift) * x + rng.normal(0, 0.01, n_per_group),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _defs_named_fit_nested(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "fit_nested":
            found.append(node)
    return found


def test_single_implementation_and_thin_delegates():
    owner_defs = _defs_named_fit_nested(_ROOT / "py_workflows/nested_fit.py")
    assert len(owner_defs) == 1
    assert len(owner_defs[0].body) > 5

    delegates = {
        "py_parsnip/spec.py": "importlib",
        "py_workflows/workflow_spec.py": "_fit_nested_owner",
        "py_workflowsets/workflow_set.py": "_fit_nested_owner",
    }
    for rel, marker in delegates.items():
        nodes = _defs_named_fit_nested(_ROOT / rel)
        assert len(nodes) == 1, rel
        body = nodes[0].body
        # Docstring plus a short return. The implementation stays in the owner.
        assert len(body) <= 4, rel
        source = ast.get_source_segment(Path(_ROOT / rel).read_text(encoding="utf-8"), nodes[0])
        assert marker in source


def test_model_spec_does_not_statically_import_workflows():
    """ModelSpec's module and the split siblings stay free of py_workflows imports.

    ``fit_nested`` reaches the owner through importlib. A static import would
    point layer 2 at layer 4.
    """
    relatives = (
        "py_parsnip/model_spec.py",
        "py_parsnip/spec.py",
        "py_parsnip/fit.py",
        "py_parsnip/conformal.py",
        "py_parsnip/explain.py",
        "py_parsnip/optional_methods.py",
    )
    found = []
    for rel in relatives:
        tree = ast.parse((_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "py_workflows":
                        found.append(f"{rel}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] == "py_workflows":
                    found.append(f"{rel}:{node.module}")
    assert found == []


def test_public_defaults_unchanged():
    workflow_sig = inspect.signature(Workflow.fit_nested)
    assert workflow_sig.parameters["per_group_prep"].default is True
    assert workflow_sig.parameters["allow_pooled_fallback"].default is False
    assert workflow_sig.parameters["min_group_size"].default == 30
    assert workflow_sig.parameters["n_jobs"].default is None
    assert workflow_sig.parameters["verbose"].default is False

    set_sig = inspect.signature(WorkflowSet.fit_nested)
    assert set_sig.parameters["per_group_prep"].default is True
    assert set_sig.parameters["allow_pooled_fallback"].default is False
    assert set_sig.parameters["min_group_size"].default == 30
    assert set_sig.parameters["verbose"].default is False
    assert set_sig.parameters["show_progress"].default is False
    assert set_sig.parameters["suppress_warnings"].default is False
    assert set_sig.parameters["n_jobs"].default is None

    spec_sig = inspect.signature(ModelSpec.fit_nested)
    assert list(spec_sig.parameters) == [
        "self",
        "data",
        "formula",
        "group_col",
        "original_training_data",
        "date_col",
    ]
    assert spec_sig.parameters["original_training_data"].default is None
    assert spec_sig.parameters["date_col"].default is None

    owner_sig = inspect.signature(owner_fit_nested)
    assert "per_group_prep" not in owner_sig.parameters


def test_delegates_bind_the_same_owner():
    assert workflow_mod._fit_nested_owner is owner_fit_nested
    assert workflowset_mod._fit_nested_owner is owner_fit_nested


def test_three_entry_points_fit_the_same_groups():
    data = _panel()
    spec_fit = linear_reg().fit_nested(data, "y ~ x", group_col="group")
    workflow = Workflow().add_formula("y ~ x").add_model(linear_reg())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        workflow_fit = workflow.fit_nested(data, group_col="group")
        set_fit = WorkflowSet.from_workflows([workflow], ids=["only"]).fit_nested(
            data, group_col="group"
        )

    assert set(spec_fit.group_fits) == {"A", "B"}
    assert set(workflow_fit.group_fits) == {"A", "B"}
    nested = set_fit.results[0]["nested_fit"]
    assert set(nested.group_fits) == {"A", "B"}

    spec_pred = spec_fit.predict(data)[".pred"].to_numpy()
    workflow_pred = workflow_fit.predict(data)[".pred"].to_numpy()
    set_pred = nested.predict(data)[".pred"].to_numpy()
    assert spec_pred == pytest.approx(workflow_pred, abs=1e-6)
    assert workflow_pred == pytest.approx(set_pred, abs=1e-6)


def test_skip_leak_warning_text_unchanged():
    rng = np.random.default_rng(1)
    frames = []
    for group, n, loc in (("BIG", 80, 5.0), ("SMALL", 8, -3.0)):
        frames.append(
            pd.DataFrame(
                {
                    "group": group,
                    "x": rng.normal(loc, 1.0, n),
                    "y": rng.normal(0, 1, n),
                }
            )
        )
    data = pd.concat(frames, ignore_index=True)
    workflow = Workflow().add_recipe(Recipe("y ~ x").step_normalize(["x"])).add_model(linear_reg())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = workflow.fit_nested(data, group_col="group")

    assert "BIG" in fitted.group_fits
    assert "SMALL" not in fitted.group_fits
    messages = [str(item.message) for item in caught]
    assert any(
        "other groups" in message
        and "Skipping" in message
        and "allow_pooled_fallback=False" in message
        for message in messages
    ), messages
