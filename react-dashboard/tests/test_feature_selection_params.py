"""Parameter metadata of the Feature Selection catalogue.

``GET /steps`` describes every parameter from the step's own signature and
docstring: a one-line description and, for a string parameter whose values the
step states, the list of those values. Real ``py_recipes`` introspection.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import feature_selection as fs_route  # noqa: E402
from py_recipes import Recipe  # noqa: E402
from services import feature_selection_service as svc  # noqa: E402


@pytest.fixture(scope="module")
def steps():
    app = FastAPI()
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    response = TestClient(app).get("/api/feature-selection/steps")
    assert response.status_code == 200, response.text
    return {row["step"]: row for row in response.json()}


def _param(steps, step, name):
    return next(p for p in steps[step]["params"] if p["name"] == name)


def test_choices_come_from_a_literal_annotation(steps):
    assert _param(steps, "step_select_stepwise", "direction")["choices"] == [
        "forward",
        "backward",
        "both",
    ]
    assert _param(steps, "step_select_stepwise", "criterion")["choices"] == ["aic", "bic"]
    assert _param(steps, "step_pvalue", "model_type")["choices"] == ["auto", "linear", "logistic"]


def test_choices_come_from_the_values_the_docstring_quotes(steps):
    assert _param(steps, "step_select_corr", "method")["choices"] == [
        "multicollinearity",
        "outcome",
    ]
    assert _param(steps, "step_select_corr", "corr_method")["choices"] == [
        "pearson",
        "spearman",
        "kendall",
        "spearman_ts",
    ]
    assert _param(steps, "step_vif", "method")["choices"] == ["standard", "ts"]
    assert _param(steps, "step_select_lasso", "cv_type")["choices"] == ["timeseries", "kfold"]


def test_a_value_of_another_parameter_is_not_a_choice(steps):
    # The docstring of drop_policy mentions method='multicollinearity'.
    assert _param(steps, "step_select_corr", "drop_policy")["choices"] == [
        "lower_corr",
        "higher_index",
    ]


def test_an_open_ended_list_and_a_free_string_have_no_choices(steps):
    # "('rmse', 'mae', 'r_squared', etc.)" is not a closed set.
    assert _param(steps, "step_select_genetic_algorithm", "metric")["choices"] is None
    assert _param(steps, "step_sir", "prefix")["choices"] is None
    assert _param(steps, "step_sir", "prefix")["choices"] is None


def test_every_choice_list_holds_the_default_and_only_strings(steps):
    seen = 0
    for row in steps.values():
        for p in row["params"]:
            if p["choices"] is None:
                continue
            seen += 1
            # A number parameter's choices are the named text values it also takes.
            assert p["kind"] in ("str", "int", "float"), (row["step"], p["name"])
            minimum = 2 if p["kind"] == "str" else 1
            assert len(p["choices"]) >= minimum
            assert len(set(p["choices"])) == len(p["choices"])
            assert all(isinstance(c, str) and c for c in p["choices"])
            if not p["required"]:
                assert p["default"] in p["choices"], (row["step"], p["name"])
    assert seen >= 40


def test_descriptions_are_one_line_of_the_docstring(steps):
    assert _param(steps, "step_vif", "threshold")["description"].startswith("VIF threshold")
    # numpy-style docstring: the text under "name : type" is the description.
    assert _param(steps, "step_select_ts_stability", "cv_folds")["description"] == (
        "Number of rolling CV folds (default 5)."
    )
    for row in steps.values():
        for p in row["params"]:
            text = p["description"]
            if text is None:
                continue
            assert text == text.strip() and text
            assert "\n" not in text and "``" not in text
            assert len(text) <= 240
            # The line is taken from the step's docstring, not written here.
            if p["kind"] in ("int", "float", "bool", "str", "list", "other"):
                doc = " ".join((inspect.getdoc(getattr(Recipe, row["step"])) or "").split())
                assert text.rstrip("….")[:40].replace("``", "") in doc.replace("``", "")


def test_most_parameters_are_described(steps):
    params = [p for row in steps.values() for p in row["params"]]
    described = [p for p in params if p["description"]]
    assert len(described) / len(params) > 0.8


def test_docstring_parser_reads_both_layouts():
    google = """Summary.

    Args:
        alpha: First line
            continues here. Second sentence.
        beta (int): Uses 'x' or 'y'.

    Returns:
        Self
    """
    assert svc._docstring_params(google) == {
        "alpha": "First line continues here. Second sentence.",
        "beta": "Uses 'x' or 'y'.",
    }
    numpy_style = """Summary.

    Parameters
    ----------
    gamma : str
        ``'a'`` (default) or ``'b'``.
    delta : int
        Count.

    Returns
    -------
    Recipe
    """
    parsed = svc._docstring_params(numpy_style)
    assert parsed == {"gamma": "``'a'`` (default) or ``'b'``.", "delta": "Count."}
    assert svc._docstring_choices(parsed["gamma"], "a") == ["a", "b"]
    assert svc._docstring_choices(parsed["gamma"], "c") is None
    assert svc._one_line(google.split("alpha:")[1].split("beta")[0]) == "First line continues here."
