"""TreeExplainer construction must follow the installed shap signature.

Regression: shap>=0.48 removed ``TreeExplainer(approximate=...)``. Passing
``approximate=False`` raises ``TypeError``. Older shap still has the argument,
and exact tree SHAP requires it to be False.
"""

import inspect

from py_interpret.shap_engine import tree_explainer_kwargs


def _param(kind):
    return inspect.Parameter("unused", kind=kind)


def test_omits_approximate_when_signature_lacks_it():
    params = {
        "self": _param(inspect.Parameter.POSITIONAL_OR_KEYWORD),
        "model": _param(inspect.Parameter.POSITIONAL_OR_KEYWORD),
        "data": _param(inspect.Parameter.POSITIONAL_OR_KEYWORD),
        "feature_perturbation": _param(inspect.Parameter.POSITIONAL_OR_KEYWORD),
    }
    requested = {
        "data": [[0.0]],
        "feature_perturbation": "interventional",
        "approximate": False,
    }
    out = tree_explainer_kwargs(params, requested)
    assert "approximate" not in out
    assert out["feature_perturbation"] == "interventional"
    assert out["data"] == [[0.0]]


def test_forces_approximate_false_when_parameter_exists():
    params = {
        "self": _param(inspect.Parameter.POSITIONAL_OR_KEYWORD),
        "model": _param(inspect.Parameter.POSITIONAL_OR_KEYWORD),
        "approximate": inspect.Parameter(
            "approximate",
            kind=inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=True,
        ),
    }
    out = tree_explainer_kwargs(params, {"feature_perturbation": "tree_path_dependent"})
    assert out["approximate"] is False
    assert out["feature_perturbation"] == "tree_path_dependent"


def test_omits_approximate_when_default_is_deprecation_sentinel():
    """shap 0.47/0.48 default this argument to a non-bool sentinel."""
    params = {
        "model": _param(inspect.Parameter.POSITIONAL_OR_KEYWORD),
        "approximate": inspect.Parameter(
            "approximate",
            kind=inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=object(),
        ),
    }
    out = tree_explainer_kwargs(params, {"data": [[0.0]], "approximate": False})
    assert "approximate" not in out
    assert out["data"] == [[0.0]]


def test_var_keyword_still_requests_exact_tree_shap():
    params = {
        "model": _param(inspect.Parameter.POSITIONAL_OR_KEYWORD),
        "kwargs": _param(inspect.Parameter.VAR_KEYWORD),
    }
    out = tree_explainer_kwargs(params, {})
    assert out["approximate"] is False
