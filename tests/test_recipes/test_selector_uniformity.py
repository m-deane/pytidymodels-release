"""Column arguments accept the same selector callables as a column list.

Slow model-fitting selectors are skipped. A selector that raises ``not
iterable`` while the list form prepares is a failure. When both forms
prepare, they must bake the same columns.
"""

import inspect

import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.recipe import Recipe
from py_recipes.selectors import one_of

_COLUMN_PARAMS = {
    "columns",
    "cols",
    "treatment_cols",
    "instrument_cols",
    "value_columns",
}

# These fit models, bootstrap, or import optional extras. The gaps that
# previously rejected callables (domain constraints, grouped selection,
# DoWhy treatment, IV instruments) stay in the run.
_SKIP_PARTS = (
    "boruta",
    "shap",
    "genetic",
    "umap",
    "mice",
    "knockoff",
    "hsic",
    "rfe",
    "vip",
    "pca",
    "ica",
    "tsfresh",
    "sage",
    "powershap",
    "knn",
    "impute_bag",
    "pls",
    "kpca",
    "nmf",
    "sparse",
    "permutation",
    "lofo",
    "stability",
    "block_permutation",
    "fold_aware",
    "consensus",
    "ensemble",
    "screening",
    "monotonic",
    "granger",
    "pcmci",
    "varlingam",
    "transfer_entropy",
    "causal_impact",
    "ccm",
    "ci_tests",
    "ges",
    "dynotears",
    "cointegration",
    "stepwise",
    "elastic",
    "lasso",
    "ridge",
    "sgl",
    "mrmr",
    "probe",
    "univariate",
    "two_stage",
    "aggregator",
    "corr_cluster",
    "smart_corr",
    "filter_anova",
    "filter_chisq",
    "filter_rf",
    "filter_roc",
    "filter_mutual",
    "pvalue",
    "vif",
    "lincomb",
    "sir",
    "eix",
    "safe",
    "splitwise",
    "h_stat",
    "best_lag",
    "regime",
    "autocorr",
)

_FILL = {
    "outcome": "y",
    "num_comp": 1,
    "degree": 2,
    "lags": [1],
    "leads": [1],
    "statistics": ["mean"],
    "stats": ["mean"],
    "period": 4,
    "frequency": 1,
    "threshold": 0.05,
    "interactions": [("x1", "x2")],
    "terms": [("x1", "x2")],
    "ratios": [("x1", "x2")],
    "transformations": {"extra": lambda frame: frame["x1"] + 1.0},
    "role": "predictor",
    "column": "x1",
    "date_column": "date",
    "group_by": "g",
    "group_col": "g",
    "by": "g",
    "formula": "y ~ x1",
    "target": "y",
    "n_comp": 1,
    "num_terms": 1,
    "neighbors": 1,
    "window": 3,
    "statistic": "mean",
    "method": "mean",
    "id_column": "g",
    "treatment": "x1",
    "instrument": "z1",
    "treatment_col": "x1",
    "outcome_col": "y",
    "other_label": "other",
    "lower": 0.0,
    "upper": 1.0,
}


def _frame():
    dates = pd.date_range("2020-01-01", periods=24, freq="D")
    return pd.DataFrame(
        {
            "x1": [float(i) for i in range(24)],
            "x2": [float(i % 5) + 0.5 for i in range(24)],
            "y": [float(i % 2) for i in range(24)],
            "color": ["red", "blue"] * 12,
            "g": ["a", "a", "b", "b"] * 6,
            "date": dates,
            "z1": [float((i * 3) % 7) for i in range(24)],
        }
    )


def _column_steps():
    names = []
    for name in sorted(dir(Recipe)):
        if not name.startswith("step_"):
            continue
        method = getattr(Recipe, name)
        if not callable(method):
            continue
        try:
            params = inspect.signature(method).parameters
        except (TypeError, ValueError):
            continue
        if any(param in _COLUMN_PARAMS for param in params):
            names.append(name)
    return names


def _skipped(name):
    return any(part in name for part in _SKIP_PARTS)


def _call(name, columns):
    data = _frame()
    built = recipe(data, "y ~ .")
    method = getattr(built, name)
    signature = inspect.signature(method)
    kwargs = {}
    for param_name, param in signature.parameters.items():
        if param_name in _COLUMN_PARAMS:
            kwargs[param_name] = columns
            continue
        if param.default is not inspect.Parameter.empty:
            continue
        if param_name not in _FILL:
            pytest.skip("{0} requires {1}".format(name, param_name))
        kwargs[param_name] = _FILL[param_name]
    prepared = method(**kwargs).prep(data)
    return tuple(prepared.bake(data).columns)


@pytest.mark.parametrize("step_name", _column_steps())
def test_column_argument_accepts_selector(step_name):
    if _skipped(step_name):
        pytest.skip("slow or optional selector")
    try:
        listed = _call(step_name, ["x1"])
    except Exception as listed_exc:
        listed = listed_exc
    try:
        selected = _call(step_name, one_of("x1"))
    except Exception as selected_exc:
        selected = selected_exc

    listed_text = str(listed)
    selected_text = str(selected)
    if "not iterable" in selected_text and "not iterable" not in listed_text:
        pytest.fail("{0} rejected a selector: {1}".format(step_name, selected_text))
    if isinstance(listed, tuple) and isinstance(selected, tuple):
        assert selected == listed
    elif isinstance(listed, tuple) and not isinstance(selected, tuple):
        pytest.fail("{0} list prepared but selector raised: {1}".format(step_name, selected_text))
