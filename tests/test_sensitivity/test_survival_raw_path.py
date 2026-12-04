"""survival_reg is raw-path but not time series (A4-06 regression guard).

pdp, ice and ale reach survival_reg through the raw perturb path. Narrowing
``is_time_series_fit`` must not move them onto the baked matrix, which a
``predict_raw`` engine cannot score.
"""

import sys
import types
import warnings

import pytest

pytest.importorskip("lifelines")

from lifelines.datasets import load_rossi

import py_parsnip  # noqa: F401  (registers engines)
from py_parsnip import survival_reg
from py_sensitivity.ts_utils import is_raw_path_fit, is_time_series_fit

_RAW_METHODS = ["pdp", "ice", "ale"]


@pytest.fixture(scope="module")
def rossi():
    return load_rossi()


@pytest.fixture(scope="module")
def surv_fit(rossi):
    return survival_reg().fit(rossi, "Surv(week, arrest) ~ fin + age + prio")


def test_predicates_on_real_survival_fit(surv_fit):
    assert is_time_series_fit(surv_fit) is False
    assert is_raw_path_fit(surv_fit) is True


@pytest.mark.parametrize("perturb", [None, "raw"])
@pytest.mark.parametrize("method", _RAW_METHODS)
def test_pdp_ice_ale_run_raw_on_survival(surv_fit, rossi, method, perturb):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        res = surv_fit.sensitivity(method=method, data=rossi, target="week", perturb=perturb)
    assert res.perturb == "raw"
    assert set(res.scores["feature"]) == {"fin", "age", "prio"}
    assert len(res.scores) == 3


def test_shap_refuses_survival_reg(surv_fit, rossi, monkeypatch):
    # ShapEngine.explain() imports shap before the raw-path guard; a stub
    # module lets the guard run without the optional dependency.
    monkeypatch.setitem(sys.modules, "shap", types.ModuleType("shap"))
    from py_interpret.shap_engine import ShapEngine

    with pytest.raises(NotImplementedError, match="survival_reg"):
        ShapEngine.explain(surv_fit, rossi.head(20))
