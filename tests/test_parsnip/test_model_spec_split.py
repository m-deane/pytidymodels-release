"""Public import path for the model_spec split.

Item 8b moves ModelSpec, ModelFit, and the conformal / optional bridges into
sibling modules. Callers keep importing from ``py_parsnip`` and
``py_parsnip.model_spec``.
"""

import inspect
import pickle

from py_parsnip import ModelFit, ModelSpec, NestedModelFit
from py_parsnip import model_spec as public
from py_parsnip.conformal import model_fit_conformal_predict, nested_conformal_predict
from py_parsnip.explain import model_fit_explain, nested_explain
from py_parsnip.optional_methods import model_fit_save_mlflow, model_fit_sensitivity


def test_public_classes_stay_on_model_spec_module():
    assert public.ModelSpec is ModelSpec
    assert public.ModelFit is ModelFit
    assert public.NestedModelFit is NestedModelFit
    assert ModelSpec.__module__ == "py_parsnip.model_spec"
    assert ModelFit.__module__ == "py_parsnip.model_spec"
    assert NestedModelFit.__module__ == "py_parsnip.model_spec"


def test_resolution_helper_stays_importable_from_model_spec():
    assert hasattr(public, "_resolve_spec_for_fit")
    assert hasattr(public, "_derive_fit_time_context")
    assert callable(public._resolve_spec_for_fit)


def test_pickle_round_trip_uses_public_module():
    spec = ModelSpec(model_type="linear_reg", engine="sklearn", mode="regression")
    restored = pickle.loads(pickle.dumps(spec))
    assert type(restored) is ModelSpec
    assert restored == spec


def test_public_methods_delegate_to_sibling_modules():
    assert "model_fit_conformal_predict" in inspect.getsource(ModelFit.conformal_predict)
    assert "nested_conformal_predict" in inspect.getsource(NestedModelFit.conformal_predict)
    assert "model_fit_explain" in inspect.getsource(ModelFit.explain)
    assert "nested_explain" in inspect.getsource(NestedModelFit.explain)
    assert "model_fit_sensitivity" in inspect.getsource(ModelFit.sensitivity)
    assert "model_fit_save_mlflow" in inspect.getsource(ModelFit.save_mlflow)
    assert inspect.getmodule(model_fit_conformal_predict).__name__ == "py_parsnip.conformal"
    assert inspect.getmodule(nested_conformal_predict).__name__ == "py_parsnip.conformal"
    assert inspect.getmodule(model_fit_explain).__name__ == "py_parsnip.explain"
    assert inspect.getmodule(nested_explain).__name__ == "py_parsnip.explain"
    assert inspect.getmodule(model_fit_sensitivity).__name__ == "py_parsnip.optional_methods"
    assert inspect.getmodule(model_fit_save_mlflow).__name__ == "py_parsnip.optional_methods"
