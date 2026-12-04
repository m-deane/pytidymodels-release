"""Large tree fits use every core unless an outer worker pool is already running."""

import numpy as np
import pandas as pd
import pytest
import sklearn.ensemble as ensemble

from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.utils.inner_parallel import (
    LARGE_FIT_MIN_ROWS,
    outer_parallel_scope,
    resolve_ensemble_n_jobs,
)
from py_workflows import workflow
from py_recipes import recipe


class _Forest:
    """Stand-in that records constructor kwargs and satisfies the fit path."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.n_estimators = kwargs.get("n_estimators", 1)

    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]
        self.feature_importances_ = np.ones(X.shape[1]) / X.shape[1]
        return self

    def predict(self, X):
        return np.zeros(len(X))


def _frame(n):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 4))
    return pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "x3": x[:, 3], "y": x[:, 0]})


def _fit(n, monkeypatch, **spec_kwargs):
    captured = {}

    class Capturing(_Forest):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            captured.update(kwargs)

    monkeypatch.setattr(ensemble, "RandomForestRegressor", Capturing)
    spec = rand_forest(trees=5, engine="sklearn")
    if spec_kwargs:
        spec = spec.set_inner_n_jobs(spec_kwargs["inner_n_jobs"])
    rec = recipe("y ~ .", _frame(n)).step_normalize()
    workflow().add_recipe(rec).add_model(spec).fit(_frame(n))
    return captured


def test_small_forest_keeps_single_thread_default(monkeypatch):
    captured = _fit(200, monkeypatch)
    assert "n_jobs" not in captured


def test_large_forest_uses_all_cores(monkeypatch):
    captured = _fit(LARGE_FIT_MIN_ROWS, monkeypatch)
    assert captured["n_jobs"] == -1


def test_explicit_inner_n_jobs_wins_on_large_fit(monkeypatch):
    captured = _fit(LARGE_FIT_MIN_ROWS, monkeypatch, inner_n_jobs=3)
    assert captured["n_jobs"] == 3


def test_outer_worker_stays_single_threaded(monkeypatch):
    captured = {}

    class Capturing(_Forest):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            captured.update(kwargs)

    monkeypatch.setattr(ensemble, "RandomForestRegressor", Capturing)
    spec = rand_forest(trees=5, engine="sklearn")
    rec = recipe("y ~ .", _frame(LARGE_FIT_MIN_ROWS)).step_normalize()
    with outer_parallel_scope():
        workflow().add_recipe(rec).add_model(spec).fit(_frame(LARGE_FIT_MIN_ROWS))
    assert captured["n_jobs"] == 1


def test_parallel_predict_matches_single_thread_within_tolerance():
    rng = np.random.default_rng(1)
    n = LARGE_FIT_MIN_ROWS
    x = rng.normal(size=(n, 6))
    df = pd.DataFrame({f"x{i}": x[:, i] for i in range(6)})
    df["y"] = x[:, :3].sum(axis=1)
    single = (
        workflow()
        .add_formula("y ~ .")
        .add_model(rand_forest(trees=8, engine="sklearn").set_inner_n_jobs(1))
        .fit(df)
    )
    auto = workflow().add_formula("y ~ .").add_model(rand_forest(trees=8, engine="sklearn")).fit(df)
    pred_single = single.predict(df)[".pred"].to_numpy()
    pred_auto = auto.predict(df)[".pred"].to_numpy()
    np.testing.assert_allclose(pred_auto, pred_single, rtol=0, atol=1e-8)


def test_resolve_ensemble_n_jobs_matrix():
    assert resolve_ensemble_n_jobs(None, 10) is None
    assert resolve_ensemble_n_jobs(None, LARGE_FIT_MIN_ROWS) == -1
    assert resolve_ensemble_n_jobs(2, LARGE_FIT_MIN_ROWS) == 2
    with outer_parallel_scope():
        assert resolve_ensemble_n_jobs(None, LARGE_FIT_MIN_ROWS) == 1
        assert resolve_ensemble_n_jobs(4, 10) == 4


def test_threshold_is_two_thousand_rows():
    # Measured crossover: both the 4-core cloud host and the 8-core Apple M1
    # ran a 2,000-row forest faster on every core (see inner_parallel.py).
    assert LARGE_FIT_MIN_ROWS == 2000
    assert resolve_ensemble_n_jobs(None, 1999) is None
    assert resolve_ensemble_n_jobs(None, 2000) == -1


def test_mid_size_forest_now_uses_all_cores(monkeypatch):
    captured = _fit(5000, monkeypatch)
    assert captured["n_jobs"] == -1


def test_just_below_threshold_keeps_single_thread_default(monkeypatch):
    captured = _fit(LARGE_FIT_MIN_ROWS - 1, monkeypatch)
    assert "n_jobs" not in captured


def _arima_boost_fit():
    from py_parsnip import arima_boost

    rng = np.random.default_rng(1)
    n = 40
    data = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
            "x1": rng.normal(size=n),
            "y": np.cumsum(rng.normal(size=n)),
        }
    )
    return arima_boost(trees=5).fit(data, "y ~ date + x1")


def test_arima_boost_xgboost_stage_is_single_threaded_inside_an_outer_worker():
    with outer_parallel_scope():
        fitted = _arima_boost_fit()
    assert fitted.fit_data["xgb_model"].get_params()["n_jobs"] == 1


def test_lone_arima_boost_keeps_xgboost_default_threads():
    fitted = _arima_boost_fit()
    assert fitted.fit_data["xgb_model"].get_params()["n_jobs"] is None


# Every hybrid engine's tree stage: the fit_data key that holds the booster and
# the backend's thread parameter (ENGINE_PARALLEL_PARAMS in engine_registry).
_HYBRID_BOOSTERS = [
    ("arima_boost", "hybrid_arima_xgboost", "xgb_model", "n_jobs"),
    ("arima_boost", "hybrid_arima_lightgbm", "booster_model", "num_threads"),
    ("arima_boost", "hybrid_arima_catboost", "booster_model", "thread_count"),
    ("arima_boost", "hybrid_auto_arima_xgboost", "xgb_model", "n_jobs"),
    ("arima_boost", "hybrid_auto_arima_lightgbm", "booster_model", "num_threads"),
    ("arima_boost", "hybrid_auto_arima_catboost", "booster_model", "thread_count"),
    ("prophet_boost", "hybrid_prophet_xgboost", "xgb_model", "n_jobs"),
    ("prophet_boost", "hybrid_prophet_lightgbm", "booster_model", "num_threads"),
    ("prophet_boost", "hybrid_prophet_catboost", "booster_model", "thread_count"),
    ("ets_boost", "hybrid_ets_xgboost", "xgb_model", "n_jobs"),
    ("stl_boost", "hybrid_stl_xgboost", "xgb_model", "n_jobs"),
    ("gam_boost", "hybrid_gam_xgboost", "boost_model", "n_jobs"),
    ("lm_boost", "hybrid_lm_xgboost", "boost_model", "n_jobs"),
    ("lm_boost", "hybrid_lm_lightgbm", "boost_model", "num_threads"),
    ("lm_boost", "hybrid_lm_catboost", "boost_model", "thread_count"),
]


def _hybrid_threads(model_type, engine, attr, param, inner_n_jobs=None):
    import py_parsnip

    pytest.importorskip(engine.rsplit("_", 1)[-1])
    if model_type == "prophet_boost":
        pytest.importorskip("prophet")
    rng = np.random.default_rng(2)
    n = 48
    data = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
            "x1": rng.normal(size=n),
            "y": 10 + np.cumsum(rng.normal(size=n)) + np.sin(np.arange(n) * 2 * np.pi / 12),
        }
    )
    kwargs = {"trees": 5}
    if model_type == "stl_boost":
        kwargs["season_period"] = 12
    spec = getattr(py_parsnip, model_type)(**kwargs).set_engine(engine)
    if inner_n_jobs is not None:
        spec = spec.set_inner_n_jobs(inner_n_jobs)
    formula = "y ~ x1" if model_type in ("gam_boost", "lm_boost") else "y ~ date + x1"
    fitted = spec.fit(data, formula)
    return fitted.fit_data[attr].get_params().get(param)


@pytest.mark.parametrize("model_type,engine,attr,param", _HYBRID_BOOSTERS)
def test_hybrid_booster_is_single_threaded_inside_an_outer_worker(model_type, engine, attr, param):
    with outer_parallel_scope():
        assert _hybrid_threads(model_type, engine, attr, param) == 1


@pytest.mark.parametrize("model_type,engine,attr,param", _HYBRID_BOOSTERS)
def test_lone_hybrid_booster_keeps_its_library_default_threads(model_type, engine, attr, param):
    assert _hybrid_threads(model_type, engine, attr, param) is None


@pytest.mark.parametrize("model_type,engine,attr,param", _HYBRID_BOOSTERS)
def test_hybrid_booster_takes_an_explicit_inner_n_jobs(model_type, engine, attr, param):
    assert _hybrid_threads(model_type, engine, attr, param, inner_n_jobs=2) == 2
