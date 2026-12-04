"""Object parameters of the Feature Selection page.

Steps that take an estimator, a CV splitter or other selection steps get them
from a fixed allowlist the server builds real objects from. Every test here
runs the real ``py_recipes`` step on real numbers; nothing is mocked. Steps
whose optional package is not installed are checked to be reported as not
runnable, and are run only where the package is present.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from api.routes import feature_selection as fs_route  # noqa: E402
from config import settings  # noqa: E402
from services import feature_selection_objects as objects  # noqa: E402
from services import feature_selection_service as svc  # noqa: E402

FILE_ID = "fs_objects_fixture"
OUTCOME = "y"
GROUP = "region"
CANDIDATES = ["x1", "x2", "x3", "noise_1", "noise_2", "x4_collinear"]

#: Small search, so the genetic algorithm finishes in a moment.
SMALL_GA = {"generations": 4, "population_size": 8, "random_state": 1}

#: step -> (parameters sent, optional packages the step imports).
OBJECT_STEPS = {
    "step_select_shap": ({}, ("shap",)),
    "step_select_permutation": ({"n_repeats": 3, "cv_folds": 3}, ()),
    "step_select_sage": ({}, ("sage",)),
    "step_safe": ({}, ("ruptures", "kneed")),
    "step_safe_v2": ({}, ("ruptures",)),
    "step_eix": ({}, ()),
    "step_select_genetic_algorithm": (SMALL_GA, ()),
    "step_select_ts_cv": ({}, ()),
    "step_select_ts_stability": ({}, ()),
    "step_select_genetic_rl": (
        {"ga_step": {"step": "step_select_genetic_algorithm", "params": SMALL_GA}},
        ("torch",),
    ),
    "step_select_two_stage": ({}, ()),
    "step_select_aggregator": ({}, ()),
    "step_select_grouped": ({}, ()),
}


def _installed(packages) -> bool:
    return all(importlib.util.find_spec(name) is not None for name in packages)


RUNNABLE_HERE = [step for step, (_, packages) in OBJECT_STEPS.items() if _installed(packages)]
NOT_RUNNABLE_HERE = [step for step in OBJECT_STEPS if step not in RUNNABLE_HERE]


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(20261115)
    n = 240
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="D"),
            GROUP: np.where(np.arange(n) % 2 == 0, "north", "south"),
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "noise_1": rng.normal(size=n),
            "noise_2": rng.normal(size=n),
            "x4_collinear": x1 + rng.normal(0.0, 0.05, size=n),
            OUTCOME: 2.0 * x1 - 1.5 * x2 + 0.8 * x3 + rng.normal(0.0, 0.5, size=n),
        }
    )


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    upload_dir = tmp_path_factory.mktemp("uploads")
    previous = settings.UPLOAD_DIR
    settings.UPLOAD_DIR = upload_dir
    data_routes._data_cache[FILE_ID] = _frame()
    app = FastAPI()
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    try:
        yield TestClient(app)
    finally:
        data_routes._data_cache.pop(FILE_ID, None)
        settings.UPLOAD_DIR = previous


def _run(client, methods, **extra):
    body = {
        "file_id": FILE_ID,
        "outcome": OUTCOME,
        "date_column": "date",
        "group_column": GROUP,
        "methods": methods,
        "n_jobs": 4,
    }
    body.update(extra)
    return client.post("/api/feature-selection/run", json=body)


@pytest.fixture(scope="module")
def steps(client):
    response = client.get("/api/feature-selection/steps")
    assert response.status_code == 200, response.text
    return {row["step"]: row for row in response.json()}


@pytest.fixture(scope="module")
def default_run(client):
    """Every object step that can run here, in one request, with its defaults."""
    methods = [{"step": step, "params": OBJECT_STEPS[step][0]} for step in RUNNABLE_HERE]
    response = _run(client, methods)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["candidate_columns"] == CANDIDATES
    return {result["step"]: result for result in payload["results"]}


# ---------------------------------------------------------------------------
# GET /steps
# ---------------------------------------------------------------------------


def test_object_parameters_are_typed_kinds_with_allowlisted_options(steps):
    kinds = {
        (step, p["name"]): p
        for step in OBJECT_STEPS
        for p in steps[step]["params"]
        if p["kind"] in ("estimator", "cv", "step", "steps")
    }
    assert {key: p["kind"] for key, p in kinds.items()} == {
        ("step_select_shap", "model"): "estimator",
        ("step_select_permutation", "model"): "estimator",
        ("step_select_sage", "estimator"): "estimator",
        ("step_safe", "surrogate_model"): "estimator",
        ("step_safe_v2", "surrogate_model"): "estimator",
        ("step_eix", "tree_model"): "estimator",
        ("step_select_genetic_algorithm", "model"): "estimator",
        ("step_select_ts_cv", "cv"): "cv",
        ("step_select_ts_stability", "base_step"): "step",
        ("step_select_genetic_rl", "ga_step"): "step",
        ("step_select_two_stage", "first"): "step",
        ("step_select_two_stage", "second"): "step",
        ("step_select_aggregator", "steps"): "steps",
        ("step_select_grouped", "global_step"): "step",
    }
    for (step, name), p in kinds.items():
        assert p["required"] is False, (step, name)
        assert p["default"] is not None, (step, name)
        assert p["description"], (step, name)
        ids = [option["id"] for option in p["options"]]
        assert ids and len(ids) == len(set(ids)), (step, name)
        # The default names an entry the parameter offers.
        if p["kind"] == "estimator":
            assert p["default"]["estimator"] in ids
        elif p["kind"] == "cv":
            assert p["default"]["splitter"] in ids
        elif p["kind"] == "step":
            assert p["default"]["step"] in ids
        else:
            assert p["default"] and all(entry["step"] in ids for entry in p["default"])


def test_estimator_options_fit_what_each_step_needs(steps):
    def ids(step, name):
        return [
            o["id"] for o in next(p for p in steps[step]["params"] if p["name"] == name)["options"]
        ]

    regressors = ["random_forest", "gradient_boosting", "extra_trees", "linear", "ridge", "lasso"]
    assert ids("step_select_permutation", "model") == regressors
    assert ids("step_safe_v2", "surrogate_model") == regressors
    # step_eix reads the trees of a boosted ensemble.
    assert ids("step_eix", "tree_model") == ["xgboost", "lightgbm"]
    # The genetic algorithm takes a parsnip model specification.
    assert ids("step_select_genetic_algorithm", "model") == [
        "linear_reg",
        "rand_forest",
        "decision_tree",
    ]
    assert ids("step_select_ts_cv", "cv") == ["time_series_split", "k_fold"]
    forest = next(
        o
        for o in next(
            p for p in steps["step_select_permutation"]["params"] if p["name"] == "model"
        )["options"]
        if o["id"] == "random_forest"
    )
    assert [s["name"] for s in forest["params"]] == ["n_estimators", "max_depth", "random_state"]
    assert all(s["kind"] in ("int", "float") for s in forest["params"])


def test_nested_options_are_runnable_selection_steps_and_never_a_wrapper(steps):
    wrappers = set(OBJECT_STEPS)
    for step in ("step_select_ts_stability", "step_select_two_stage", "step_select_aggregator"):
        for p in steps[step]["params"]:
            if p["kind"] not in ("step", "steps"):
                continue
            for option in p["options"]:
                assert steps[option["id"]]["runnable"] is True, (step, option["id"])
                assert option["id"] not in wrappers, (step, option["id"])


def test_the_group_column_parameter_is_filled_from_the_page(steps):
    names = [p["name"] for p in steps["step_select_grouped"]["params"]]
    assert "group_col" not in names and "global_step" in names


@pytest.mark.parametrize("step", RUNNABLE_HERE)
def test_a_step_whose_packages_are_installed_is_runnable(steps, step):
    if step == "step_select_grouped":
        # It reads the page's group column, so the catalogue offers it only once
        # one is chosen: not runnable on its own, runnable with a group column.
        assert steps[step]["runnable"] is False
        assert steps[step]["runnable_with_group_column"] is True
        assert steps[step]["not_runnable_reason"] == (
            "needs a group column: choose one under Column roles"
        )
        return
    assert steps[step]["runnable"] is True, steps[step]["not_runnable_reason"]
    assert steps[step]["not_runnable_reason"] is None
    assert steps[step]["runnable_with_group_column"] is False


@pytest.mark.parametrize("step", NOT_RUNNABLE_HERE)
def test_a_step_whose_package_is_missing_says_which(client, steps, step):
    missing = [name for name in OBJECT_STEPS[step][1] if importlib.util.find_spec(name) is None]
    row = steps[step]
    assert row["runnable"] is False
    for name in missing:
        assert "'{0}'".format(name) in row["not_runnable_reason"]
    assert "not installed" in row["not_runnable_reason"]
    # POST /run agrees with GET /steps: the step is skipped with the same reason.
    response = _run(client, [{"step": step, "params": {}}])
    assert response.status_code == 200, response.text
    result = response.json()["results"][0]
    assert result["status"] == "skipped"
    assert result["error"] == row["not_runnable_reason"]


def test_no_step_is_left_needing_an_object_the_editor_cannot_set(steps):
    blocked = {
        step: row["not_runnable_reason"]
        for step, row in steps.items()
        if not row["runnable"] and "Python object" in (row["not_runnable_reason"] or "")
    }
    assert blocked == {}


# ---------------------------------------------------------------------------
# POST /run with built objects
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step", RUNNABLE_HERE)
def test_each_object_step_runs_with_its_defaults_and_partitions_the_candidates(default_run, step):
    result = default_run[step]
    assert result["status"] == "ok", result["error"]
    assert sorted(result["kept"] + result["dropped"]) == sorted(CANDIDATES)
    assert not set(result["kept"]) & set(result["dropped"])
    assert result["elapsed_seconds"] > 0
    # The code line names the object that was built.
    assert result["code"].startswith("rec.{0}(".format(step))
    assert "{" not in result["code"], result["code"]


def test_the_code_line_shows_the_built_objects(default_run):
    assert "model=RandomForestRegressor(n_estimators=100, max_depth=None, random_state=42)" in (
        default_run["step_select_permutation"]["code"]
    )
    assert "tree_model=XGBRegressor(" in default_run["step_eix"]["code"]
    assert ".fit(X, y)" in default_run["step_eix"]["code"]
    assert "model=linear_reg()" in default_run["step_select_genetic_algorithm"]["code"]
    assert "cv=TimeSeriesSplit(n_splits=5, gap=0)" in default_run["step_select_ts_cv"]["code"]
    assert "base_step=recipe().step_select_corr(" in default_run["step_select_ts_stability"]["code"]
    assert "first=recipe().step_vif(" in default_run["step_select_two_stage"]["code"]
    assert default_run["step_select_aggregator"]["code"].count(".prep(data)") == 3
    assert "group_col='region'" in default_run["step_select_grouped"]["code"]


def test_a_real_selection_comes_back_not_a_pass_through(default_run):
    # The signal columns survive and at least one column is dropped.
    permutation = default_run["step_select_permutation"]
    assert len(permutation["kept"]) == 3 and "x2" in permutation["kept"]
    two_stage = default_run["step_select_two_stage"]
    assert two_stage["dropped"] and "x2" in two_stage["kept"]
    # The first stage (VIF) drops one of the collinear pair.
    assert not {"x1", "x4_collinear"} <= set(two_stage["kept"])
    aggregator = default_run["step_select_aggregator"]
    assert aggregator["dropped"] and {"x2", "x3"} <= set(aggregator["kept"])
    assert aggregator["score_label"] == "votes"
    assert max(aggregator["scores"].values()) == 3


def test_user_chosen_objects_are_used(client):
    methods = [
        {
            "step": "step_select_permutation",
            "params": {
                "model": {"estimator": "ridge", "params": {"alpha": 0.5}},
                "n_repeats": 3,
                "cv_folds": 3,
                "top_n": 2,
            },
        },
        {
            "step": "step_eix",
            "params": {"tree_model": {"estimator": "lightgbm", "params": {"n_estimators": 30}}},
        },
        {
            "step": "step_select_ts_cv",
            "params": {
                "cv": {"splitter": "k_fold", "params": {"n_splits": 3}},
                "importance_method": "f_regression",
                "n_features_to_select": 2,
            },
        },
        {
            "step": "step_select_two_stage",
            "params": {
                "first": {"step": "step_select_corr", "params": {"threshold": 0.8}},
                "second": {"step": "step_filter_rf_importance", "params": {"top_n": 2}},
            },
        },
        {
            "step": "step_select_genetic_algorithm",
            "params": {
                **SMALL_GA,
                "model": {"estimator": "decision_tree", "params": {"tree_depth": 3}},
            },
        },
    ]
    response = _run(client, methods)
    assert response.status_code == 200, response.text
    by_step = {r["step"]: r for r in response.json()["results"]}
    assert all(r["status"] == "ok" for r in by_step.values()), {
        s: r["error"] for s, r in by_step.items()
    }
    assert "model=Ridge(alpha=0.5)" in by_step["step_select_permutation"]["code"]
    assert len(by_step["step_select_permutation"]["kept"]) == 2
    assert "LGBMRegressor(n_estimators=30," in by_step["step_eix"]["code"]
    assert "cv=KFold(n_splits=3)" in by_step["step_select_ts_cv"]["code"]
    assert len(by_step["step_select_ts_cv"]["kept"]) == 2
    two_stage = by_step["step_select_two_stage"]
    assert len(two_stage["kept"]) == 2
    # The first stage drops one of the collinear pair, so both cannot survive.
    assert not {"x1", "x4_collinear"} <= set(two_stage["kept"])
    assert "decision_tree(tree_depth=3)" in by_step["step_select_genetic_algorithm"]["code"]


def test_grouped_selection_needs_the_page_group_column(client):
    response = _run(client, [{"step": "step_select_grouped", "params": {}}], group_column=None)
    assert response.status_code == 200, response.text
    result = response.json()["results"][0]
    assert result["status"] == "skipped"
    assert "group column" in result["error"]


# ---------------------------------------------------------------------------
# The built objects are the types the steps need
# ---------------------------------------------------------------------------


def _build(step, params=None):
    frame = _frame()[CANDIDATES + [OUTCOME, GROUP]]
    resolved = svc._resolve_object_params(step, dict(params or {}))
    kwargs, _ = svc._build_object_kwargs(step, resolved, frame, CANDIDATES, OUTCOME, GROUP)
    return kwargs


def test_built_estimators_are_real_sklearn_and_boosted_models():
    from sklearn.base import RegressorMixin
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted
    from xgboost import XGBRegressor

    model = _build("step_select_permutation")["model"]
    assert type(model) is RandomForestRegressor and isinstance(model, RegressorMixin)
    assert model.n_estimators == 100 and model.random_state == 42
    # The step clones and fits it, so it arrives unfitted.
    with pytest.raises(NotFittedError):
        check_is_fitted(model)

    surrogate = _build("step_safe_v2")["surrogate_model"]
    assert type(surrogate) is GradientBoostingRegressor
    with pytest.raises(NotFittedError):
        check_is_fitted(surrogate)

    # step_eix reads a fitted tree ensemble trained on the candidate columns.
    tree_model = _build("step_eix")["tree_model"]
    assert type(tree_model) is XGBRegressor
    assert list(tree_model.get_booster().feature_names) == CANDIDATES
    assert tree_model.n_features_in_ == len(CANDIDATES)

    # step_select_sage needs a fitted estimator.
    fitted = _build("step_select_sage")["estimator"]
    check_is_fitted(fitted)
    assert fitted.n_features_in_ == len(CANDIDATES)

    chosen = _build(
        "step_select_permutation",
        {"model": {"estimator": "extra_trees", "params": {"n_estimators": 7, "max_depth": 4}}},
    )["model"]
    assert type(chosen).__name__ == "ExtraTreesRegressor"
    assert (chosen.n_estimators, chosen.max_depth) == (7, 4)


def test_built_model_spec_and_splitters():
    from py_parsnip.spec import ModelSpec
    from sklearn.model_selection import KFold, TimeSeriesSplit

    spec = _build("step_select_genetic_algorithm")["model"]
    assert isinstance(spec, ModelSpec) and spec.model_type == "linear_reg"
    forest = _build(
        "step_select_genetic_algorithm", {"model": {"estimator": "rand_forest", "params": {}}}
    )["model"]
    assert isinstance(forest, ModelSpec)
    assert (forest.model_type, forest.mode) == ("rand_forest", "regression")

    cv = _build("step_select_ts_cv")["cv"]
    assert type(cv) is TimeSeriesSplit and cv.n_splits == 5 and cv.gap == 0
    folds = _build("step_select_ts_cv", {"cv": {"splitter": "k_fold", "params": {"n_splits": 4}}})[
        "cv"
    ]
    assert type(folds) is KFold and folds.n_splits == 4 and folds.shuffle is False
    assert len(list(folds.split(np.zeros((40, 2))))) == 4


def test_built_nested_steps_are_real_step_instances():
    from py_recipes.steps.feature_selection import StepSelectCorr

    base = _build("step_select_ts_stability")["base_step"]
    assert isinstance(base, StepSelectCorr)
    assert (base.outcome, base.method, base.threshold) == (OUTCOME, "outcome", 0.3)
    prepared_base = base.prep(_frame()[CANDIDATES + [OUTCOME]], training=True)
    assert set(prepared_base.bake(_frame()[CANDIDATES + [OUTCOME]]).columns) <= set(
        CANDIDATES + [OUTCOME]
    )

    stages = _build("step_select_two_stage")
    assert type(stages["first"]).__name__ == "StepVif"
    assert type(stages["second"]).__name__ == "StepSelectLasso"

    # The aggregator needs prepared steps: each already holds its selection.
    prepared = _build("step_select_aggregator")["steps"]
    assert [type(s).__name__ for s in prepared] == [
        "StepSelectLasso",
        "StepFilterRfImportance",
        "StepPvalue",
    ]
    for step in prepared:
        selected = step._selected_features
        assert selected and set(selected) <= set(CANDIDATES)

    ga = _build("step_select_genetic_rl", {"ga_step": {"step": "step_select_genetic_algorithm"}})
    assert type(ga["ga_step"]).__name__ == "StepSelectGeneticAlgorithm"
    assert ga["ga_step"].model.model_type == "linear_reg"


# ---------------------------------------------------------------------------
# The allowlist cannot be bypassed
# ---------------------------------------------------------------------------

REFUSED = [
    # A class, module or callable path instead of an allowlisted id.
    ("step_select_permutation", {"model": {"estimator": "sklearn.svm.SVR", "params": {}}}),
    ("step_select_permutation", {"model": {"estimator": "os.system", "params": {}}}),
    ("step_select_permutation", {"model": {"estimator": "__import__('os')", "params": {}}}),
    ("step_select_permutation", {"model": "RandomForestRegressor()"}),
    ("step_select_permutation", {"model": {"estimator": ["random_forest"], "params": {}}}),
    # An id of another family: a splitter or a model spec is not a regressor.
    ("step_select_permutation", {"model": {"estimator": "k_fold", "params": {}}}),
    ("step_select_permutation", {"model": {"estimator": "linear_reg", "params": {}}}),
    ("step_eix", {"tree_model": {"estimator": "random_forest", "params": {}}}),
    ("step_select_genetic_algorithm", {"model": {"estimator": "random_forest", "params": {}}}),
    ("step_select_ts_cv", {"cv": {"splitter": "sklearn.model_selection.ShuffleSplit"}}),
    ("step_select_ts_cv", {"cv": {"estimator": "random_forest", "params": {}}}),
    # Fields and settings the entry does not declare.
    (
        "step_select_permutation",
        {"model": {"estimator": "random_forest", "module": "os", "params": {}}},
    ),
    ("step_select_permutation", {"model": {"estimator": "random_forest", "params": {"n_jobs": 8}}}),
    (
        "step_select_permutation",
        {"model": {"estimator": "random_forest", "params": {"criterion": "os.system"}}},
    ),
    ("step_select_permutation", {"model": {"estimator": "ridge", "params": {"alpha": -1}}}),
    (
        "step_select_permutation",
        {"model": {"estimator": "random_forest", "params": {"n_estimators": "100"}}},
    ),
    (
        "step_select_permutation",
        {"model": {"estimator": "random_forest", "params": {"n_estimators": 0}}},
    ),
    (
        "step_select_permutation",
        {"model": {"estimator": "random_forest", "params": {"n_estimators": 2.5}}},
    ),
    (
        "step_select_permutation",
        {"model": {"estimator": "random_forest", "params": {"n_estimators": True}}},
    ),
    ("step_select_ts_cv", {"cv": {"splitter": "k_fold", "params": {"n_splits": 1}}}),
    ("step_select_ts_cv", {"cv": {"splitter": "k_fold", "params": {"shuffle": True}}}),
    # Nested steps: only allowlisted selection steps, with their own parameters.
    ("step_select_two_stage", {"first": {"step": "step_select_two_stage", "params": {}}}),
    ("step_select_two_stage", {"first": {"step": "step_normalize", "params": {}}}),
    ("step_select_two_stage", {"first": {"step": "__class__", "params": {}}}),
    ("step_select_two_stage", {"first": "StepVif(threshold=5)"}),
    ("step_select_two_stage", {"first": {"step": "step_vif", "params": {"__class__": 1}}}),
    ("step_select_two_stage", {"first": {"step": "step_vif", "params": {"outcome": "x1"}}}),
    ("step_select_two_stage", {"first": {"step": "step_vif", "module": "os", "params": {}}}),
    ("step_select_ts_stability", {"base_step": {"step": "step_select_aggregator", "params": {}}}),
    ("step_select_genetic_rl", {"ga_step": {"step": "step_vif", "params": {}}}),
    ("step_select_aggregator", {"steps": []}),
    ("step_select_aggregator", {"steps": {"step": "step_vif", "params": {}}}),
    ("step_select_aggregator", {"steps": [{"step": "step_select_corr", "params": {}}]}),
    (
        "step_select_aggregator",
        {"steps": [{"step": "step_vif", "params": {}}] * (objects.MAX_NESTED_STEPS + 1)},
    ),
    # An estimator inside a nested step is held to the same allowlist.
    (
        "step_select_genetic_rl",
        {
            "ga_step": {
                "step": "step_select_genetic_algorithm",
                "params": {"model": {"estimator": "subprocess.Popen", "params": {}}},
            }
        },
    ),
]


@pytest.mark.parametrize("step,params", REFUSED, ids=[str(i) for i in range(len(REFUSED))])
def test_a_value_outside_the_allowlist_is_refused_before_anything_runs(
    client, monkeypatch, step, params
):
    started = []
    monkeypatch.setattr(svc, "_run_task", lambda *args, **kwargs: started.append(args))
    response = _run(client, [{"step": step, "params": params}])
    assert response.status_code == 422, response.text
    assert isinstance(response.json()["detail"], str) and response.json()["detail"]
    assert started == []
    assert svc._RUN_SLOTS.acquire(blocking=False)
    svc._RUN_SLOTS.release()


def test_one_bad_method_refuses_the_whole_request(client):
    methods = [
        {"step": "step_select_variance_threshold", "params": {}},
        {"step": "step_select_permutation", "params": {"model": {"estimator": "eval"}}},
    ]
    response = _run(client, methods)
    assert response.status_code == 422, response.text
    assert "'eval' is not an allowed choice" in response.json()["detail"]


def test_the_catalogue_holds_only_the_modules_named_in_the_source():
    """Every entry builds an object of a known class; ids are plain words."""
    expected = {
        "random_forest": "RandomForestRegressor",
        "gradient_boosting": "GradientBoostingRegressor",
        "extra_trees": "ExtraTreesRegressor",
        "linear": "LinearRegression",
        "ridge": "Ridge",
        "lasso": "Lasso",
        "xgboost": "XGBRegressor",
        "lightgbm": "LGBMRegressor",
        "linear_reg": "ModelSpec",
        "rand_forest": "ModelSpec",
        "decision_tree": "ModelSpec",
        "time_series_split": "TimeSeriesSplit",
        "k_fold": "KFold",
    }
    built = {}
    for entries in objects.FAMILIES.values():
        for entry in entries:
            assert entry.id.isidentifier()
            built[entry.id] = type(entry.build(entry.resolve({}))).__name__
    assert built == expected
