"""PFI: formula-path factor roll-up and the classification default metric (accuracy).

Independent reference: ``sklearn.inspection.permutation_importance`` on a
``Pipeline(OneHotEncoder -> LinearRegression / LogisticRegression)``, which permutes
the RAW factor column before encoding.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from py_parsnip import linear_reg, logistic_reg
from py_recipes import recipe
from py_sensitivity.engines._common import adapted_score
from py_workflows import workflow

warnings.filterwarnings("ignore")

LEVEL_EFFECT = {"a": 0.0, "b": 3.0, "c": -3.0}


@pytest.fixture(scope="module")
def reg_df():
    rng = np.random.default_rng(0)
    n = 300
    g = rng.choice(list("abc"), n)
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    y = 2 * x0 + 0.5 * x1 + np.array([LEVEL_EFFECT[v] for v in g]) + rng.normal(size=n) * 0.3
    return pd.DataFrame({"y": y, "x0": x0, "x1": x1, "g": g})


def _sk_reference(df, estimator, scoring, target="y", n_repeats=200):
    pre = ColumnTransformer(
        [("g", OneHotEncoder(sparse_output=False), ["g"])], remainder="passthrough"
    )
    cols = ["x0", "x1", "g"]
    pipe = Pipeline([("pre", pre), ("m", estimator)]).fit(df[cols], df[target])
    res = permutation_importance(
        pipe, df[cols], df[target], n_repeats=n_repeats, random_state=0, scoring=scoring
    )
    return dict(zip(cols, res.importances_mean))


@pytest.fixture(scope="module")
def formula_fit(reg_df):
    return (
        workflow()
        .add_formula("y ~ x0 + x1 + g")
        .add_model(linear_reg().set_engine("sklearn"))
        .fit(reg_df)
    )


class TestFormulaPathFactorRollup:
    def test_formula_factor_is_one_row(self, formula_fit, reg_df):
        scores = formula_fit.sensitivity(method="pfi", data=reg_df, n_repeats=200).scores
        assert set(scores["feature"]) == {"x0", "x1", "g"}
        ours = dict(zip(scores["feature"], scores["importance"]))
        ref = _sk_reference(reg_df, LinearRegression(), "r2")
        assert ours["g"] == pytest.approx(ref["g"], rel=0.15, abs=0.01)
        assert ours["g"] > ours["x0"] > ours["x1"]

    def test_variables_accepts_factor_name(self, formula_fit, reg_df):
        scores = formula_fit.sensitivity(method="pfi", data=reg_df, variables=["g"]).scores
        assert list(scores["feature"]) == ["g"]

    def test_factor_row_lists_encoded_columns(self, formula_fit, reg_df):
        scores = formula_fit.sensitivity(method="pfi", data=reg_df).scores
        baked = scores.loc[scores["feature"] == "g", "baked_feature"].iloc[0].split(",")
        assert baked and all(c.startswith("g[") for c in baked)

    def test_bindings_collapse_encoded_columns(self, formula_fit):
        from py_sensitivity.preprocess import PreprocessBridge

        bridge = PreprocessBridge(formula_fit)
        assert "g" in bridge._compute_bindings()
        assert not any(k.startswith("g[") for k in bridge._compute_bindings())

    def test_numeric_only_formula_unchanged(self, reg_df):
        d = reg_df[["y", "x0", "x1"]]
        fit = (
            workflow()
            .add_formula("y ~ x0 + x1")
            .add_model(linear_reg().set_engine("sklearn"))
            .fit(d)
        )
        assert set(fit.sensitivity(method="pfi", data=d).scores["feature"]) == {"x0", "x1"}

    def test_prefix_collision_does_not_swallow_numeric_column(self):
        """A numeric column named ``g[...``-free but sharing a prefix is not a factor level."""
        rng = np.random.default_rng(4)
        n = 200
        d = pd.DataFrame(
            {
                "g2": rng.normal(size=n),
                "g": rng.choice(list("ab"), n),
                "x": rng.normal(size=n),
            }
        )
        d["y"] = d["g2"] * 2 + (d["g"] == "b") * 3 + rng.normal(size=n) * 0.1
        fit = (
            workflow()
            .add_formula("y ~ g2 + g + x")
            .add_model(linear_reg().set_engine("sklearn"))
            .fit(d)
        )
        feats = set(fit.sensitivity(method="pfi", data=d).scores["feature"])
        assert feats == {"g2", "g", "x"}


class TestClassificationDefaultMetric:
    @pytest.fixture(scope="class")
    def clf(self):
        rng = np.random.default_rng(1)
        n = 400
        x0 = rng.normal(size=n)
        x1 = rng.normal(size=n)
        g = rng.choice(list("abc"), n)
        p = 1 / (1 + np.exp(-(2.5 * x0 + 2.0 * (g == "b"))))
        y = np.where(rng.uniform(size=n) < p, "yes", "no")
        df = pd.DataFrame({"y": pd.Categorical(y), "x0": x0, "x1": x1, "g": g})
        rec = recipe("y ~ x0 + x1 + g", df).step_dummy(["g"])
        fit = workflow().add_recipe(rec).add_model(logistic_reg().set_engine("sklearn")).fit(df)
        return fit, df

    def test_default_metric_is_accuracy(self, clf):
        fit, df = clf
        scores = fit.sensitivity(method="pfi", data=df, n_repeats=100).scores
        ours = dict(zip(scores["feature"], scores["importance"]))
        assert set(ours) == {"x0", "x1", "g"}
        ref = _sk_reference(df.assign(y=df["y"].astype(str)), LogisticRegression(), "accuracy")
        for name in ours:
            assert ours[name] == pytest.approx(ref[name], abs=0.02), name
        assert ours["x0"] > ours["x1"]

    def test_raw_perturbation_defaults_to_accuracy(self, clf):
        fit, df = clf
        scores = fit.sensitivity(method="pfi", data=df, perturb="raw", n_repeats=30).scores
        ours = dict(zip(scores["feature"], scores["importance"]))
        assert set(ours) == {"x0", "x1", "g"}
        assert np.all(np.isfinite(list(ours.values())))
        assert ours["x0"] > ours["x1"]

    def test_numeric_outcome_still_r2(self, reg_df, formula_fit):
        scores = formula_fit.sensitivity(
            method="pfi", data=reg_df, perturb="raw", n_repeats=5
        ).scores
        assert np.isfinite(scores["importance"]).all()


class TestAdaptedScore:
    def test_classifier_scored_by_accuracy(self):
        rng = np.random.default_rng(2)
        X = pd.DataFrame({"a": rng.normal(size=100)})
        y = pd.Series(np.where(X["a"] > 0, "p", "n"))
        est = LogisticRegression().fit(X, y)
        assert adapted_score(est, X, y) == pytest.approx(float((est.predict(X) == y).mean()))

    def test_regressor_scored_by_r2(self):
        rng = np.random.default_rng(3)
        X = pd.DataFrame({"a": rng.normal(size=100)})
        y = pd.Series(2 * X["a"] + rng.normal(size=100) * 0.1)
        est = LinearRegression().fit(X, y)
        assert adapted_score(est, X, y) == pytest.approx(est.score(X, y))
