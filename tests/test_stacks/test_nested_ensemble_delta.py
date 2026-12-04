"""NestedEnsemble keep_submodels / group_weights / select_models / calibrate /
pred_int / refit, BlendedStack.calibrate and the unknown meta-learner grid
parameter guard (batch-2 delta port).

All members are real ``Workflow.fit_nested`` / ``fit`` results on a seeded
panel; expected values come from independent numpy least squares.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_stacks import stacks
from py_stacks.stacks import NestedEnsemble, _conformal_abs_quantile
from py_workflows import workflow

warnings.filterwarnings("ignore", message="No frequency information")

GROUPS = ("A", "B")


def _panel(seed=7, n=70):
    rng = np.random.default_rng(seed)
    frames = []
    for g in GROUPS:
        x1 = rng.normal(0, 1, n)
        x2 = rng.normal(0, 1, n)
        signal = 3.0 * x1 if g == "A" else 3.0 * x2
        y = 10 + signal + rng.normal(0, 0.5, n)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2022-01-01", periods=n, freq="D"),
                    "g": g,
                    "x1": x1,
                    "x2": x2,
                    "y": y,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _ols_predict(train, test, cols):
    X = np.column_stack([np.ones(len(train))] + [train[c].to_numpy() for c in cols])
    beta, *_ = np.linalg.lstsq(X, train["y"].to_numpy(), rcond=None)
    Xt = np.column_stack([np.ones(len(test))] + [test[c].to_numpy() for c in cols])
    return Xt @ beta


def _ref(train, test, g, cols):
    return _ols_predict(train[train.g == g], test[test.g == g], cols)


def _ref_q(resid, alpha):
    """Main's definition: k-th smallest |r|, k = ceil((n + 1)(1 - alpha))."""
    a = np.sort(np.abs(resid))
    k = int(np.ceil((len(a) + 1) * (1 - alpha)))
    return float(a[min(k, len(a)) - 1])


@pytest.fixture(scope="module")
def data():
    return _panel()


@pytest.fixture(scope="module")
def split(data):
    train = data.groupby("g").head(50).reset_index(drop=True)
    test = data.groupby("g").tail(20).reset_index(drop=True)
    return train, test


def _nested(formula, train):
    return workflow().add_formula(formula).add_model(linear_reg()).fit_nested(train, group_col="g")


@pytest.fixture(scope="module")
def members(split):
    train, _ = split
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {"m_x1": _nested("y ~ x1", train), "m_x2": _nested("y ~ x2", train)}


class TestKeepSubmodels:
    def test_member_columns_and_mean(self, members, split):
        train, test = split
        out = NestedEnsemble(models=members).predict(test, keep_submodels=True)
        assert {".pred_m_x1", ".pred_m_x2"} <= set(out.columns)
        np.testing.assert_allclose(
            out[".pred"].to_numpy(), 0.5 * (out[".pred_m_x1"] + out[".pred_m_x2"]).to_numpy()
        )
        for g in GROUPS:
            np.testing.assert_allclose(
                out.loc[out.g == g, ".pred_m_x1"].to_numpy(),
                _ref(train, test, g, ["x1"]),
                rtol=1e-8,
            )

    def test_default_has_no_member_columns(self, members, split):
        out = NestedEnsemble(models=members).predict(split[1])
        assert list(out.columns) == ["g", "date", ".pred"]

    def test_bad_type(self, members, split):
        with pytest.raises(ValueError, match="type"):
            NestedEnsemble(models=members).predict(split[1], type="nope")


class TestGroupWeights:
    def test_explicit_weights(self, members, split):
        train, test = split
        ens = NestedEnsemble(
            models=members,
            group_weights={"A": {"m_x1": 1.0, "m_x2": 0.0}, "B": {"m_x1": 0.0, "m_x2": 1.0}},
        )
        out = ens.predict(test)
        np.testing.assert_allclose(
            out.loc[out.g == "A", ".pred"].to_numpy(), _ref(train, test, "A", ["x1"]), rtol=1e-8
        )
        np.testing.assert_allclose(
            out.loc[out.g == "B", ".pred"].to_numpy(), _ref(train, test, "B", ["x2"]), rtol=1e-8
        )
        w = ens.get_model_weights()
        assert w.loc[(w.g == "A") & (w.model == "m_x1"), "weight"].iloc[0] == 1.0

    def test_unnamed_group_keeps_equal_weights_and_scaling(self, members, split):
        train, test = split
        ens = NestedEnsemble(models=members, group_weights={"A": {"m_x1": 3.0, "m_x2": 1.0}})
        out = ens.predict(test)
        ref_a = 0.75 * _ref(train, test, "A", ["x1"]) + 0.25 * _ref(train, test, "A", ["x2"])
        np.testing.assert_allclose(out.loc[out.g == "A", ".pred"].to_numpy(), ref_a, rtol=1e-8)
        ref_b = 0.5 * _ref(train, test, "B", ["x1"]) + 0.5 * _ref(train, test, "B", ["x2"])
        np.testing.assert_allclose(out.loc[out.g == "B", ".pred"].to_numpy(), ref_b, rtol=1e-8)

    def test_unknown_group_rejected(self, members):
        with pytest.raises(ValueError, match="group"):
            NestedEnsemble(models=members, group_weights={"Z": {"m_x1": 1.0}})

    def test_invalid_weights_rejected(self, members):
        with pytest.raises(ValueError, match="unknown member"):
            NestedEnsemble(models=members, group_weights={"A": {"nope": 1.0}})
        with pytest.raises(ValueError, match="sum to > 0"):
            NestedEnsemble(models=members, group_weights={"A": {"m_x1": 0.0}})
        with pytest.raises(ValueError, match="non-negative"):
            NestedEnsemble(models=members, group_weights={"A": {"m_x1": -1.0, "m_x2": 2.0}})

    def test_requires_mean_average(self, members):
        with pytest.raises(ValueError, match="average='mean'"):
            NestedEnsemble(models=members, average="median", group_weights={"A": {"m_x1": 1.0}})

    def test_rejected_for_weighted_type(self, members, split):
        with pytest.raises(ValueError, match="type='average'"):
            NestedEnsemble(
                models=members,
                type="weighted",
                test_data=split[1],
                group_weights={"A": {"m_x1": 1.0}},
            )


class TestSelectModels:
    def test_subset(self, members, split):
        train, test = split
        sub = NestedEnsemble(models=members).select_models(["m_x1"])
        assert list(sub.models) == ["m_x1"]
        out = sub.predict(test)
        for g in GROUPS:
            np.testing.assert_allclose(
                out.loc[out.g == g, ".pred"].to_numpy(), _ref(train, test, g, ["x1"]), rtol=1e-8
            )

    def test_unknown_id(self, members):
        with pytest.raises(ValueError, match="model_ids"):
            NestedEnsemble(models=members).select_models(["nope"])
        with pytest.raises(ValueError, match="model_ids"):
            NestedEnsemble(models=members).select_models([])

    def test_group_weights_restricted(self, members, split):
        train, test = split
        ens = NestedEnsemble(
            models=members, group_weights={"A": {"m_x1": 1.0, "m_x2": 1.0}}, scale_loadings=True
        )
        sub = ens.select_models(["m_x2"])
        out = sub.predict(test)
        np.testing.assert_allclose(
            out.loc[out.g == "A", ".pred"].to_numpy(), _ref(train, test, "A", ["x2"]), rtol=1e-8
        )

    def test_weighted_is_reranked_among_subset(self, members, split):
        _, test = split
        ens = NestedEnsemble(models=members, type="weighted", test_data=test, model_id_sel=1)
        sub = ens.select_models(["m_x2"])
        w = sub.get_model_weights()
        assert set(w.model) == {"m_x2"} and (w.weight == 1.0).all()


class TestCalibrateAndIntervals:
    def test_group_specific_half_width_matches_conformal(self, members, split):
        train, test = split
        calib = test.groupby("g").head(12)
        new = test.groupby("g").tail(8)
        ens = NestedEnsemble(models=members).calibrate(calib, outcome="y")
        out = ens.predict(new, type="pred_int", alpha=0.1)
        halves = {}
        for g in GROUPS:
            rows = out[out.g == g]
            halves[g] = float(((rows[".pred_upper"] - rows[".pred_lower"]) / 2).iloc[0])
            c = calib[calib.g == g]
            ref_pred = 0.5 * _ref(train, c, g, ["x1"]) + 0.5 * _ref(train, c, g, ["x2"])
            assert halves[g] == pytest.approx(_ref_q(c["y"].to_numpy() - ref_pred, 0.1), rel=1e-8)
            np.testing.assert_allclose(
                (rows[".pred_upper"] + rows[".pred_lower"]).to_numpy() / 2,
                rows[".pred"].to_numpy(),
            )
        assert halves["A"] != pytest.approx(halves["B"])

    def test_default_uses_test_data_residuals(self, members, split):
        train, test = split
        ens = NestedEnsemble(models=members, test_data=test)
        out = ens.predict(test, type="pred_int", alpha=0.2)
        for g in GROUPS:
            t = test[test.g == g]
            ref_pred = 0.5 * _ref(train, t, g, ["x1"]) + 0.5 * _ref(train, t, g, ["x2"])
            rows = out[out.g == g]
            half = float(((rows[".pred_upper"] - rows[".pred_lower"]) / 2).iloc[0])
            assert half == pytest.approx(_ref_q(t["y"].to_numpy() - ref_pred, 0.2), rel=1e-8)

    def test_uses_main_conformal_quantile_with_warning_for_tiny_alpha(self, members, split):
        _, test = split
        calib = test.groupby("g").head(5)
        ens = NestedEnsemble(models=members).calibrate(calib, outcome="y")
        res = ens.get_calibration_residuals()
        with pytest.warns(UserWarning, match="calibration residuals"):
            out = ens.predict(calib, type="pred_int", alpha=0.01)
        rows = out[out.g == "A"]
        half = float(((rows[".pred_upper"] - rows[".pred_lower"]) / 2).iloc[0])
        assert half == pytest.approx(np.abs(res["A"]).max())
        assert half == pytest.approx(_conformal_abs_quantile(res["A"], 0.01))

    def test_forecast_style_residual_source_is_calibration(self, members, split):
        _, test = split
        ens = NestedEnsemble(models=members, test_data=test)
        before = ens.get_calibration_residuals()["A"]
        ens.calibrate(test.groupby("g").head(10), outcome="y")
        after = ens.get_calibration_residuals()["A"]
        assert len(before) == 20 and len(after) == 10

    def test_pred_int_without_any_residual_source_errors(self, members, split):
        with pytest.raises(ValueError, match="test_data"):
            NestedEnsemble(models=members).predict(split[1], type="pred_int")

    def test_invalid_alpha(self, members, split):
        ens = NestedEnsemble(models=members, test_data=split[1])
        with pytest.raises(ValueError, match="alpha"):
            ens.predict(split[1], type="pred_int", alpha=1.5)

    def test_calibrate_missing_group_rows_rejected(self, members, split):
        _, test = split
        with pytest.raises(ValueError, match="group"):
            NestedEnsemble(models=members).calibrate(test[test.g == "A"], outcome="y")

    def test_calibrate_requires_outcome(self, members, split):
        _, test = split
        with pytest.raises(ValueError, match="outcome"):
            NestedEnsemble(models=members).calibrate(test.drop(columns="y"))


class TestRefit:
    def test_refit_matches_ols_on_full_history(self, members, data, split):
        _, test = split
        re = NestedEnsemble(models=members).refit(data)
        out = re.predict(test)
        for g in GROUPS:
            ref = 0.5 * _ref(data, test, g, ["x1"]) + 0.5 * _ref(data, test, g, ["x2"])
            np.testing.assert_allclose(out.loc[out.g == g, ".pred"].to_numpy(), ref, rtol=1e-6)

    def test_original_unchanged(self, members, data, split):
        train, test = split
        ens = NestedEnsemble(models=members)
        before = ens.predict(test)[".pred"].to_numpy()
        ens.refit(data)
        np.testing.assert_allclose(ens.predict(test)[".pred"].to_numpy(), before)

    def test_refit_keeps_group_weights(self, members, data):
        gw = {"A": {"m_x1": 1.0, "m_x2": 0.0}}
        ens = NestedEnsemble(models=members, group_weights=gw)
        re = ens.refit(data)
        pd.testing.assert_frame_equal(ens.get_model_weights(), re.get_model_weights())
        assert re.group_weights == ens.group_weights

    def test_refit_keeps_ranked_weights_without_reranking(self, members, data, split):
        _, test = split
        ens = NestedEnsemble(models=members, type="weighted", test_data=test, model_id_sel=1)
        re = ens.refit(data)
        pd.testing.assert_frame_equal(ens.get_model_weights(), re.get_model_weights())

    def test_refit_carries_calibration_only_when_calibrated(self, members, data, split):
        _, test = split
        calib = test.groupby("g").head(10)
        ens = NestedEnsemble(models=members).calibrate(calib, outcome="y")
        re = ens.refit(data)
        for g in GROUPS:
            np.testing.assert_allclose(
                re.get_calibration_residuals()[g], ens.get_calibration_residuals()[g]
            )
        plain = NestedEnsemble(models=members, test_data=test)
        plain.get_calibration_residuals()  # lazily cached from test_data
        assert plain.refit(data)._group_residuals is None

    def test_refit_missing_group_rejected(self, members, data):
        with pytest.raises(ValueError, match="group"):
            NestedEnsemble(models=members).refit(data[data.g == "A"])


# ---------------------------------------------------------------------------
# BlendedStack.calibrate / unknown grid parameter
# ---------------------------------------------------------------------------
def _reg_data():
    rng = np.random.default_rng(42)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2 * x1 + np.sin(3 * x2) + rng.normal(scale=0.3, size=n)
    d = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    return d.iloc[:100].reset_index(drop=True), d.iloc[100:].reset_index(drop=True)


def _build_stack(train):
    from py_parsnip import decision_tree

    specs = {"lin": linear_reg(), "tree": decision_tree(tree_depth=3).set_mode("regression")}
    folds = np.array_split(np.arange(len(train)), 5)
    st = stacks()
    for name, spec in specs.items():
        rows = []
        for k, idx in enumerate(folds):
            tr = train.drop(index=idx)
            f = workflow().add_formula("y ~ x1 + x2").add_model(spec).fit(tr)
            p = f.predict(train.iloc[idx])[".pred"].values
            rows.append(pd.DataFrame({".pred": p, "actual": train["y"].values[idx], ".fold": k}))
        full = workflow().add_formula("y ~ x1 + x2").add_model(spec).fit(train)
        st.add_candidates(pd.concat(rows, ignore_index=True), name=name, fitted_models={name: full})
    return st


class TestBlendedStackCalibrate:
    @pytest.fixture()
    def blend(self):
        train, test = _reg_data()
        return _build_stack(train).blend_predictions(meta_learner=linear_reg()), train, test

    def test_calibrate_residuals_are_actual_minus_predict(self, blend):
        bl, _, test = blend
        bl.calibrate(test, outcome="y")
        resid = test["y"].to_numpy() - bl.predict(test)[".pred"].to_numpy()
        np.testing.assert_allclose(bl.get_calibration_residuals(), resid)

    def test_default_residuals_are_meta_learner_residuals(self, blend):
        bl, _, _ = blend
        np.testing.assert_allclose(bl.get_calibration_residuals(), bl._meta_residuals())

    def test_calibrate_requires_outcome(self, blend):
        bl, _, test = blend
        with pytest.raises(ValueError, match="outcome"):
            bl.calibrate(test.drop(columns="y"), outcome="y")

    def test_refit_carries_calibration(self, blend):
        bl, train, test = blend
        bl.calibrate(test, outcome="y")
        full = pd.concat([train, test], ignore_index=True)
        re = bl.refit(full)
        np.testing.assert_allclose(re.get_calibration_residuals(), bl.get_calibration_residuals())
        assert re._calibration_residuals is not bl._calibration_residuals


class TestUnknownGridParam:
    def test_unknown_grid_param_named_in_error(self):
        train, _ = _reg_data()
        st = _build_stack(train)
        with pytest.raises(ValueError, match="nope"):
            st.blend_predictions(meta_learner=linear_reg(), grid={"nope": [1, 2]})

    def test_unknown_dataframe_grid_column(self):
        train, _ = _reg_data()
        st = _build_stack(train)
        with pytest.raises(ValueError, match="bogus"):
            st.blend_predictions(meta_learner=linear_reg(), grid=pd.DataFrame({"bogus": [1, 2]}))

    def test_valid_params_still_tune(self):
        train, _ = _reg_data()
        bl = _build_stack(train).blend_predictions(
            meta_learner=linear_reg(), grid={"penalty": [0.0001, 5.0], "mixture": [1.0]}
        )
        assert bl.best_params == {"penalty": 0.0001, "mixture": 1.0}
