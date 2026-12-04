"""R-aligned stacks::fit_members (ensembles-deploy-01).

Golden fixture ``line_vs_negated_line``:

- Outcome on the training rows is a noisy line, with a bump in the first 10
  rows so a prefix fit cannot match a full-train fit.
- Candidate ``line`` assessment predictions equal the outcome, so the
  non-negative lasso gives it a non-zero stacking coefficient.
- Candidate ``negated`` assessment predictions equal the negated outcome.
  With ``non_negative=True`` its stacking coefficient is 0, so it is not a
  member and must not be refit.
- ``fit_members`` refits only ``line`` on the full training frame.
- ``predict`` before that refit raises. After it, predictions equal the
  manual combination ``intercept + coef_line * line_refit.predict``.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from py_stacks import stacks

FIXTURE_NAME = "line_vs_negated_line"


class _RecordingLinear:
    """Unfitted spec. ``fit`` learns y ~ x on the frame it is given."""

    def __init__(self, feature: str = "x", outcome: str = "y"):
        self.feature = feature
        self.outcome = outcome
        self.fit_frames = []

    def fit(self, data: pd.DataFrame):
        self.fit_frames.append(data)
        model = LinearRegression()
        model.fit(data[[self.feature]], data[self.outcome])
        return _FittedLinear(model, self.feature)


class _FittedLinear:
    def __init__(self, model: LinearRegression, feature: str):
        self.model = model
        self.feature = feature

    def predict(self, new_data: pd.DataFrame) -> pd.DataFrame:
        pred = self.model.predict(new_data[[self.feature]])
        return pd.DataFrame({".pred": np.asarray(pred, dtype=float)})


class _MustNotFit:
    """Zero-weight member. ``fit`` records the call and then fails."""

    def __init__(self):
        self.fit_frames = []

    def fit(self, data: pd.DataFrame):
        self.fit_frames.append(data)
        raise AssertionError("zero-weight member must not be refit")


def line_vs_negated_line():
    """Build the named golden fixture. Returns train, test, and the two specs."""
    rng = np.random.default_rng(20261101)
    n = 80
    x = np.linspace(0.0, 5.0, n)
    y = 2.0 * x + 1.0 + rng.normal(0.0, 0.35, n)
    y[:10] += 3.0
    frame = pd.DataFrame({"x": x, "y": y})
    train = frame.iloc[:60].reset_index(drop=True)
    test = frame.iloc[60:].reset_index(drop=True)
    return {
        "name": FIXTURE_NAME,
        "train": train,
        "test": test,
        "line": _RecordingLinear(),
        "negated": _MustNotFit(),
    }


def _assessment(train: pd.DataFrame):
    y = train["y"].to_numpy()
    fold = np.ones(len(train), dtype=int)
    line = pd.DataFrame({".pred": y, "actual": y, ".fold": fold})
    negated = pd.DataFrame({".pred": -y, "actual": y, ".fold": fold})
    return line, negated


def _blend(fixture, **blend_kwargs):
    train = fixture["train"]
    line_pred, negated_pred = _assessment(train)
    kwargs = {"penalty": 0.01, "mixture": 1.0, "non_negative": True}
    kwargs.update(blend_kwargs)
    return (
        stacks()
        .add_candidates(line_pred, name="line", model_defs={"line": fixture["line"]}, train=train)
        .add_candidates(negated_pred, name="negated", model_defs={"negated": fixture["negated"]})
        .blend_predictions(**kwargs)
    )


def _manual_weighted(blended, new_data: pd.DataFrame) -> np.ndarray:
    """intercept + sum of (stacking coefficient * refit member prediction)."""
    coef = {
        name: float(weight)
        for name, weight in zip(
            blended.feature_names, np.asarray(blended.meta_learner.coef_).ravel()
        )
    }
    manual = np.full(len(new_data), float(blended.meta_learner.intercept_), dtype=float)
    for name, weight in coef.items():
        if weight == 0.0:
            continue
        member_pred = blended.member_models[name].predict(new_data)[".pred"].to_numpy()
        manual = manual + weight * member_pred
    return manual


class TestFitMembersGolden:
    """Member selection, full-train refit, and the manual weighted combination."""

    def test_line_vs_negated_line(self, capsys):
        fixture = line_vs_negated_line()
        train = fixture["train"]
        test = fixture["test"]
        blended = _blend(fixture)

        coef = {
            name: float(weight)
            for name, weight in zip(
                blended.feature_names, np.asarray(blended.meta_learner.coef_).ravel()
            )
        }
        assert coef["negated"] == 0.0
        assert coef["line"] != 0.0
        assert blended.needs_fit_members is True
        assert blended.members_fitted is False

        with pytest.raises(ValueError, match="hasn't been fitted yet"):
            blended.predict(test)

        fitted = blended.fit_members(train)
        assert fitted is blended
        assert blended.members_fitted is True
        assert list(blended.member_models) == ["line"]

        line_spec = fixture["line"]
        assert len(line_spec.fit_frames) == 1
        assert line_spec.fit_frames[0].equals(train)
        assert len(line_spec.fit_frames[0]) == len(train)
        assert fixture["negated"].fit_frames == []

        stack_pred = blended.predict(test)[".pred"].to_numpy()
        manual = _manual_weighted(blended, test)
        np.testing.assert_allclose(stack_pred, manual, rtol=1e-10, atol=1e-10)

        # The refit saw the full train, including the bump in the first 10 rows.
        # A model fit on a prefix of that frame predicts something else.
        prefix = _RecordingLinear().fit(train.iloc[:15].copy())
        prefix_pred = prefix.predict(test)[".pred"].to_numpy()
        assert not np.allclose(stack_pred, prefix_pred)

        # Assessment column ``line`` was the outcome itself. The deployed
        # prediction is the refit linear model, not that column replayed.
        assert not np.allclose(stack_pred, test["y"].to_numpy())

        weights = blended.get_model_weights()
        report = (
            f"fixture={FIXTURE_NAME}\n"
            f"coefficients={coef}\n"
            f"intercept={float(blended.meta_learner.intercept_)}\n"
            f"members={list(blended.member_models)}\n"
            f"stack_head={stack_pred[:5].tolist()}\n"
            f"manual_head={manual[:5].tolist()}\n"
            f"weights=\n{weights.to_string(index=False)}\n"
        )
        print(report)
        captured = capsys.readouterr().out
        assert FIXTURE_NAME in captured
        assert "line" in captured

    def test_stacks_fit_members_delegates_after_blend(self):
        fixture = line_vs_negated_line()
        train = fixture["train"]
        line_pred, negated_pred = _assessment(train)
        data_stack = (
            stacks()
            .add_candidates(line_pred, name="line", model_defs={"line": fixture["line"]})
            .add_candidates(
                negated_pred, name="negated", model_defs={"negated": fixture["negated"]}
            )
        )
        with pytest.raises(ValueError, match="data stack rather than"):
            data_stack.fit_members(train)

        blended = data_stack.blend_predictions(penalty=0.01, mixture=1.0, non_negative=True)
        fitted = data_stack.fit_members(train)
        assert fitted is blended
        assert list(fitted.member_models) == ["line"]

    def test_train_kwarg_is_the_full_training_set(self):
        fixture = line_vs_negated_line()
        train = fixture["train"]
        blended = _blend(fixture)
        blended.fit_members()
        assert fixture["line"].fit_frames[0].equals(train)

    def test_second_fit_members_warns_and_refits(self):
        fixture = line_vs_negated_line()
        blended = _blend(fixture)
        blended.fit_members(fixture["train"])
        with pytest.warns(UserWarning, match="already been fitted"):
            blended.fit_members(fixture["train"])
        assert len(fixture["line"].fit_frames) == 2
        assert fixture["negated"].fit_frames == []

    def test_predict_uses_refit_not_a_prefitted_member(self):
        """A fitted_models entry must not be used once model_defs are registered."""
        fixture = line_vs_negated_line()
        train = fixture["train"]
        test = fixture["test"]
        line_pred, negated_pred = _assessment(train)

        class _ZeroModel:
            def predict(self, new_data):
                return pd.DataFrame({".pred": np.zeros(len(new_data))})

        blended = (
            stacks()
            .add_candidates(
                line_pred,
                name="line",
                fitted_models={"line": _ZeroModel()},
                model_defs={"line": fixture["line"]},
            )
            .add_candidates(
                negated_pred, name="negated", model_defs={"negated": fixture["negated"]}
            )
            .blend_predictions(penalty=0.01, mixture=1.0, non_negative=True)
        )
        with pytest.raises(ValueError, match="hasn't been fitted yet"):
            blended.predict(test)
        blended.fit_members(train)
        stack_pred = blended.predict(test)[".pred"].to_numpy()
        np.testing.assert_allclose(stack_pred, _manual_weighted(blended, test))
        assert not np.allclose(stack_pred, np.zeros(len(test)))


class TestFitMembersErrors:
    def test_model_defs_key_must_match_feature_name(self):
        df = pd.DataFrame({".pred": [1.0, 2.0], "actual": [1.0, 2.0]})
        st = stacks()
        with pytest.raises(ValueError, match="do not match feature names"):
            st.add_candidates(df, name="line", model_defs={"other": object()})
        assert st.candidate_names == []
        assert st.model_defs == {}

    def test_config_feature_names_are_name_and_config(self):
        df = pd.DataFrame(
            {
                ".pred": [1.0, 2.0, 1.0, 2.0],
                "actual": [1.0, 2.0, 1.0, 2.0],
                ".config": ["Preprocessor1_Model1", "Preprocessor1_Model1", "keep", "keep"],
            }
        )
        spec = _RecordingLinear()
        st = stacks().add_candidates(df, name="line", model_defs={"line_keep": spec})
        assert "line_keep" in st.model_defs
        with pytest.raises(ValueError, match="do not match feature names"):
            st.add_candidates(df, name="other", model_defs={"line_keep": spec})

    def test_mismatched_train_frames_raise_before_mutation(self):
        y = np.array([1.0, 2.0, 3.0])
        df = pd.DataFrame({".pred": y, "actual": y})
        train_a = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": y})
        train_b = pd.DataFrame({"x": [1.0, 2.0, 9.0], "y": y})
        st = stacks().add_candidates(df, name="line", train=train_a)
        with pytest.raises(ValueError, match="different train="):
            st.add_candidates(df, name="other", train=train_b)
        assert st.candidate_names == ["line"]
        assert st.train_data.equals(train_a)

    def test_fit_members_without_model_defs_raises(self):
        y = np.linspace(0.0, 1.0, 20)
        df = pd.DataFrame({".pred": y, "actual": y})
        blended = (
            stacks()
            .add_candidates(df, name="only")
            .add_candidates(df.assign(**{".pred": y + 0.1}), name="other")
            .blend_predictions()
        )
        with pytest.raises(ValueError, match="No candidate model definitions"):
            blended.fit_members(pd.DataFrame({"x": y, "y": y}))

    def test_fit_members_requires_training_data(self):
        fixture = line_vs_negated_line()
        line_pred, negated_pred = _assessment(fixture["train"])
        blended = (
            stacks()
            .add_candidates(line_pred, name="line", model_defs={"line": fixture["line"]})
            .add_candidates(
                negated_pred, name="negated", model_defs={"negated": fixture["negated"]}
            )
            .blend_predictions(penalty=0.01, mixture=1.0, non_negative=True)
        )
        with pytest.raises(ValueError, match="needs the full training set"):
            blended.fit_members()

    def test_missing_definition_for_nonzero_member_raises(self):
        fixture = line_vs_negated_line()
        train = fixture["train"]
        line_pred, negated_pred = _assessment(train)
        blended = (
            stacks()
            .add_candidates(line_pred, name="line")
            .add_candidates(
                negated_pred, name="negated", model_defs={"negated": fixture["negated"]}
            )
            .blend_predictions(penalty=0.01, mixture=1.0, non_negative=True)
        )
        with pytest.raises(ValueError, match="No model definition for non-zero member"):
            blended.fit_members(train)
        assert fixture["negated"].fit_frames == []

    def test_data_must_be_a_dataframe(self):
        fixture = line_vs_negated_line()
        blended = _blend(fixture)
        with pytest.raises(TypeError, match="DataFrame"):
            blended.fit_members(np.zeros((3, 2)))

    def test_all_zero_coefficients_have_no_members(self):
        rng = np.random.default_rng(0)
        n = 40
        actual = rng.normal(size=n)
        noise_a = rng.normal(size=n)
        noise_b = rng.normal(size=n)
        spec_a = _MustNotFit()
        spec_b = _MustNotFit()
        blended = (
            stacks()
            .add_candidates(
                pd.DataFrame({".pred": noise_a, "actual": actual}),
                name="a",
                model_defs={"a": spec_a},
            )
            .add_candidates(
                pd.DataFrame({".pred": noise_b, "actual": actual}),
                name="b",
                model_defs={"b": spec_b},
            )
            .blend_predictions(penalty=1e6, mixture=1.0, non_negative=True)
        )
        assert np.all(np.asarray(blended.meta_learner.coef_) == 0.0)
        with pytest.raises(ValueError, match="no members to fit"):
            blended.fit_members(pd.DataFrame({"x": actual, "y": actual}))
        assert spec_a.fit_frames == []
        assert spec_b.fit_frames == []
        with pytest.raises(ValueError, match="hasn't been fitted yet"):
            blended.predict(pd.DataFrame({"x": [1.0]}))

    def test_tune_results_workflow_is_registered_for_a_single_member(self):
        class _Results:
            def __init__(self, workflow):
                self.workflow = workflow

            def collect_predictions(self):
                y = np.array([1.0, 2.0, 3.0])
                return pd.DataFrame({".pred": y, "actual": y, ".fold": [1, 1, 1]})

        spec = _RecordingLinear()
        st = stacks().add_candidates(_Results(spec), name="from_tune")
        assert st.model_defs["from_tune"] is spec

    def test_definition_without_fit_raises(self):
        fixture = line_vs_negated_line()
        train = fixture["train"]
        line_pred, negated_pred = _assessment(train)
        blended = (
            stacks()
            .add_candidates(line_pred, name="line", model_defs={"line": object()})
            .add_candidates(
                negated_pred, name="negated", model_defs={"negated": fixture["negated"]}
            )
            .blend_predictions(penalty=0.01, mixture=1.0, non_negative=True)
        )
        with pytest.raises(TypeError, match="no fit\\(\\) method"):
            blended.fit_members(train)


def test_repeat_fit_members_warning_is_a_user_warning():
    """The R warning is a warning, not an exception, and names the situation."""
    fixture = line_vs_negated_line()
    blended = _blend(fixture)
    blended.fit_members(fixture["train"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        blended.fit_members(fixture["train"])
    assert any("need not be fitted again" in str(item.message) for item in caught)
