"""
Issue #550: PFI must refuse a variable it cannot permute, refuse the outcome,
and never label a non-finite or zero importance ``critical``.

Covers:
  * ``perturb="raw"`` with a recipe-derived column (not in the raw frame)
    raises ``SensitivityError`` instead of returning NaN.
  * The outcome column is refused wherever it is not a model input (baked
    perturbation, fits that build nothing from it); raw-mode PFI on a recipe
    that lags the outcome is still allowed and returns its pre-change value.
  * ``importance_category`` / ``rank``: non-finite importance -> ``undefined``
    with no rank; importance <= 0 -> ``minor``; shared by ``compare`` aggregates.
  * Raw-mode history buffer: a warning when the prepended rows do not precede
    the evaluation rows.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_sensitivity import SensitivityError, SensitivityResult
from py_sensitivity.result import _categorize
from py_workflows import workflow


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(1)
    n = 160
    d = pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=n), "price": rng.normal(10, 1, n)}
    )
    d["sales"] = 100 - 3 * d.price + rng.normal(0, 1, n)
    return d


@pytest.fixture(scope="module")
def lag_fit(frame):
    rec = recipe("sales ~ .").step_lag(["sales", "price"], lags=[1]).step_naomit()
    return workflow().add_recipe(rec).add_model(linear_reg()).fit(frame.iloc[:-30])


@pytest.fixture(scope="module")
def ev(frame):
    return frame.iloc[-30:]


# ---------------------------------------------------------------------- #
# 1. derived column in raw mode                                          #
# ---------------------------------------------------------------------- #


def test_raw_pfi_refuses_recipe_derived_column(lag_fit, ev):
    with pytest.raises(SensitivityError) as exc:
        lag_fit.sensitivity(ev, method="pfi", variables=["sales_lag_1"], perturb="raw")
    msg = str(exc.value)
    assert "sales_lag_1" in msg
    assert "perturb='raw'" in msg
    assert "perturb='baked'" in msg


def test_raw_pfi_error_names_raw_parent(lag_fit, ev):
    with pytest.raises(SensitivityError) as exc:
        lag_fit.sensitivity(ev, method="pfi", variables=["price_lag_1"], perturb="raw")
    msg = str(exc.value)
    assert "price_lag_1" in msg
    assert "'price'" in msg


def test_raw_pfi_mixed_request_lists_only_the_unusable_names(lag_fit, ev):
    with pytest.raises(SensitivityError) as exc:
        lag_fit.sensitivity(ev, method="pfi", variables=["price", "price_lag_1"], perturb="raw")
    assert "['price_lag_1']" in str(exc.value)


def test_derived_column_still_scores_in_baked_mode(lag_fit, ev):
    scores = lag_fit.sensitivity(
        ev, method="pfi", variables=["sales_lag_1", "price_lag_1"], perturb="baked"
    ).scores
    assert np.isfinite(scores["importance"]).all()
    assert set(scores["feature"]) == {"sales_lag_1", "price_lag_1"}


def test_raw_parent_still_scores_in_raw_mode(lag_fit, ev):
    scores = lag_fit.sensitivity(ev, method="pfi", variables=["price"], perturb="raw").scores
    assert np.isfinite(scores["importance"]).all()
    assert scores["importance"].iloc[0] > 0


# ---------------------------------------------------------------------- #
# 2. outcome refused                                                     #
# ---------------------------------------------------------------------- #


def test_outcome_refused_in_baked_mode_on_recipe_fit(lag_fit, ev):
    with pytest.raises(SensitivityError) as exc:
        lag_fit.sensitivity(ev, method="pfi", variables=["sales"], perturb="baked")
    msg = str(exc.value)
    assert "outcome column ['sales']" in msg
    assert "perturb='baked'" in msg
    # Says what to do instead: the derived column, or raw-mode PFI.
    assert "sales_lag_1" in msg
    assert "perturb='raw'" in msg


def test_outcome_allowed_in_raw_pfi_when_recipe_derives_features(lag_fit, ev):
    """Shuffling the raw outcome moves ``sales_lag_1``: a real question.

    0.08153522989677522 is the value this call returned before the #550
    change (run against commit 356bd30f3), so the allowed path is unchanged.
    """
    scores = lag_fit.sensitivity(
        ev, method="pfi", variables=["sales"], perturb="raw", random_state=42
    ).scores
    assert list(scores["feature"]) == ["sales"]
    assert scores["importance"].iloc[0] == pytest.approx(0.08153522989677522, rel=1e-9)
    assert scores["rank"].iloc[0] == 1


def test_outcome_allowed_as_raw_pfi_group_member(lag_fit, ev):
    scores = lag_fit.sensitivity(
        ev, method="pfi", perturb="raw", random_state=42, groups={"g": ["price", "sales"]}
    ).scores
    row = scores[scores["feature"] == "g"].iloc[0]
    assert row["importance"] == pytest.approx(1.811244125163301, rel=1e-9)


def test_outcome_refused_in_raw_pfi_when_recipe_derives_nothing(frame):
    """Lags of ``price`` only: raw stays raw, but the outcome feeds no input."""
    rec = recipe("sales ~ .").step_lag(["price"], lags=[1]).step_naomit()
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(frame.iloc[:-30])
    with pytest.raises(SensitivityError) as exc:
        fit.sensitivity(frame.iloc[-30:], method="pfi", variables=["sales"], perturb="raw")
    msg = str(exc.value)
    assert "outcome column ['sales']" in msg
    assert "not an input to the model" in msg


def test_outcome_refused_in_raw_pfi_on_formula_fit(frame):
    fit = workflow().add_formula("sales ~ price").add_model(linear_reg()).fit(frame)
    with pytest.raises(SensitivityError, match="not an input to the model"):
        fit.sensitivity(frame, method="pfi", variables=["sales"], perturb="raw")


# Values returned by the commit before the #550 change (356bd30f3) for the
# raw outcome on this fixture, history_buffer = the training rows.
_RAW_OUTCOME_ON_MAIN = {
    "pfi": 0.08153522989677522,
    "oat": 3.327946174310597,
    "pdp": 0.42679669263946685,
    "tornado": 3.3279461743105685,
    "elasticity": 0.2358145616428475,
    "ice": 0.42679669263946907,
    "ale": 0.08839864113846518,
    "morris": 2.291654372478291,
}


@pytest.mark.parametrize("method", sorted(_RAW_OUTCOME_ON_MAIN))
def test_outcome_allowed_in_raw_mode_for_every_method(lag_fit, frame, ev, method):
    if method == "morris":
        pytest.importorskip("SALib")  # optional [sensitivity] extra
    res = lag_fit.sensitivity(
        ev, method=method, variables=["sales"], perturb="raw", history_buffer=frame.iloc[:-30]
    )
    assert res.perturb == "raw"
    assert list(res.scores["feature"]) == ["sales"]
    assert res.scores["importance"].iloc[0] == pytest.approx(_RAW_OUTCOME_ON_MAIN[method], rel=1e-9)


@pytest.mark.parametrize("method", ["oat", "tornado", "elasticity", "morris"])
def test_outcome_allowed_for_engines_that_are_always_raw(lag_fit, frame, ev, method):
    """These engines perturb the raw column whatever ``perturb`` says."""
    if method == "morris":
        pytest.importorskip("SALib")  # optional [sensitivity] extra
    res = lag_fit.sensitivity(
        ev, method=method, variables=["sales"], perturb="baked", history_buffer=frame.iloc[:-30]
    )
    assert res.scores["importance"].iloc[0] == pytest.approx(_RAW_OUTCOME_ON_MAIN[method], rel=1e-9)


@pytest.mark.parametrize("method", ["pfi", "pdp", "ice", "ale"])
def test_outcome_refused_in_baked_mode_names_method_and_mode(lag_fit, ev, method):
    with pytest.raises(SensitivityError) as exc:
        lag_fit.sensitivity(ev, method=method, variables=["sales"], perturb="baked")
    msg = str(exc.value)
    assert "outcome column ['sales']" in msg
    assert f"method={method!r} with perturb='baked'" in msg


def test_outcome_refused_when_default_perturb_resolves_to_baked(lag_fit, ev):
    """PFI defaults to baked; the message reports the resolved mode."""
    with pytest.raises(SensitivityError, match="method='pfi' with perturb='baked'"):
        lag_fit.sensitivity(ev, method="pfi", variables=["sales"])


@pytest.mark.parametrize("method", ["pfi", "pdp", "oat"])
def test_outcome_refused_in_raw_mode_when_nothing_derived(frame, method):
    rec = recipe("sales ~ .").step_lag(["price"], lags=[1]).step_naomit()
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(frame.iloc[:-30])
    with pytest.raises(SensitivityError) as exc:
        fit.sensitivity(frame.iloc[-30:], method=method, variables=["sales"], perturb="raw")
    msg = str(exc.value)
    assert "not an input to the model" in msg
    assert f"method={method!r}, perturb='raw'" in msg


@pytest.mark.parametrize("method", ["pdp", "ale", "oat"])
def test_outcome_refused_by_other_methods(frame, method):
    fit = workflow().add_formula("sales ~ price").add_model(linear_reg()).fit(frame)
    with pytest.raises(SensitivityError, match="outcome"):
        fit.sensitivity(frame, method=method, variables=["sales"])


def test_outcome_refused_on_formula_fit(frame):
    fit = workflow().add_formula("sales ~ price").add_model(linear_reg()).fit(frame)
    with pytest.raises(SensitivityError, match="outcome"):
        fit.sensitivity(frame, method="pfi", variables=["price", "sales"])


def test_outcome_refused_as_baked_group_member(lag_fit, ev):
    with pytest.raises(SensitivityError, match="groups= names the outcome column"):
        lag_fit.sensitivity(ev, method="pfi", perturb="baked", groups={"both": ["price", "sales"]})


def test_excluded_outcome_is_not_an_error(frame):
    fit = workflow().add_formula("sales ~ price").add_model(linear_reg()).fit(frame)
    scores = fit.sensitivity(
        frame, method="pfi", variables=["price", "sales"], exclude_features=["sales"]
    ).scores
    assert list(scores["feature"]) == ["price"]


# ---------------------------------------------------------------------- #
# 3. labels                                                              #
# ---------------------------------------------------------------------- #


def test_categorize_non_finite_is_undefined_and_zero_is_minor():
    imp = pd.Series([0.5, 0.0, np.nan, -0.1, np.inf])
    ranks = pd.Series([1, 2, pd.NA, 3, pd.NA], dtype="Int64")
    out = _categorize(ranks, len(imp), imp)
    assert list(out) == ["critical", "minor", "undefined", "minor", "undefined"]


def test_categorize_without_importance_keeps_rank_rule():
    out = _categorize(pd.Series([1, 2, 3, 4, 5]), 5)
    assert list(out) == ["critical", "moderate", "moderate", "minor", "minor"]


def test_single_nan_score_has_no_rank_and_is_undefined():
    res = SensitivityResult(
        method="pfi",
        perturb="baked",
        scores=pd.DataFrame({"feature": ["a"], "importance": [float("nan")]}),
    )
    row = res.scores.iloc[0]
    assert pd.isna(row["rank"])
    assert row["importance_category"] == "undefined"


def test_single_zero_score_is_minor_not_critical():
    res = SensitivityResult(
        method="pfi",
        perturb="baked",
        scores=pd.DataFrame({"feature": ["a"], "importance": [0.0]}),
    )
    row = res.scores.iloc[0]
    assert row["rank"] == 1
    assert row["importance_category"] == "minor"


def test_nan_rows_rank_after_finite_rows_and_do_not_shift_thresholds():
    res = SensitivityResult(
        method="oat",
        perturb="raw",
        scores=pd.DataFrame(
            {
                "feature": ["a", "b", "c", "d"],
                "importance": [float("nan"), 2.0, 1.0, 0.0],
            }
        ),
    )
    s = res.scores.set_index("feature")
    assert list(res.scores["feature"]) == ["b", "c", "d", "a"]
    assert s.loc["b", "rank"] == 1 and s.loc["c", "rank"] == 2 and s.loc["d", "rank"] == 3
    assert pd.isna(s.loc["a", "rank"])
    assert s.loc["b", "importance_category"] == "critical"
    assert s.loc["d", "importance_category"] == "minor"
    assert s.loc["a", "importance_category"] == "undefined"


def test_all_finite_scores_keep_integer_rank_dtype():
    res = SensitivityResult(
        method="pfi",
        perturb="baked",
        scores=pd.DataFrame({"feature": ["a", "b"], "importance": [1.0, 2.0]}),
    )
    assert res.scores["rank"].dtype == np.int64
    assert list(res.scores["rank"]) == [1, 2]


def test_single_unused_variable_real_fit_is_minor(frame):
    """A constant column cannot move the prediction: it scores 0, not critical."""
    d = frame.assign(flat=1.0)
    fit = workflow().add_formula("sales ~ price + flat").add_model(linear_reg()).fit(d)
    scores = fit.sensitivity(d, method="pfi", variables=["flat"]).scores
    assert scores["importance"].iloc[0] == 0.0
    assert scores["importance_category"].iloc[0] == "minor"


def test_single_useful_variable_real_fit_is_still_critical(frame):
    fit = workflow().add_formula("sales ~ price").add_model(linear_reg()).fit(frame)
    scores = fit.sensitivity(frame, method="pfi", variables=["price"]).scores
    assert scores["importance"].iloc[0] > 0
    assert scores["rank"].iloc[0] == 1
    assert scores["importance_category"].iloc[0] == "critical"


def test_compare_aggregate_zero_importance_is_minor(frame):
    from py_sensitivity import compare_sensitivity

    d = frame.assign(flat=1.0)
    wf = workflow().add_formula("sales ~ price + flat").add_model(linear_reg())
    fits = {"a": wf.fit(d), "b": wf.fit(d.iloc[:100])}
    res = compare_sensitivity(fits, d, method="pfi", variables=["flat"], aggregate="mean")
    assert (res.scores["importance"] == 0.0).all()
    assert set(res.scores["importance_category"]) == {"minor"}


# ---------------------------------------------------------------------- #
# 4. history buffer chronology                                           #
# ---------------------------------------------------------------------- #


def _history_warnings(caught):
    return [w for w in caught if "history rows" in str(w.message)]


def test_raw_pfi_out_of_sample_does_not_warn(lag_fit, ev):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lag_fit.sensitivity(ev, method="pfi", variables=["price"], perturb="raw")
    assert _history_warnings(caught) == []


def test_raw_pfi_in_sample_warns_once_that_history_overlaps(lag_fit, frame):
    train = frame.iloc[:-30]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lag_fit.sensitivity(train, method="pfi", variables=["price"], perturb="raw")
    hits = _history_warnings(caught)
    assert len(hits) == 1
    assert issubclass(hits[0].category, UserWarning)
    msg = str(hits[0].message)
    assert "'date'" in msg
    assert "history_buffer=" in msg


def test_raw_pfi_explicit_buffer_after_evaluation_rows_warns(lag_fit, frame):
    early = frame.iloc[10:40]
    later = frame.iloc[60:90]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lag_fit.sensitivity(
            early, method="pfi", variables=["price"], perturb="raw", history_buffer=later
        )
    assert len(_history_warnings(caught)) == 1


def test_raw_pfi_explicit_preceding_buffer_does_not_warn(lag_fit, frame):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lag_fit.sensitivity(
            frame.iloc[40:70],
            method="pfi",
            variables=["price"],
            perturb="raw",
            history_buffer=frame.iloc[:40],
        )
    assert _history_warnings(caught) == []
