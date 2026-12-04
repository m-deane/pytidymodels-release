"""Canonical column-argument names: ``date_column`` and ``group_col``.

Review 2026-11-08, finding A6-07 (spec ``unify-date-group-args``). Every public
function in py_backtest / py_workflowsets / py_optimize that names a column takes
``date_column`` and ``group_col``. The old names (``date_col``, ``group_by``) stay as
deprecated aliases: one ``DeprecationWarning`` naming the new parameter, ``TypeError``
when both are passed, identical results.
"""

import ast
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

from py_backtest import (
    BacktestResults,
    BacktestResultsGrouped,
    VintageCV,
    final_revision_metrics,
    get_latest_vintage_data,
    select_vintage,
    vintage_cv,
)
from py_backtest.vintage_split import validate_known_in_advance
from py_workflowsets.templates import hybrid_ts_workflowset, workflowset_from_template

REPO = pathlib.Path(__file__).resolve().parents[2]
PAIRS = {"date_col": "date_column", "group_by": "group_col"}


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    dates = pd.date_range("2019-01-01", periods=36, freq="MS")
    rows = []
    for g in ("A", "B"):
        for d in dates:
            x = rng.normal()
            for r in range(2):
                rows.append(
                    {
                        "g": g,
                        "date": d,
                        "as_of": d + pd.DateOffset(months=1 + r),
                        "x": x + 0.01 * r,
                        "y": 2 * x + 0.05 * r + (g == "B"),
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return _panel()


def _call_quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        return fn(*args, **kwargs)


def _call_deprecated(fn, new_name, *args, **kwargs):
    """Call ``fn`` expecting exactly one DeprecationWarning that names ``new_name``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    deps = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(deps) == 1, [str(w.message) for w in deps]
    assert new_name in str(deps[0].message)
    assert deps[0].filename == __file__, "stacklevel must point at the caller"
    return out


def _fold_frames(cv):
    return [(s.training().reset_index(drop=True), s.testing().reset_index(drop=True)) for s in cv]


def _assert_cv_equal(a, b):
    fa, fb = _fold_frames(a), _fold_frames(b)
    assert len(fa) == len(fb) > 0
    for (ta, sa), (tb, sb) in zip(fa, fb):
        pd.testing.assert_frame_equal(ta, tb)
        pd.testing.assert_frame_equal(sa, sb)


# --------------------------------------------------------------------------- AC1


def test_every_public_column_argument_has_its_canonical_name():
    bad = []
    scanned = 0
    for pkg in ("py_backtest", "py_workflowsets", "py_optimize"):
        for f in sorted((REPO / pkg).rglob("*.py")):
            scanned += 1
            for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if node.name.startswith("_") and node.name != "__init__":
                    continue
                args = {a.arg for a in node.args.args + node.args.kwonlyargs}
                for old, new in PAIRS.items():
                    if old in args and new not in args:
                        bad.append(f"{f.name}:{node.lineno} {node.name}({old}) lacks {new}")
    assert scanned > 20
    assert not bad, "\n".join(bad)


# --------------------------------------------------------------------------- AC2


def test_vintagecv_group_col_matches_group_by(panel):
    kw = dict(initial=12, assess=3, expanding=True, outcome_col="y")
    new = _call_quiet(VintageCV, panel, "as_of", "date", group_col="g", **kw)
    old = _call_deprecated(VintageCV, "group_col", panel, "as_of", "date", group_by="g", **kw)
    _assert_cv_equal(new, old)
    assert new.group_by == old.group_by == "g"


def test_vintagecv_group_col_accepts_a_list(panel):
    cv = _call_quiet(VintageCV, panel, "as_of", "date", initial=12, assess=3, group_col=["g"])
    assert cv.group_by == ["g"]


def test_vintagecv_both_group_names_raise(panel):
    with pytest.raises(TypeError, match="group_col"):
        VintageCV(panel, "as_of", "date", initial=12, assess=3, group_col="g", group_by="g")


def test_vintage_cv_function_matches_class_and_takes_date_column_positionally(panel):
    kw = dict(initial=12, assess=3, expanding=True, outcome_col="y", group_col="g")
    ref = _call_quiet(VintageCV, panel, "as_of", "date", **kw)
    _assert_cv_equal(_call_quiet(vintage_cv, panel, "as_of", "date", **kw), ref)
    _assert_cv_equal(_call_quiet(vintage_cv, panel, "as_of", date_column="date", **kw), ref)


def test_vintage_cv_function_aliases_warn_once_and_match(panel):
    ref = _call_quiet(
        vintage_cv, panel, "as_of", "date", initial=12, assess=3, expanding=True, group_col="g"
    )
    old = _call_deprecated(
        vintage_cv,
        "date_column",
        panel,
        "as_of",
        date_col="date",
        initial=12,
        assess=3,
        expanding=True,
        group_col="g",
    )
    _assert_cv_equal(old, ref)
    old_group = _call_deprecated(
        vintage_cv,
        "group_col",
        panel,
        "as_of",
        "date",
        initial=12,
        assess=3,
        expanding=True,
        group_by="g",
    )
    _assert_cv_equal(old_group, ref)


def test_vintage_cv_function_both_names_raise(panel):
    with pytest.raises(TypeError, match="date_column"):
        vintage_cv(panel, "as_of", "date", initial=12, assess=3, date_col="date", group_col="g")
    with pytest.raises(TypeError, match="group_col"):
        vintage_cv(panel, "as_of", "date", initial=12, assess=3, group_col="g", group_by="g")


def test_vintage_cv_function_requires_a_date_column(panel):
    with pytest.raises(TypeError, match="date_column"):
        vintage_cv(panel, "as_of", initial=12, assess=3)


def test_select_vintage_and_latest_match_across_names(panel):
    when = pd.Timestamp("2020-06-15")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        new = _call_quiet(select_vintage, panel, "as_of", "date", when, group_col="g")
        old = _call_deprecated(
            select_vintage, "group_col", panel, "as_of", "date", when, group_by="g"
        )
        old_d = _call_deprecated(
            select_vintage,
            "date_column",
            panel,
            "as_of",
            None,
            when,
            date_col="date",
            group_col="g",
        )
        pd.testing.assert_frame_equal(new, old)
        pd.testing.assert_frame_equal(new, old_d)

        new_l = _call_quiet(
            get_latest_vintage_data, panel, "as_of", date_column="date", group_col="g"
        )
        old_l = _call_deprecated(
            get_latest_vintage_data, "group_col", panel, "as_of", date_column="date", group_by="g"
        )
        old_ld = _call_deprecated(
            get_latest_vintage_data, "date_column", panel, "as_of", date_col="date", group_col="g"
        )
    pd.testing.assert_frame_equal(new_l, old_l)
    pd.testing.assert_frame_equal(new_l, old_ld)


def test_select_vintage_and_latest_reject_both_names(panel):
    when = pd.Timestamp("2020-06-15")
    with pytest.raises(TypeError, match="group_col"):
        select_vintage(panel, "as_of", "date", when, group_col="g", group_by="g")
    with pytest.raises(TypeError, match="group_col"):
        get_latest_vintage_data(panel, "as_of", date_column="date", group_col="g", group_by="g")


def test_final_revision_metrics_group_col(panel):
    scored = panel.assign(pred=panel["y"] + 0.1)
    kw = dict(actual_col="y", pred_col="pred", as_of_col="as_of", date_column="date")
    new = _call_quiet(final_revision_metrics, scored, group_col="g", **kw)
    old = _call_deprecated(final_revision_metrics, "group_col", scored, group_by="g", **kw)
    pd.testing.assert_frame_equal(new, old)
    with pytest.raises(TypeError, match="group_col"):
        final_revision_metrics(scored, group_col="g", group_by="g", **kw)


def test_validate_known_in_advance_names(panel):
    kw = dict(as_of_col="as_of", outcome_col="y", data_columns=panel.columns)
    new = _call_quiet(validate_known_in_advance, ["x"], date_column="date", group_col="g", **kw)
    old = _call_deprecated(
        validate_known_in_advance, "date_column", ["x"], date_col="date", group_col="g", **kw
    )
    assert new == old == ("x",)
    old_g = _call_deprecated(
        validate_known_in_advance, "group_col", ["x"], date_column="date", group_by="g", **kw
    )
    assert old_g == ("x",)
    with pytest.raises(ValueError, match="group_col column"):
        validate_known_in_advance(["g"], date_column="date", group_col="g", **kw)
    with pytest.raises(TypeError, match="date_column"):
        validate_known_in_advance(["x"], date_column="date", date_col="date", **kw)
    with pytest.raises(TypeError, match="group_col"):
        validate_known_in_advance(["x"], date_column="date", group_col="g", group_by="g", **kw)


# --------------------------------------------------------------------------- AC3


def test_revision_helpers_match_across_names(panel):
    res = BacktestResults({})
    kw = dict(value_cols=["x", "y"])
    new_m = _call_quiet(res.analyze_revision_magnitude, panel, "as_of", "date", group_col="g", **kw)
    old_g = _call_deprecated(
        res.analyze_revision_magnitude, "group_col", panel, "as_of", "date", group_by="g", **kw
    )
    old_d = _call_deprecated(
        res.analyze_revision_magnitude,
        "date_column",
        panel,
        "as_of",
        date_col="date",
        group_col="g",
        **kw,
    )
    pd.testing.assert_frame_equal(new_m, old_g)
    pd.testing.assert_frame_equal(new_m, old_d)

    kw["threshold"] = 1.0
    new_o = _call_quiet(res.detect_revision_outliers, panel, "as_of", "date", group_col="g", **kw)
    old_og = _call_deprecated(
        res.detect_revision_outliers, "group_col", panel, "as_of", "date", group_by="g", **kw
    )
    old_od = _call_deprecated(
        res.detect_revision_outliers,
        "date_column",
        panel,
        "as_of",
        date_col="date",
        group_col="g",
        **kw,
    )
    pd.testing.assert_frame_equal(new_o, old_og)
    pd.testing.assert_frame_equal(new_o, old_od)


def test_revision_helpers_reject_both_names(panel):
    res = BacktestResults({})
    for fn in (res.analyze_revision_magnitude, res.detect_revision_outliers):
        with pytest.raises(TypeError, match="date_column"):
            fn(panel, "as_of", "date", date_col="date")
        with pytest.raises(TypeError, match="group_col"):
            fn(panel, "as_of", "date", group_col="g", group_by="g")


# ------------------------------------------------------------------ result classes


def test_results_constructors_take_date_column_and_keep_the_attribute():
    assert _call_quiet(BacktestResults, {}, None, "obs").date_col == "obs"
    assert _call_quiet(BacktestResults, {}).date_col == "date"
    assert _call_deprecated(BacktestResults, "date_column", {}, date_col="obs").date_col == "obs"
    with pytest.raises(TypeError, match="date_column"):
        BacktestResults({}, None, "obs", date_col="obs")

    grouped = _call_quiet(BacktestResultsGrouped, {}, "g", [], None, "obs")
    assert grouped.date_col == "obs"
    old = _call_deprecated(BacktestResultsGrouped, "date_column", {}, "g", [], date_col="obs")
    assert old.date_col == "obs"
    with pytest.raises(TypeError, match="date_column"):
        BacktestResultsGrouped({}, "g", [], None, "obs", date_col="obs")


def test_plot_forecast_vs_actual_rejects_both_date_names():
    pytest.importorskip("plotly")
    from py_backtest.visualizations.backtest_plots import plot_forecast_vs_actual

    with pytest.raises(TypeError, match="date_column"):
        plot_forecast_vs_actual(BacktestResults({}), "w", date_column="d", date_col="d")


# --------------------------------------------------------------------------- AC4


def test_hybrid_ts_workflowset_names():
    new = _call_quiet(hybrid_ts_workflowset, "y ~ x", date_column="date")
    old = _call_deprecated(hybrid_ts_workflowset, "date_column", "y ~ x", date_col="date")
    assert sorted(new.workflows) == sorted(old.workflows)
    assert sorted(_call_quiet(hybrid_ts_workflowset, "y ~ x", "date").workflows) == sorted(
        new.workflows
    )
    with pytest.raises(TypeError, match="date_column"):
        hybrid_ts_workflowset("y ~ x", date_column="date", date_col="date")
    with pytest.raises(TypeError, match="date_column"):
        hybrid_ts_workflowset("y ~ x")


def test_workflowset_from_template_names():
    new = _call_quiet(workflowset_from_template, "hybrid_ts", "y ~ x", date_column="date")
    old = _call_deprecated(
        workflowset_from_template, "date_column", "hybrid_ts", "y ~ x", date_col="date"
    )
    assert sorted(new.workflows) == sorted(old.workflows)
    with pytest.raises(TypeError, match="date_column"):
        workflowset_from_template("hybrid_ts", "y ~ x", date_column="date", date_col="date")
    with pytest.raises(ValueError, match="date_column"):
        workflowset_from_template("hybrid_ts", "y ~ x")
