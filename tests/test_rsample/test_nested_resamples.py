"""Tests for py_rsample.nested: outer x inner nested resampling design (gap 1)."""

import ast
import dataclasses
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from py_rsample import (
    NestedDesignError,
    NestedResamples,
    ResampleAudit,
    RSplit,
    Split,
    nested_resamples,
    purged_cv,
    sliding_window,
    time_series_cv,
    training,
    vfold_cv,
)
from py_rsample.sliding import SlidingResamples

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ts_df():
    rng = np.random.default_rng(0)
    n = 240
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x": rng.normal(size=n),
            "y": np.cumsum(rng.normal(size=n)),
        }
    )


@pytest.fixture
def vf_df():
    rng = np.random.default_rng(1)
    n = 150
    return pd.DataFrame(
        {"x1": rng.normal(size=n), "x2": rng.normal(size=n), "y": rng.normal(size=n)}
    )


OUTER_TS = dict(date_column="date", initial=120, assess=20, slice_limit=3)
INNER_TS = dict(date_column="date", initial=80, assess=10, slice_limit=4)
OUTER_SW = dict(lookback=119, assess_stop=20, step=40)
OUTER_VF = dict(v=5, seed=1)
INNER_VF = dict(v=4, seed=2)


def _pairings(ts_df, vf_df):
    return [
        ("ts_x_ts", ts_df, time_series_cv, OUTER_TS, time_series_cv, INNER_TS),
        ("sw_x_ts", ts_df, sliding_window, OUTER_SW, time_series_cv, INNER_TS),
        ("vf_x_vf", vf_df, vfold_cv, OUTER_VF, vfold_cv, INNER_VF),
    ]


def _ts_nested(ts_df, **kw):
    return nested_resamples(
        ts_df,
        outside=time_series_cv,
        outside_args=OUTER_TS,
        inside=time_series_cv,
        inside_args=INNER_TS,
        date_column="date",
        **kw,
    )


def _with_split(rset, i, **changes):
    """Copy of an rset (TimeSeriesCV) list with split i replaced."""
    import copy

    new = copy.copy(rset)
    splits = list(rset.splits)
    sp = splits[i].split
    splits[i] = RSplit(dataclasses.replace(sp, **changes))
    new.splits = splits
    return new


# ---------------------------------------------------------------------------
# 1 + 2. Remap equivalence and containment
# ---------------------------------------------------------------------------


def test_remap_equivalence_all_pairings(ts_df, vf_df):
    for name, df, outside, oargs, inside, iargs in _pairings(ts_df, vf_df):
        nr = nested_resamples(
            df, outside=outside, outside_args=oargs, inside=inside, inside_args=iargs
        )
        hand_outer = outside(df, **oargs)
        assert len(nr) == len(hand_outer), name
        for (outer_split, inner_rset), hand_split in zip(nr, hand_outer):
            hand_inner = inside(training(hand_split), **iargs)
            assert len(inner_rset) == len(hand_inner), name
            for rs, hrs in zip(inner_rset, hand_inner):
                assert rs.split.data is df
                assert rs.split.id == hrs.split.id
                pd.testing.assert_frame_equal(rs.training(), hrs.training())
                pd.testing.assert_frame_equal(rs.testing(), hrs.testing())
                pd.testing.assert_frame_equal(
                    df.iloc[rs.split.in_id].reset_index(drop=True),
                    training(hand_split).iloc[hrs.split.in_id].reset_index(drop=True),
                )


def test_containment_property_all_pairings(ts_df, vf_df):
    for name, df, outside, oargs, inside, iargs in _pairings(ts_df, vf_df):
        nr = nested_resamples(
            df, outside=outside, outside_args=oargs, inside=inside, inside_args=iargs
        )
        for outer_split, inner_rset in nr:
            o_in = set(outer_split.split.in_id.tolist())
            o_out = set(outer_split.split.out_id.tolist())
            for rs in inner_rset:
                ids = set(rs.split.in_id.tolist()) | set(rs.split.out_id.tolist())
                assert ids <= o_in, name
                assert not (ids & o_out), name
                assert not (set(rs.split.in_id.tolist()) & set(rs.split.out_id.tolist()))


def test_object_surface(ts_df):
    nr = _ts_nested(ts_df)
    assert isinstance(nr, NestedResamples)
    assert nr.data is ts_df
    assert len(nr) == 3
    assert nr.outer_ids == ["Slice001", "Slice002", "Slice003"]
    assert len(nr.inner) == 3
    assert nr.inside_spec["constructor"] == "time_series_cv"
    assert nr.inside_spec["kwargs"] == INNER_TS
    assert nr.inner_for("Slice002") is nr.inner[1]
    with pytest.raises(KeyError):
        nr.inner_for("Slice999")
    with pytest.raises(dataclasses.FrozenInstanceError):
        nr.data = ts_df
    # inner rset keeps its type
    assert type(nr.inner[0]).__name__ == "TimeSeriesCV"
    audit = nr.audit()
    assert isinstance(audit, ResampleAudit)
    assert audit.ok


def test_prebuilt_outer_rset_accepted(ts_df):
    outer = time_series_cv(ts_df, **OUTER_TS)
    nr = nested_resamples(ts_df, outside=outer, inside=time_series_cv, inside_args=INNER_TS)
    assert nr.outer is outer
    assert len(nr) == 3


# ---------------------------------------------------------------------------
# 3. Refusals name the offender
# ---------------------------------------------------------------------------


def test_refuse_duplicate_outer_ids(ts_df):
    outer = time_series_cv(ts_df, **OUTER_TS)
    outer = _with_split(outer, 1, id="Slice001")
    with pytest.raises(NestedDesignError, match="duplicate_outer_ids") as exc:
        nested_resamples(ts_df, outside=outer, inside=time_series_cv, inside_args=INNER_TS)
    assert "Slice001" in str(exc.value)


def test_refuse_inner_in_outer_assessment(ts_df):
    nr = _ts_nested(ts_df)
    outer_out = nr.outer.splits[0].split.out_id
    bad_inner0 = _with_split(nr.inner[0], 2, out_id=outer_out[:5].copy())
    bad = dataclasses.replace(nr, inner=[bad_inner0] + list(nr.inner[1:]))
    with pytest.raises(NestedDesignError, match="inner_containment") as exc:
        bad.check()
    msg = str(exc.value)
    assert "(Slice001, Slice003)" in msg
    assert "assessment" in msg
    # audit never raises, reports the same finding
    audit = bad.audit()
    assert not audit.ok
    assert "inner_containment" in set(audit.to_dataframe()["code"])


def _overlapping_inside(frame, **kw):
    rset = time_series_cv(frame, **kw)
    sp = rset.splits[1].split
    return _with_split(rset, 1, out_id=np.concatenate([[sp.in_id[-1]], sp.out_id]))


def test_refuse_inner_overlap(ts_df):
    with pytest.raises(NestedDesignError, match="inner_overlap") as exc:
        nested_resamples(
            ts_df,
            outside=time_series_cv,
            outside_args=OUTER_TS,
            inside=_overlapping_inside,
            inside_args=INNER_TS,
        )
    msg = str(exc.value)
    for k in ("Slice001", "Slice002", "Slice003"):
        assert f"({k}, Slice002)" in msg


def test_refuse_nan_index(ts_df):
    outer = time_series_cv(ts_df, **OUTER_TS)
    in_id = outer.splits[2].split.in_id.astype(float)
    in_id[3] = np.nan
    outer = _with_split(outer, 2, in_id=in_id)
    with pytest.raises(NestedDesignError, match="outer_index_shape") as exc:
        nested_resamples(ts_df, outside=outer, inside=time_series_cv, inside_args=INNER_TS)
    assert "Slice003" in str(exc.value)
    assert "NaN" in str(exc.value)


def test_refuse_empty_assessment(ts_df):
    outer = time_series_cv(ts_df, **OUTER_TS)
    outer = _with_split(outer, 0, out_id=np.array([], dtype=np.int64))
    with pytest.raises(NestedDesignError, match="outer_index_shape") as exc:
        nested_resamples(ts_df, outside=outer, inside=time_series_cv, inside_args=INNER_TS)
    assert "Slice001" in str(exc.value)
    assert "empty" in str(exc.value)


def test_refuse_inner_out_of_range_index(ts_df):
    def inside(frame, **kw):
        rset = time_series_cv(frame, **kw)
        return _with_split(rset, 0, out_id=np.array([len(frame) + 5]))

    with pytest.raises(NestedDesignError, match="inner_index_shape") as exc:
        nested_resamples(
            ts_df,
            outside=time_series_cv,
            outside_args=OUTER_TS,
            inside=inside,
            inside_args=INNER_TS,
        )
    assert "(Slice001, Slice001)" in str(exc.value)


def test_refuse_outer_built_on_other_frame(ts_df):
    other = ts_df.assign(y=ts_df["y"] + 1.0)
    outer = time_series_cv(other, **OUTER_TS)
    with pytest.raises(NestedDesignError, match="another frame"):
        nested_resamples(ts_df, outside=outer, inside=time_series_cv, inside_args=INNER_TS)
    # an equal copy with the same index is accepted
    nr = nested_resamples(
        ts_df,
        outside=time_series_cv(ts_df.copy(), **OUTER_TS),
        inside=time_series_cv,
        inside_args=INNER_TS,
    )
    assert len(nr) == 3


def test_refuse_duplicate_index_labels(ts_df):
    df = ts_df.copy()
    df.index = [0, 0] + list(range(2, len(df)))
    with pytest.raises(NestedDesignError, match="duplicate_index_labels"):
        nested_resamples(
            df,
            outside=time_series_cv,
            outside_args=OUTER_TS,
            inside=time_series_cv,
            inside_args=INNER_TS,
        )


def test_refuse_too_few_inner_splits(ts_df):
    with pytest.raises(NestedDesignError, match="inner_too_few_splits") as exc:
        nested_resamples(
            ts_df,
            outside=time_series_cv,
            outside_args=OUTER_TS,
            inside=time_series_cv,
            inside_args=dict(INNER_TS, slice_limit=1),
        )
    assert "Slice002" in str(exc.value)


def test_refuse_unsupported_design(ts_df):
    with pytest.raises(NestedDesignError, match="unsupported"):
        nested_resamples(
            ts_df,
            outside=purged_cv,
            outside_args=dict(v=4),
            inside=time_series_cv,
            inside_args=INNER_TS,
        )


def test_refuse_inner_built_on_filtered_frame(ts_df):
    df = ts_df.copy()
    df.loc[[5, 30], "y"] = np.nan
    with pytest.raises(NestedDesignError, match="analysis frame"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nested_resamples(
                df,
                outside=time_series_cv,
                outside_args=OUTER_TS,
                inside=time_series_cv,
                inside_args=dict(INNER_TS, target="y"),
            )


# ---------------------------------------------------------------------------
# 4. validate="warn" / "off"
# ---------------------------------------------------------------------------


def _nested_warnings(record):
    return [w for w in record if issubclass(w.category, UserWarning) and "nested" in str(w.message)]


def test_warn_mode_one_warning_per_refusal(ts_df):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        nr = nested_resamples(
            ts_df,
            outside=time_series_cv,
            outside_args=OUTER_TS,
            inside=_overlapping_inside,
            inside_args=INNER_TS,
            validate="warn",
        )
    ws = _nested_warnings(rec)
    assert len(ws) == 1
    assert "inner_overlap" in str(ws[0].message)
    assert len(nr) == 3

    df = ts_df.copy()
    df.index = [0, 0] + list(range(2, len(df)))
    outer = _with_split(time_series_cv(df, **OUTER_TS), 1, id="Slice001")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        nested_resamples(
            df, outside=outer, inside=time_series_cv, inside_args=INNER_TS, validate="warn"
        )
    codes = sorted(
        c
        for w in _nested_warnings(rec)
        for c in ("duplicate_index_labels", "duplicate_outer_ids")
        if c in str(w.message)
    )
    assert len(_nested_warnings(rec)) == 2
    assert codes == ["duplicate_index_labels", "duplicate_outer_ids"]


def test_warn_mode_drops_unusable_outer_split(ts_df):
    outer = time_series_cv(ts_df, **OUTER_TS)
    outer = _with_split(outer, 0, out_id=np.array([], dtype=np.int64))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        nr = nested_resamples(
            ts_df, outside=outer, inside=time_series_cv, inside_args=INNER_TS, validate="warn"
        )
    assert len(_nested_warnings(rec)) == 1
    assert nr.outer_ids == ["Slice002", "Slice003"]
    assert len(nr.inner) == 2


def test_off_mode_silent(ts_df):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        nr = nested_resamples(
            ts_df,
            outside=time_series_cv,
            outside_args=OUTER_TS,
            inside=_overlapping_inside,
            inside_args=INNER_TS,
            validate="off",
        )
    assert _nested_warnings(rec) == []
    assert len(nr) == 3


def test_invalid_validate_value(ts_df):
    with pytest.raises(ValueError, match="validate"):
        _ts_nested(ts_df, validate="loud")


# ---------------------------------------------------------------------------
# 5. TS ordering
# ---------------------------------------------------------------------------


def test_ts_ordering_passes_with_lag(ts_df):
    nr = nested_resamples(
        ts_df,
        outside=time_series_cv,
        outside_args=dict(OUTER_TS, lag=3),
        inside=time_series_cv,
        inside_args=dict(INNER_TS, lag=3, initial=70),
        date_column="date",
    )
    assert len(nr) == 3
    assert nr.audit().ok
    for outer_split, inner_rset in nr:
        assert outer_split.split.out_id.min() - outer_split.split.in_id.max() == 4


def test_ts_ordering_fails_when_assessment_precedes_training(ts_df):
    def swapped(frame, **kw):
        rset = time_series_cv(frame, **kw)
        sp = rset.splits[0].split
        return _with_split(rset, 0, in_id=sp.out_id.copy(), out_id=sp.in_id.copy())

    with pytest.raises(NestedDesignError, match="ts_order") as exc:
        nested_resamples(
            ts_df,
            outside=time_series_cv,
            outside_args=OUTER_TS,
            inside=swapped,
            inside_args=INNER_TS,
            date_column="date",
        )
    assert "(Slice001, Slice001)" in str(exc.value)
    # without date_column the ordering check does not run
    nr = nested_resamples(
        ts_df, outside=time_series_cv, outside_args=OUTER_TS, inside=swapped, inside_args=INNER_TS
    )
    assert len(nr) == 3


def test_date_column_missing_raises(ts_df):
    with pytest.raises(ValueError, match="not found"):
        nested_resamples(
            ts_df,
            outside=time_series_cv,
            outside_args=OUTER_TS,
            inside=time_series_cv,
            inside_args=INNER_TS,
            date_column="when",
        )


# ---------------------------------------------------------------------------
# 6. Pairing warning
# ---------------------------------------------------------------------------


def test_ts_outer_vfold_inner_warns(ts_df):
    with pytest.warns(UserWarning, match="future rows"):
        nr = nested_resamples(
            ts_df,
            outside=time_series_cv,
            outside_args=OUTER_TS,
            inside=vfold_cv,
            inside_args=INNER_VF,
            date_column="date",
        )
    assert type(nr.inner[0]).__name__ == "VFoldCV"


def test_vfold_x_vfold_no_warning(vf_df):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        nested_resamples(
            vf_df, outside=vfold_cv, outside_args=OUTER_VF, inside=vfold_cv, inside_args=INNER_VF
        )
    assert [w for w in rec if issubclass(w.category, UserWarning)] == []


def test_sliding_inner_kept_as_sliding(ts_df):
    nr = nested_resamples(
        ts_df,
        outside=time_series_cv,
        outside_args=OUTER_TS,
        inside=sliding_window,
        inside_args=dict(lookback=59, assess_stop=10, step=20),
        date_column="date",
    )
    assert isinstance(nr.inner[0], SlidingResamples)
    assert nr.inner[0].kind == "sliding_window"
    assert all(rs.split.data is ts_df for rs in nr.inner[0])


# ---------------------------------------------------------------------------
# 7. describe()
# ---------------------------------------------------------------------------


def test_describe_counts(ts_df):
    nr = _ts_nested(ts_df)
    d = nr.describe()
    assert len(d) == sum(len(i) for i in nr.inner) == 12
    for col in (
        "outer_id",
        "inner_id",
        "n_outer_analysis",
        "n_outer_assess",
        "n_analysis",
        "n_assess",
        "analysis_start",
        "analysis_end",
        "assess_start",
        "assess_end",
    ):
        assert col in d.columns
    for _, row in d.iterrows():
        k = int(row["outer_id"][-3:]) - 1
        j = int(row["inner_id"][-3:]) - 1
        assert row["n_outer_analysis"] == 120 + 20 * k
        assert row["n_outer_assess"] == 20
        assert row["n_analysis"] == 80 + 10 * j
        assert row["n_assess"] == 10
        assert row["n_analysis"] + row["n_assess"] <= row["n_outer_analysis"]
        assert row["analysis_end"] < row["assess_start"]


# ---------------------------------------------------------------------------
# 8. Architecture
# ---------------------------------------------------------------------------


def test_nested_module_imports_no_higher_layer():
    import py_rsample.nested as mod

    tree = ast.parse(inspect.getsource(mod))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    for banned in ("py_tune", "py_workflows", "py_workflowsets", "py_parsnip", "py_recipes"):
        assert not any(n == banned or n.startswith(banned + ".") for n in names), banned


def test_exports():
    import py_rsample

    for name in ("nested_resamples", "NestedResamples", "NestedDesignError"):
        assert name in py_rsample.__all__
    assert issubclass(NestedDesignError, ValueError)
    assert "not nested" in py_rsample.time_series_nested_cv.__doc__


def test_sliding_index_outer_x_sliding_period_inner(ts_df):
    from py_rsample import sliding_index, sliding_period

    nr = nested_resamples(
        ts_df,
        outside=sliding_index,
        outside_args=dict(index="date", lookback=119, assess_stop=20, step=50),
        inside=sliding_period,
        inside_args=dict(index="date", period="month", lookback=1, assess_stop=1),
        date_column="date",
    )
    hand_outer = sliding_index(ts_df, "date", lookback=119, assess_stop=20, step=50)
    assert len(nr) == len(hand_outer) >= 2
    for (outer_split, inner), hand_split in zip(nr, hand_outer):
        hand_inner = sliding_period(
            training(hand_split), "date", "month", lookback=1, assess_stop=1
        )
        assert len(inner) == len(hand_inner) >= 2
        for rs, hrs in zip(inner, hand_inner):
            pd.testing.assert_frame_equal(rs.training(), hrs.training())
            pd.testing.assert_frame_equal(rs.testing(), hrs.testing())
            assert set(rs.split.out_id.tolist()) <= set(outer_split.split.in_id.tolist())
    assert nr.audit().ok
