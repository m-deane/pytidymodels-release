"""Regression tests for F-012: NestedModelFit.extract_outputs() date recovery.

F-012: the date-recovery fallback in ``NestedModelFit.extract_outputs()`` was
gated on ``group_fit.molded`` — an attribute that ``ModelFit`` never defines
(it stores everything in ``fit_data`` / ``evaluation_data``). The branch was
therefore dead code, so nested outputs could silently lack a 'date' column.

The fix gates the fallback on the real source: the per-group ``ModelFit.fit_data``
dict, which stores the training frame (``original_training_data`` /
``training_data`` / ``_baked_training_data``) and optionally the date column
name under ``fit_data['date_col']`` (the same source predict()/conformal_predict()
use).
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg


@pytest.fixture
def grouped_ts_data():
    """Two groups of dated time-series rows with one numeric predictor."""
    np.random.seed(7)
    dates = pd.date_range("2021-01-01", periods=30, freq="D")
    rows = []
    for group in ["A", "B"]:
        for d in dates:
            rows.append(
                {
                    "date": d,
                    "group": group,
                    "x1": np.random.randn(),
                    "y": np.random.randn() * 5 + 20,
                }
            )
    return pd.DataFrame(rows)


def test_nested_extract_outputs_has_date_column(grouped_ts_data):
    """Nested extract_outputs() includes a populated 'date' column."""
    nested = linear_reg().fit_nested(grouped_ts_data, "y ~ x1", group_col="group")

    outputs, _, _ = nested.extract_outputs()

    assert "date" in outputs.columns
    assert outputs["date"].notna().any()


def test_nested_extract_outputs_date_per_group(grouped_ts_data):
    """Each group's training rows carry non-null dates in the outputs."""
    nested = linear_reg().fit_nested(grouped_ts_data, "y ~ x1", group_col="group")

    outputs, _, _ = nested.extract_outputs()

    assert "date" in outputs.columns
    train_rows = outputs[outputs["split"] == "train"]
    per_group_ok = train_rows.groupby("group")["date"].apply(lambda s: s.notna().all())
    assert per_group_ok.all(), per_group_ok.to_dict()


def test_nested_extract_outputs_fit_data_fallback(grouped_ts_data):
    """The fit_data fallback (formerly dead group_fit.molded code) recovers dates.

    We disable the primary ``group_train_data`` path by stripping its 'date'
    column, forcing date recovery through the per-group ``fit_data`` fallback.
    With the old ``group_fit.molded`` gate this branch never executed and the
    'date' column would be absent / all-NaN.
    """
    nested = linear_reg().fit_nested(grouped_ts_data, "y ~ x1", group_col="group")

    # The per-group ModelFit must NOT expose a `molded` attribute (the old gate),
    # confirming why the previous fallback was dead code.
    a_fit = next(iter(nested.group_fits.values()))
    assert not hasattr(a_fit, "molded")
    # The real source — fit_data with a dated training frame — is present.
    assert isinstance(a_fit.fit_data, dict)

    # Sabotage the primary path so only the fit_data fallback can supply dates.
    for grp in list(nested.group_train_data.keys()):
        nested.group_train_data[grp] = nested.group_train_data[grp].drop(columns=["date"])

    outputs, _, _ = nested.extract_outputs()

    assert "date" in outputs.columns
    train_rows = outputs[outputs["split"] == "train"]
    per_group_ok = train_rows.groupby("group")["date"].apply(lambda s: s.notna().all())
    assert per_group_ok.all(), per_group_ok.to_dict()
