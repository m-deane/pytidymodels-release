"""last_fit on an InitialValidationSplit.

tune::prepare_validation_split:

* add_validation_set=False drops the validation rows. They are neither the
  analysis set nor the assessment set.
* add_validation_set=True analyzes c(train_id, val_id), unsorted across the
  two roles, and assesses the test complement.
* Test rows are never in the analysis set. Lag history is the analysis tail.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_rsample import (
    InitialValidationSplit,
    initial_validation_time_split,
    validation_set,
)
from py_tune import last_fit
from py_workflows import workflow


def _series(n=10):
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "y": np.arange(1, n + 1, dtype=float),
        }
    )


def _lag_workflow(data):
    rec = recipe("y ~ .", data).step_lag(lags=[1]).step_naomit()
    return workflow().add_recipe(rec).add_model(linear_reg())


def _time_split():
    """10 rows, prop (0.6, 0.2) -> train 6, validation 2, test 2."""
    data = _series()
    split = initial_validation_time_split(data, prop=(0.6, 0.2), date_column="date")
    assert len(split.train_id) == 6
    assert len(split.val_id) == 2
    assert len(split.test_id) == 2
    assert split.training()["y"].tolist() == [1, 2, 3, 4, 5, 6]
    assert split.validation()["y"].tolist() == [7, 8]
    assert split.testing()["y"].tolist() == [9, 10]
    return split


def test_validation_rows_stay_out_when_the_flag_is_false():
    split = _time_split()
    results = last_fit(_lag_workflow(split.data), split, add_validation_set=False)

    trained = results.extract_workflow()._raw_training_data
    assert trained["y"].tolist() == [1, 2, 3, 4, 5, 6]
    assert results.analysis_n == 6
    assert results.assessment_n == 2
    preds = results.collect_predictions()
    assert preds["y"].tolist() == [9, 10]
    # Analysis tail is 6, so the first test lag is 6 (prediction 7), not the
    # validation value 8 and not the test value 9.
    assert preds[".pred"].to_numpy() == pytest.approx([7.0, 10.0])
    assert set(trained["y"]).isdisjoint(split.testing()["y"])
    assert set(trained["y"]).isdisjoint(split.validation()["y"])


def test_validation_rows_join_analysis_and_test_stays_out():
    split = _time_split()
    results = last_fit(_lag_workflow(split.data), split, add_validation_set=True)

    trained = results.extract_workflow()._raw_training_data
    assert trained["y"].tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert results.analysis_n == 8
    assert results.assessment_n == 2
    preds = results.collect_predictions()
    assert preds["y"].tolist() == [9, 10]
    assert preds[".row"].tolist() == [8, 9]
    # Analysis tail is the last validation row (8), so the first test
    # prediction is 9. The test value 9 is not in the fitted rows.
    assert preds[".pred"].to_numpy() == pytest.approx([9.0, 10.0])
    assert set(trained["y"]).isdisjoint({9.0, 10.0})


def test_interleaved_validation_keeps_train_then_val_order():
    """c(train_id, val_id) is not sorted, so the analysis tail is the last val row."""
    data = pd.DataFrame({"y": np.arange(1, 7, dtype=float)})
    split = InitialValidationSplit(
        data=data,
        train_id=np.array([0, 1, 4]),
        val_id=np.array([2, 3]),
        test_id=np.array([5]),
        prop=(0.5, 0.33),
    )
    results = last_fit(_lag_workflow(data), split, add_validation_set=True)
    trained = results.extract_workflow()._raw_training_data
    assert trained["y"].tolist() == [1, 2, 5, 3, 4]
    assert results.collect_predictions()["y"].tolist() == [6.0]
    assert results.assessment_n == 1
    assert 6.0 not in set(trained["y"])


def test_validation_set_cannot_carry_the_flag():
    split = _time_split()
    held = validation_set(split)
    wf = workflow().add_formula("y ~ date").add_model(linear_reg())
    with pytest.raises(TypeError, match="already dropped the test rows"):
        last_fit(wf, held, add_validation_set=True)
