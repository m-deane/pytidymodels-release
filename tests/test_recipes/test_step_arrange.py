"""Golden fixture for recipes::step_arrange (preprocessing-01).

Arrange by date, then id. Ties on both keys keep the incoming row order.
The same keys sort a later bake; the step does not replay a stored permutation.
"""

import pandas as pd
import pytest

from py_recipes import desc, recipe
from py_recipes.steps.arrange import PreparedStepArrange, StepArrange


def golden_arrange_frame():
    """Five rows. Two share date and id, so the stable-sort rule is visible."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2024-01-02",
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-03",
                ]
            ),
            "id": [2, 2, 1, 1, 1],
            "y": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )


GOLDEN_ORDER = [
    ("2024-01-01", 1, 30.0, 2),
    ("2024-01-01", 1, 40.0, 3),
    ("2024-01-01", 2, 20.0, 1),
    ("2024-01-02", 2, 10.0, 0),
    ("2024-01-03", 1, 50.0, 4),
]


def _rows(frame):
    out = []
    for idx, row in frame.iterrows():
        out.append(
            (
                pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                int(row["id"]),
                float(row["y"]),
                int(idx),
            )
        )
    return out


def test_golden_arrange_date_then_id_after_bake():
    """preprocessing-01 golden fixture: date then id, stable on the (date, id) tie."""
    data = golden_arrange_frame()
    fitted = recipe(data, "y ~ .").step_arrange("date", "id").prep(data)
    baked = fitted.bake(data)

    assert _rows(baked) == GOLDEN_ORDER
    assert list(baked.columns) == ["date", "id", "y"]
    assert len(baked) == len(data)


def test_golden_arrange_also_sorts_new_data():
    """Bake sorts the frame it is given. It does not reuse the training permutation."""
    train = golden_arrange_frame()
    fitted = recipe(train, "y ~ .").step_arrange(["date", "id"]).prep(train)
    new_data = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-02-02", "2024-02-01", "2024-02-01"]),
            "id": [1, 2, 1],
            "y": [1.0, 2.0, 3.0],
        }
    )
    baked = fitted.bake(new_data)
    assert _rows(baked) == [
        ("2024-02-01", 1, 3.0, 2),
        ("2024-02-01", 2, 2.0, 1),
        ("2024-02-02", 1, 1.0, 0),
    ]


def test_prep_orders_training_for_later_steps():
    """juice() is the training frame after every prep bake, including arrange."""
    data = golden_arrange_frame()
    fitted = recipe(data, "y ~ .").step_arrange("date", "id").prep(data)
    assert _rows(fitted.juice()) == GOLDEN_ORDER


def test_desc_and_ascending_false():
    data = golden_arrange_frame()
    by_desc = recipe(data, "y ~ .").step_arrange(desc("date"), "id").prep(data).bake(data)
    assert [row[0] for row in _rows(by_desc)] == [
        "2024-01-03",
        "2024-01-02",
        "2024-01-01",
        "2024-01-01",
        "2024-01-01",
    ]
    assert _rows(by_desc)[2:] == GOLDEN_ORDER[:3]

    by_flag = recipe(data, "y ~ .").step_arrange(["y"], ascending=False).prep(data).bake(data)
    assert [row[2] for row in _rows(by_flag)] == [50.0, 40.0, 30.0, 20.0, 10.0]


def test_expression_key_and_missing_values_sort_last():
    data = pd.DataFrame(
        {
            "id": [2, 1, 2, 1],
            "y": [1.0, 2.0, 3.0, 4.0],
            "note": ["b", None, "a", "a"],
        }
    )
    by_expr = (
        recipe(data, "y ~ .")
        .step_arrange(lambda frame: 1.0 / frame["id"], "y")
        .prep(data)
        .bake(data)
    )
    assert list(by_expr["y"]) == [1.0, 3.0, 2.0, 4.0]

    by_note = recipe(data, "y ~ .").step_arrange("note", "id").prep(data).bake(data)
    assert list(by_note["note"])[:3] == ["a", "a", "b"]
    assert pd.isna(by_note["note"].iloc[-1])


def test_missing_column_and_empty_keys_raise():
    data = golden_arrange_frame()
    with pytest.raises(ValueError, match="not in data"):
        recipe(data, "y ~ .").step_arrange("missing").prep(data)
    with pytest.raises(ValueError, match="at least one"):
        StepArrange().prep(data)


def test_prepared_step_is_the_arrange_class():
    data = golden_arrange_frame()
    fitted = recipe(data, "y ~ .").step_arrange("date", "id").prep(data)
    assert isinstance(fitted.steps[0], PreparedStepArrange)
    assert StepArrange.is_supervised is False
