"""Grouped model ids keep the caller's order and accept one id string.

Both dashboard callback modules re-export the same helper. A multi-select
that names wflow_b before wflow_a must come back in that order, including
across processes. One id passed as a string is one id, not a character loop.
"""

from py_visualize.dash.callbacks.model_comparison_cb import (
    transform_model_ids_for_grouped_analysis as from_comparison,
)
from py_visualize.dash.callbacks.model_details_cb import (
    transform_model_ids_for_grouped_analysis as from_details,
)

IDS = [
    "wflow_b | east | linear_reg",
    "wflow_a | west | ridge",
    "wflow_b | west | linear_reg",
]
EXPECTED = ["wflow_b | ALL | linear_reg", "wflow_a | ALL | ridge"]


def test_comparison_helper_keeps_first_seen_order():
    assert from_comparison(IDS) == EXPECTED


def test_details_helper_keeps_first_seen_order():
    assert from_details(IDS) == EXPECTED


def test_both_callback_modules_agree():
    assert from_comparison(IDS) == from_details(IDS) == EXPECTED


def test_comparison_helper_accepts_one_id_string():
    assert from_comparison("wflow_b | east | linear_reg") == ["wflow_b | ALL | linear_reg"]


def test_details_helper_accepts_one_id_string():
    assert from_details("wflow_b | east | linear_reg") == ["wflow_b | ALL | linear_reg"]


def test_falsy_input_is_unchanged():
    assert from_comparison(None) is None
    assert from_comparison([]) == []
    assert from_details(None) is None


def test_all_and_missing_ids_are_kept_in_place():
    got = from_comparison(["All", "wflow_b | east | linear_reg", None, "All"])
    assert got == ["All", "wflow_b | ALL | linear_reg", None]
