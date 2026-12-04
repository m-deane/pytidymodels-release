"""A per-workflow param_info dict that omits a workflow must not hand it the whole dict."""

import pytest

from py_workflowsets.tune_fanout import _build_tune_work_items


def test_unkeyed_workflow_gets_empty_param_info_and_warning():
    workflows = {"wf_a": object(), "wf_b": object()}
    param_info = {"wf_a": {"penalty": {"range": (0.0, 1.0)}}}
    with pytest.warns(UserWarning, match="wf_b"):
        items = _build_tune_work_items(workflows, resamples="rs", param_info=param_info)
    by_id = {item[0]: item[3] for item in items}
    assert by_id["wf_a"] == {"penalty": {"range": (0.0, 1.0)}}
    assert by_id["wf_b"] == {}


def test_shared_param_info_is_still_broadcast_without_warning():
    import warnings

    workflows = {"wf_a": object(), "wf_b": object()}
    shared = {"penalty": {"range": (0.0, 1.0)}}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        items = _build_tune_work_items(workflows, resamples="rs", param_info=shared)
    assert all(item[3] == shared for item in items)
