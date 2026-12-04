"""Global fits with a group column and the five advanced CV types.

Since #383 nested fits split each group's rows; global fits now do the same and
union fold k across groups into full-panel indices (no whole-panel fallback).
"""

import pytest

from test_per_group_advanced_cv import CV_CONFIGS, GROUPS, _executor


# ---------------------------------------------------------------------------
# Global fits: per-group-derived folds unioned over the full panel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cv_type", list(CV_CONFIGS))
def test_global_per_group_splits_are_full_panel_unions(tmp_path, cv_type):
    ex = _executor(tmp_path, CV_CONFIGS[cv_type], fit_mode="global")
    per_group = ex._create_per_group_cv_splits(ex.data, "region")
    assert set(per_group) == set(GROUPS), "global fit must no longer fall back to {}"
    cv = per_group[GROUPS[0]]
    panel = cv.panel_data
    assert len(cv) >= 1
    for split in cv.splits:
        tr, te = split._split.in_id, split._split.out_id
        assert set(tr).isdisjoint(set(te))
        # folds are derived from every group's own rows, not one whole-panel split
        assert set(panel.iloc[te]["region"]) == set(GROUPS), cv_type
    assert not any(
        "whole-dataset split" in w for w in ex._run_warnings
    ), "the old whole-panel fallback warning must be gone"


@pytest.mark.parametrize("cv_type", list(CV_CONFIGS))
def test_global_fit_with_advanced_cv_reports_per_group_cv_metrics(tmp_path, cv_type):
    ex = _executor(tmp_path, CV_CONFIGS[cv_type], fit_mode="global")
    results = ex.execute()
    assert results.get("status") == "completed", results.get("workflow_errors")
    cv_rows = [r for r in (results.get("stats") or []) if str(r.get("split", "")).lower() == "cv"]
    assert cv_rows
    # per-group CV metrics: one set of cv rows for each group
    groups_seen = {r.get("group") for r in cv_rows if r.get("group") is not None}
    # A group whose training slice is too short for the splitter (east starts two
    # months late) is skipped with a run warning, not fatal; the others report.
    assert len(groups_seen) >= 2 and groups_seen <= set(GROUPS), (cv_type, groups_seen)
