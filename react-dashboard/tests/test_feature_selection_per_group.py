"""Per-group mode of the Feature Selection run (``per_group=true``).

Real child processes and real py_recipes steps, no mocks. The frame has two
groups: ``a`` drives ``y`` only in group A and ``b`` only in group B, so a
method that keeps strong features must keep a different column in each group
when each group's rows are selected on alone.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from api.routes import feature_selection as fs_route  # noqa: E402
from config import settings  # noqa: E402
from services import feature_selection_service as svc  # noqa: E402

FILE_ID = "fs_per_group_fixture"
OUTCOME = "y"
GROUP = "region"
PVALUE = {"step": "step_pvalue", "params": {}}
FAST = {"step": "step_select_variance_threshold", "params": {"threshold": 1e-6}}
GROUPED = {"step": "step_select_grouped", "params": {}}
BLOCKING = {
    "step": "step_select_stability",
    "params": {"n_bootstrap": 10_000_000},
}
#: Seconds allowed for child start-up (importing py_recipes) on a loaded machine.
STARTUP_SECONDS = 600.0
#: Seconds a cancelled run may take to return once the cancel request is answered.
CANCEL_SECONDS = 8.0


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(20261121)
    parts = []
    for label, n, driver in (("A", 120, "a"), ("B", 120, "b"), ("C", 12, "a")):
        cols = {name: rng.normal(size=n) for name in ("a", "b", "c")}
        y = 3.0 * cols[driver] + rng.normal(0.0, 0.5, size=n)
        parts.append(pd.DataFrame({GROUP: label, **cols, OUTCOME: y}))
    frame = pd.concat(parts, ignore_index=True)
    # Interleave the groups so a leak through row order would show.
    return frame.sample(frac=1.0, random_state=7).reset_index(drop=True)


@pytest.fixture
def client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    data_routes._data_cache[FILE_ID] = _frame()
    app = FastAPI()
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    try:
        yield TestClient(app)
    finally:
        with svc._LIVE_RUNS_LOCK:
            live = list(svc._LIVE_RUNS.values())
        for cancel in live:
            cancel.set()
        for child in _method_children():
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        with svc._LIVE_RUNS_LOCK:
            svc._LIVE_RUNS.clear()
        data_routes._data_cache.pop(FILE_ID, None)


def _method_children() -> list:
    found = []
    for child in psutil.Process().children(recursive=True):
        try:
            if child.status() != psutil.STATUS_ZOMBIE and "spawn_main" in " ".join(child.cmdline()):
                found.append(child)
        except psutil.NoSuchProcess:
            continue
    return found


def _wait_for(condition, what: str) -> None:
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError("timed out waiting for " + what)


def _run(client, methods, **extra):
    body = {
        "file_id": FILE_ID,
        "outcome": OUTCOME,
        "methods": methods,
        "group_column": GROUP,
        "per_group": True,
        "n_jobs": 2,
        **extra,
    }
    return client.post("/api/feature-selection/run", json=body)


def _by_group(payload):
    return {g["group"]: g for g in payload["groups"]}


def test_each_group_selects_on_its_own_rows(client):
    response = _run(client, [PVALUE])
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["per_group"] is True
    assert payload["group_column"] == GROUP
    assert payload["candidate_columns"] == ["a", "b", "c"]
    assert payload["groups_run"] == ["A", "B"]
    groups = _by_group(payload)
    a_result = groups["A"]["results"][0]
    b_result = groups["B"]["results"][0]
    assert a_result["status"] == "ok" and b_result["status"] == "ok"
    assert "a" in a_result["kept"] and "b" not in a_result["kept"]
    assert "b" in b_result["kept"] and "a" not in b_result["kept"]
    assert groups["A"]["n_rows_used"] == 120 and groups["B"]["n_rows_used"] == 120
    assert payload["n_rows_used"] == 240
    # Each group's consensus is built from that group's results alone.
    a_cons = {row["column"]: row for row in groups["A"]["consensus"]}
    assert a_cons["a"]["n_kept"] == 1 and a_cons["b"]["n_kept"] == 0
    # Cross-group: a and b are each kept in one of the two groups.
    cross = {row["column"]: row for row in payload["cross_group_consensus"]}
    assert cross["a"] == {"column": "a", "n_groups_kept": 1, "n_groups": 2, "kept_in": ["A"]}
    assert cross["b"] == {"column": "b", "n_groups_kept": 1, "n_groups": 2, "kept_in": ["B"]}
    # Pooled keys that do not belong to a per-group response are absent.
    assert "results" not in payload and "consensus" not in payload


def test_undersized_group_is_skipped_with_its_row_count(client):
    response = _run(client, [FAST])
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["min_group_rows"] == 30
    assert payload["groups_skipped"] == [
        {
            "group": "C",
            "n_rows": 12,
            "reason": "12 usable rows, fewer than the minimum of 30 per group",
        }
    ]
    assert "C" not in _by_group(payload)

    lowered = _run(client, [FAST], min_group_rows=10)
    assert lowered.status_code == 200, lowered.text
    assert lowered.json()["groups_run"] == ["A", "B", "C"]
    assert lowered.json()["groups_skipped"] == []


def test_groups_restricts_the_run(client):
    response = _run(client, [FAST], groups=["B"])
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["groups_run"] == ["B"]
    assert payload["groups_skipped"] == []
    assert [g["group"] for g in payload["groups"]] == ["B"]
    assert payload["n_rows_used"] == 120

    unknown = _run(client, [FAST], groups=["B", "Nowhere"])
    assert unknown.status_code == 422, unknown.text
    assert "Nowhere" in unknown.json()["detail"]


def test_group_column_steps_are_skipped_in_every_group(client):
    response = _run(client, [GROUPED, FAST])
    assert response.status_code == 200, response.text
    for group in response.json()["groups"]:
        grouped, fast = group["results"]
        assert grouped["step"] == "step_select_grouped"
        assert grouped["status"] == "skipped"
        assert grouped["error"] == "uses the group column; run it pooled"
        assert fast["status"] == "ok"


def test_stability_is_computed_per_group(client):
    response = _run(client, [PVALUE], stability_folds=3, min_group_rows=5, groups=["A", "C"])
    assert response.status_code == 200, response.text
    groups = _by_group(response.json())
    stab_a = {row["column"]: row for row in groups["A"]["stability"]}
    assert set(stab_a) == {"a", "b", "c"}
    assert all(row["n_folds"] == 3 for row in stab_a.values())
    assert stab_a["a"]["frequency"] == 1.0
    assert stab_a["b"]["n_selected"] < 3
    assert groups["A"]["stability_note"] is None
    # C (12 rows) has enough rows for 3 folds too.
    assert groups["C"]["stability"] is not None

    # Keep 6 of C's rows, fewer than 8 folds.
    data_routes._data_cache[FILE_ID] = _frame().pipe(
        lambda f: f[(f[GROUP] != "C") | (f.index.isin(f[f[GROUP] == "C"].index[:6]))]
    )
    small = _run(client, [FAST], stability_folds=8, min_group_rows=5, groups=["A", "C"])
    assert small.status_code == 200, small.text
    groups = _by_group(small.json())
    assert groups["C"]["n_rows_used"] == 6
    assert groups["C"]["stability"] is None
    assert groups["C"]["stability_note"] == (
        "Stability unavailable: this group has 6 usable rows, fewer than the 8 stability folds."
    )
    assert groups["C"]["results"][0]["status"] == "ok"
    assert groups["A"]["stability"] is not None


def test_cancel_stops_a_per_group_run(client):
    import threading

    run_id = "per-group-cancel-0001"
    holder = {}

    def _post():
        holder["response"] = _run(client, [BLOCKING], run_id=run_id, n_jobs=2)

    thread = threading.Thread(target=_post, daemon=True)
    thread.start()
    _wait_for(lambda: len(_method_children()) == 2, "both groups' method processes to start")
    cancelled_at = time.monotonic()
    assert client.post("/api/feature-selection/run/{0}/cancel".format(run_id)).status_code == 200
    thread.join(CANCEL_SECONDS)
    assert not thread.is_alive(), "the cancelled run did not return"
    assert time.monotonic() - cancelled_at < CANCEL_SECONDS
    payload = holder["response"].json()
    assert payload["per_group"] is True
    assert payload["cancelled"] is True
    for group in payload["groups"]:
        assert [r["status"] for r in group["results"]] == ["cancelled"]
    assert _method_children() == []
    assert svc._LIVE_RUNS == {}


def test_max_seconds_stops_a_per_group_run(client, monkeypatch):
    limit = 60.0
    monkeypatch.setattr(settings, "FEATURE_SELECTION_MAX_RUN_SECONDS", limit)
    started = time.monotonic()
    response = _run(client, [FAST, BLOCKING], n_jobs=4)
    elapsed = time.monotonic() - started
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["timed_out"] is True
    assert payload["cancelled"] is True
    for group in payload["groups"]:
        fast, blocking = group["results"]
        assert fast["status"] == "ok"
        assert blocking["status"] == "cancelled"
        assert "maximum run time of 60 seconds" in blocking["error"]
    assert any("maximum run time" in w for w in payload["warnings"])
    assert limit <= elapsed < limit + 30
    _wait_for(lambda: not _method_children(), "the stopped method processes to exit")


def test_pooled_response_is_unchanged(client):
    body = {
        "file_id": FILE_ID,
        "outcome": OUTCOME,
        "methods": [FAST],
        "group_column": GROUP,
    }
    response = client.post("/api/feature-selection/run", json=body)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert set(payload) == set(fs_route.RunResponse.model_fields)
    assert payload["n_rows_used"] == 252
    assert payload["results"][0]["status"] == "ok"
    # The same run through the service directly gives the same values.
    direct = svc.run_feature_selection(
        file_id=FILE_ID, outcome=OUTCOME, methods=[FAST], group_column=GROUP
    )
    assert fs_route.RunResponse(**direct).model_dump()["consensus"] == payload["consensus"]


def test_per_group_without_a_group_column_is_422(client):
    body = {"file_id": FILE_ID, "outcome": OUTCOME, "methods": [FAST], "per_group": True}
    response = client.post("/api/feature-selection/run", json=body)
    assert response.status_code == 422, response.text
    assert "group column" in response.json()["detail"]
    with pytest.raises(svc.FeatureSelectionError) as excinfo:
        svc.run_feature_selection(file_id=FILE_ID, outcome=OUTCOME, methods=[FAST], per_group=True)
    assert excinfo.value.status_code == 422


def test_groups_without_per_group_is_422(client):
    body = {
        "file_id": FILE_ID,
        "outcome": OUTCOME,
        "methods": [FAST],
        "group_column": GROUP,
        "groups": ["A"],
    }
    assert client.post("/api/feature-selection/run", json=body).status_code == 422


def test_groups_route_lists_usable_rows_per_group(client):
    frame = _frame()
    frame.loc[frame.index[:3], OUTCOME] = np.nan
    data_routes._data_cache[FILE_ID] = frame
    response = client.get(
        "/api/feature-selection/groups/{0}".format(FILE_ID),
        params={"group_column": GROUP, "outcome": OUTCOME},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    expected = frame[frame[OUTCOME].notna()][GROUP].value_counts()
    assert body["group_column"] == GROUP
    assert body["groups"] == [
        {"group": label, "n_rows": int(expected[label])} for label in ("A", "B", "C")
    ]
    assert body["n_missing_group"] == 0
    missing = client.get(
        "/api/feature-selection/groups/{0}".format(FILE_ID), params={"group_column": "nope"}
    )
    assert missing.status_code == 422


def test_a_run_over_the_task_limit_is_refused_before_any_process_starts(client, monkeypatch):
    """Groups x methods x (1 + folds) above FEATURE_SELECTION_MAX_PER_GROUP_TASKS is a 422.

    A tiny min_group_rows on a file with many groups would otherwise build one task
    payload per (group, method, fold) in the API process before running any of them.
    """
    rng = np.random.default_rng(1)
    n_groups = 40
    frame = pd.DataFrame(
        {
            GROUP: np.repeat(["g{0:02d}".format(i) for i in range(n_groups)], 3),
            "a": rng.normal(size=n_groups * 3),
            "b": rng.normal(size=n_groups * 3),
            OUTCOME: rng.normal(size=n_groups * 3),
        }
    )
    data_routes._data_cache[FILE_ID] = frame
    monkeypatch.setattr(settings, "FEATURE_SELECTION_MAX_PER_GROUP_TASKS", 100)
    started = []
    monkeypatch.setattr(svc, "_run_task", lambda *a, **k: started.append(a) or {})

    # 2 methods x 40 groups x (1 + 2 folds) = 240 > 100.
    refused = _run(client, [FAST, PVALUE], min_group_rows=1, stability_folds=2)
    assert refused.status_code == 422, refused.text
    detail = refused.json()["detail"]
    assert "240 method runs" in detail and "limit of 100" in detail
    assert started == []

    # The groups route reports the limit so the page can show it.
    listed = client.get(
        "/api/feature-selection/groups/{0}".format(FILE_ID), params={"group_column": GROUP}
    ).json()
    assert listed["max_tasks"] == 100


def test_skipped_groups_and_methods_do_not_count_toward_the_limit(client, monkeypatch):
    data_routes._data_cache[FILE_ID] = _frame()
    # A and B run (C has 12 rows, under 30); step_select_grouped is skipped in both:
    # 1 runnable method x 2 groups = 2 tasks, within a limit of 2.
    monkeypatch.setattr(settings, "FEATURE_SELECTION_MAX_PER_GROUP_TASKS", 2)
    response = _run(client, [FAST, GROUPED])
    assert response.status_code == 200, response.text
    assert sorted(response.json()["groups_run"]) == ["A", "B"]


def test_the_default_limit_is_2000_and_zero_means_none(client, monkeypatch):
    assert settings.FEATURE_SELECTION_MAX_PER_GROUP_TASKS == 2000
    data_routes._data_cache[FILE_ID] = _frame()
    monkeypatch.setattr(settings, "FEATURE_SELECTION_MAX_PER_GROUP_TASKS", 0)
    listed = client.get(
        "/api/feature-selection/groups/{0}".format(FILE_ID), params={"group_column": GROUP}
    ).json()
    assert listed["max_tasks"] is None


def _pooled(client, **extra):
    body = {"file_id": FILE_ID, "outcome": OUTCOME, "methods": [FAST], "n_jobs": 1, **extra}
    response = client.post("/api/feature-selection/run", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_a_pooled_run_on_a_panel_warns_that_the_groups_were_stacked(client):
    payload = _pooled(client, group_column=GROUP)
    assert "per_group" not in payload or payload["per_group"] is False
    stacked = [w for w in payload["warnings"] if "stacked them in one table" in w]
    assert len(stacked) == 1, payload["warnings"]
    assert "'region' has 3 groups" in stacked[0]
    assert "Run per group" in stacked[0]


def test_no_stacked_warning_without_a_group_column_or_with_one_group(client):
    assert not [w for w in _pooled(client)["warnings"] if "stacked" in w]
    single = _frame()
    single = single[single[GROUP] == "A"].reset_index(drop=True)
    data_routes._data_cache[FILE_ID] = single
    assert not [w for w in _pooled(client, group_column=GROUP)["warnings"] if "stacked" in w]


def test_a_per_group_run_carries_no_stacked_warning(client):
    response = _run(client, [FAST])
    assert response.status_code == 200, response.text
    assert not [w for w in response.json()["warnings"] if "stacked" in w]


# --- Cross-group rule: kept in a group needs a majority of its voting methods ---


def _entry(group, kept_lists, candidates=("a", "b", "c")):
    """A group entry built from real method results through the real consensus."""
    results = [
        {
            "step": "m{0}".format(i),
            "status": "ok",
            "kept": list(kept),
            "dropped": [c for c in candidates if c not in kept],
        }
        for i, kept in enumerate(kept_lists)
    ]
    return {
        "group": group,
        "results": results,
        "consensus": svc._build_consensus(list(candidates), results),
    }


def test_group_min_votes_is_a_majority_by_default_and_held_to_the_voting_methods():
    assert [svc._group_min_votes(n, None) for n in (0, 1, 2, 3, 4, 5)] == [1, 1, 1, 2, 2, 3]
    assert svc._group_min_votes(3, 1) == 1
    assert svc._group_min_votes(3, 3) == 3
    # A value above the group's voting methods is held to them.
    assert svc._group_min_votes(2, 5) == 2


def test_one_method_keeping_a_feature_no_longer_keeps_it_in_the_group():
    # Three voting methods per group: "a" kept by all, "b" by one, "c" by two in X only.
    entries = [
        _entry("X", [["a", "b", "c"], ["a", "c"], ["a"]]),
        _entry("Y", [["a", "b"], ["a"], ["a"]]),
    ]
    cross = {r["column"]: r for r in svc._build_cross_group_consensus(["a", "b", "c"], entries)}
    assert cross["a"]["kept_in"] == ["X", "Y"]
    # Under the old rule (at least one method) b was kept in both groups.
    assert cross["b"]["kept_in"] == [] and cross["b"]["n_groups_kept"] == 0
    assert cross["c"]["kept_in"] == ["X"]
    assert cross["b"]["n_groups"] == 2
    # An explicit threshold of 1 gives the old rule; 3 asks for every method.
    loose = {r["column"]: r for r in svc._build_cross_group_consensus(["a", "b", "c"], entries, 1)}
    assert loose["b"]["kept_in"] == ["X", "Y"]
    strict = {r["column"]: r for r in svc._build_cross_group_consensus(["a", "b", "c"], entries, 3)}
    assert strict["c"]["kept_in"] == [] and strict["a"]["kept_in"] == ["X", "Y"]


def test_a_fallback_method_does_not_count_toward_the_group_majority():
    entry = _entry("X", [["a"], ["a", "b"]])
    entry["results"].append(
        {
            "step": "fallback",
            "status": "ok",
            "kept": ["a", "b", "c"],
            "dropped": [],
            "kept_all_fallback": True,
        }
    )
    entry["consensus"] = svc._build_consensus(["a", "b", "c"], entry["results"])
    # Two voting methods: majority 1, so b (one vote) is kept; c (fallback only) is not.
    cross = {r["column"]: r for r in svc._build_cross_group_consensus(["a", "b", "c"], [entry])}
    assert cross["b"]["kept_in"] == ["X"] and cross["c"]["kept_in"] == []


def test_run_reports_the_threshold_and_applies_group_min_votes(client):
    # The variance filter keeps a, b and c; the p-value filter keeps the driver only.
    default = _run(client, [PVALUE, FAST]).json()
    assert default["group_min_votes"] is None
    groups = _by_group(default)
    assert groups["A"]["n_voting_methods"] == 2 and groups["A"]["min_votes"] == 1
    strict = _run(client, [PVALUE, FAST], group_min_votes=2)
    assert strict.status_code == 200, strict.text
    payload = strict.json()
    assert payload["group_min_votes"] == 2
    assert _by_group(payload)["A"]["min_votes"] == 2
    cross = {row["column"]: row for row in payload["cross_group_consensus"]}
    assert cross["a"]["kept_in"] == ["A"] and cross["b"]["kept_in"] == ["B"]
    assert cross["c"]["kept_in"] == []
    loose = {row["column"]: row for row in default["cross_group_consensus"]}
    assert loose["c"]["kept_in"] == ["A", "B"]


def test_group_min_votes_is_validated(client):
    assert _run(client, [FAST], group_min_votes=0).status_code == 422
    assert _run(client, [FAST], group_min_votes=svc.MAX_METHODS + 1).status_code == 422
    body = {
        "file_id": FILE_ID,
        "outcome": OUTCOME,
        "methods": [FAST],
        "group_column": GROUP,
        "group_min_votes": 2,
    }
    response = client.post("/api/feature-selection/run", json=body)
    assert response.status_code == 422
    assert "per-group" in response.json()["detail"]
