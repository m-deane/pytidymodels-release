"""GET /api/experiments/runs: the run history the Experiments tab lists.

Three real runs on ``_md/__data/refinery_margins.csv`` (values untouched), made
by the executor ``/api/workflow/run`` uses and saved with its ``save_results``:

- ``SINGLE``: Denmark, ``linear_reg``;
- ``MULTI``: Denmark, ``linear_reg`` and ``rand_forest``;
- ``NESTED``: Algeria and Denmark, one ``linear_reg`` per country.

Around them, the files a real results folder collects: a run saved before the
data file and primary metric were recorded, a truncated result file, a file
that is not a result object, a file whose name is not a valid job id, and the
job store. Every score the route returns is recomputed here from the stats
rows of the saved file.
"""

from __future__ import annotations

import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
import api.routes.workflow as workflow_mod  # noqa: E402
from config import settings  # noqa: E402
from services import run_history  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402

DATA = REPO / "_md" / "__data" / "refinery_margins.csv"
PREDICTORS = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
FORMULA = "refinery_kbd ~ " + " + ".join(PREDICTORS)

SINGLE = "1c8f4d2b-3e5a-4b7c-9d0e-2f3a4b5c6d01"
MULTI = "1c8f4d2b-3e5a-4b7c-9d0e-2f3a4b5c6d02"
NESTED = "1c8f4d2b-3e5a-4b7c-9d0e-2f3a4b5c6d03"
LEGACY = "1c8f4d2b-3e5a-4b7c-9d0e-2f3a4b5c6d04"
TRUNCATED = "1c8f4d2b-3e5a-4b7c-9d0e-2f3a4b5c6d05"
NOT_AN_OBJECT = "1c8f4d2b-3e5a-4b7c-9d0e-2f3a4b5c6d06"
UNSAFE_NAME = "not a job id!"

DENMARK_FILE = "5d9e1f3a-7b2c-4d6e-8f0a-1b2c3d4e5f01"
PANEL_FILE = "5d9e1f3a-7b2c-4d6e-8f0a-1b2c3d4e5f02"

LINEAR = {
    "name": "Linear Regression",
    "model_type": "linear_reg",
    "engine": "sklearn",
    "params": {},
}
FOREST = {
    "name": "Random Forest",
    "model_type": "rand_forest",
    "engine": "sklearn",
    "params": {"trees": 50},
}

# Oldest to newest; the listing must come back in the reverse order.
ORDER = [LEGACY, SINGLE, TRUNCATED, NESTED, NOT_AN_OBJECT, MULTI]


def _config(models: list, nested: bool, primary: str) -> dict:
    roles = {"target": "refinery_kbd", "date": "date", "predictors": PREDICTORS}
    if nested:
        roles["group"] = "country"
    return {
        "column_roles": roles,
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "base", "formula": FORMULA, "steps": []}],
        "models": models,
        "workflow_set": {
            "mode": "cross",
            "fit_mode": "nested" if nested else "standard",
            "per_group_prep": True,
        },
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": primary, "all": ["rmse", "mae", "rsq"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }


def _run(results_dir: Path, data_path: Path, config: dict, job_id: str) -> dict:
    executor = WorkflowExecutor(data_path=str(data_path), config=config, results_dir=results_dir)
    saved = executor.save_results(executor.execute(), job_id)
    return json.loads(Path(saved).read_text())


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> dict:
    """A results folder and an uploads folder holding the runs described above."""
    results_dir = tmp_path_factory.mktemp("run_history_results")
    uploads = tmp_path_factory.mktemp("run_history_uploads")
    raw = pd.read_csv(DATA)
    denmark = uploads / f"{DENMARK_FILE}.csv"
    panel = uploads / f"{PANEL_FILE}.csv"
    raw[raw["country"] == "Denmark"].to_csv(denmark, index=False)
    raw[raw["country"].isin(["Algeria", "Denmark"])].to_csv(panel, index=False)
    (uploads / f"{DENMARK_FILE}.meta.json").write_text(
        json.dumps({"file_id": DENMARK_FILE, "name": "denmark", "original_filename": "denmark.csv"})
    )

    saved = {
        SINGLE: _run(results_dir, denmark, _config([LINEAR], False, "rmse"), SINGLE),
        MULTI: _run(results_dir, denmark, _config([LINEAR, FOREST], False, "mae"), MULTI),
        NESTED: _run(results_dir, panel, _config([LINEAR], True, "rmse"), NESTED),
    }

    # A run saved before the data file, the primary metric and the status were recorded.
    legacy = json.loads((results_dir / f"{SINGLE}.json").read_text())
    legacy.pop("status")
    legacy["metadata"].pop("data_file")
    legacy["metadata"].pop("primary_metric")
    (results_dir / f"{LEGACY}.json").write_text(json.dumps(legacy))
    saved[LEGACY] = legacy

    # A write that stopped half way, and a file that is valid JSON but not a result.
    whole = (results_dir / f"{MULTI}.json").read_text()
    (results_dir / f"{TRUNCATED}.json").write_text(whole[: len(whole) // 2])
    (results_dir / f"{NOT_AN_OBJECT}.json").write_text(json.dumps(["not", "a", "result"]))
    # A file a job id cannot name, and the job store's own file.
    (results_dir / f"{UNSAFE_NAME}.json").write_text(whole)
    (results_dir / "_jobs.json").write_text("{}")

    base = 1_700_000_000
    for position, job_id in enumerate(ORDER):
        os.utime(results_dir / f"{job_id}.json", (base + position * 60, base + position * 60))
    os.utime(results_dir / f"{UNSAFE_NAME}.json", (base - 600, base - 600))

    return {"results": results_dir, "uploads": uploads, "saved": saved, "base": base}


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setattr(settings, "RESULTS_DIR", store["results"])
    monkeypatch.setattr(settings, "UPLOAD_DIR", store["uploads"])
    monkeypatch.setattr(workflow_mod, "_jobs", OrderedDict())
    results_mod._results_cache.clear()
    from main import app

    yield TestClient(app)
    results_mod._results_cache.clear()


def _rows(client, **params) -> dict:
    response = client.get("/api/experiments/runs", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _test_scores(results: dict, metric: str) -> dict:
    """``{model: mean test-split value of metric}`` straight from a saved file's stats."""
    frame = pd.DataFrame(results["stats"])
    rows = frame[(frame["split"] == "test") & (frame["metric"] == metric)]
    assert len(rows), f"no test {metric} rows"
    return rows.groupby("wflow_id")["value"].mean().to_dict()


# ---------------------------------------------------------------------------
# Order, fields and scores
# ---------------------------------------------------------------------------


def test_lists_readable_runs_newest_first_and_counts_the_rest(client, store):
    body = _rows(client)
    assert [run["job_id"] for run in body["runs"]] == [MULTI, NESTED, SINGLE, LEGACY]
    # Seven result files: four runs, the truncated one, the non-object, the unsafe name.
    assert body["total"] == 7
    assert body["skipped"] == 3
    assert body["offset"] == 0 and body["limit"] == 25
    assert body["has_more"] is False
    times = [run["ran_at"] for run in body["runs"]]
    assert times == sorted(times, reverse=True)
    newest = pd.Timestamp(body["runs"][0]["ran_at"])
    assert newest.tzinfo is not None
    assert int(newest.timestamp()) == store["base"] + ORDER.index(MULTI) * 60


def test_multi_model_run_reports_its_fields_and_best_score(client, store):
    run = {r["job_id"]: r for r in _rows(client)["runs"]}[MULTI]
    scores = _test_scores(store["saved"][MULTI], "mae")
    assert len(scores) == 2
    best_model = min(scores, key=scores.get)

    assert run["status"] == "completed"
    assert run["data_file_id"] == DENMARK_FILE
    assert run["data_file_name"] == "denmark.csv"
    assert run["models"] == ["linear_reg", "rand_forest"]
    assert run["n_models"] == 2
    assert run["primary_metric"] == "mae"
    assert run["primary_metric_source"] == "run"
    assert run["primary_split"] == "test"
    assert run["primary_scope"] == "model"
    assert run["best_model"] == best_model
    assert run["primary_value"] == pytest.approx(scores[best_model], rel=1e-12)
    assert run["fit_mode"] == "standard"
    assert run["tuning_method"] == "none"


def test_single_model_run(client, store):
    run = {r["job_id"]: r for r in _rows(client)["runs"]}[SINGLE]
    scores = _test_scores(store["saved"][SINGLE], "rmse")
    assert run["models"] == ["linear_reg"] and run["n_models"] == 1
    assert run["primary_metric"] == "rmse" and run["primary_metric_source"] == "run"
    assert run["primary_value"] == pytest.approx(next(iter(scores.values())), rel=1e-12)


def test_nested_run_scores_a_model_by_the_mean_of_its_groups(client, store):
    run = {r["job_id"]: r for r in _rows(client)["runs"]}[NESTED]
    frame = pd.DataFrame(store["saved"][NESTED]["stats"])
    rows = frame[(frame["split"] == "test") & (frame["metric"] == "rmse")]
    assert set(rows["group"]) == {"Algeria", "Denmark"}
    assert rows["wflow_id"].nunique() == 1

    assert run["fit_mode"] == "nested"
    assert run["data_file_id"] == PANEL_FILE
    # The panel upload has no metadata file: the id is reported, the name is not invented.
    assert run["data_file_name"] is None
    assert run["primary_scope"] == "mean_of_groups"
    assert run["primary_value"] == pytest.approx(rows["value"].mean(), rel=1e-12)
    assert run["primary_value"] != pytest.approx(rows["value"].min(), rel=1e-6)


def test_run_saved_without_its_data_file_and_metric(client, store):
    run = {r["job_id"]: r for r in _rows(client)["runs"]}[LEGACY]
    scores = _test_scores(store["saved"][LEGACY], "rmse")
    assert run["data_file_id"] is None and run["data_file_name"] is None
    assert run["primary_metric"] == "rmse"
    assert run["primary_metric_source"] == "default"
    assert run["primary_value"] == pytest.approx(next(iter(scores.values())), rel=1e-12)
    assert run["status"] == "completed"


def test_job_store_supplies_what_an_older_file_lacks_and_a_later_failure(
    client, store, monkeypatch, tmp_path
):
    # A separate folder, so the summaries stored for the module's folder are untouched.
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    for job_id in (LEGACY, SINGLE):
        source = store["results"] / f"{job_id}.json"
        (results_dir / source.name).write_bytes(source.read_bytes())
    os.utime(results_dir / f"{LEGACY}.json", (store["base"], store["base"]))
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(
        workflow_mod,
        "_jobs",
        OrderedDict(
            {
                LEGACY: {
                    "status": "completed",
                    "workflow": {"data_file_id": DENMARK_FILE, "metrics": {"primary": "mae"}},
                },
                SINGLE: {"status": "failed", "workflow": {"data_file_id": DENMARK_FILE}},
            }
        ),
    )
    runs = {r["job_id"]: r for r in _rows(client)["runs"]}

    legacy = runs[LEGACY]
    scores = _test_scores(store["saved"][LEGACY], "mae")
    assert legacy["data_file_id"] == DENMARK_FILE and legacy["data_file_name"] == "denmark.csv"
    assert legacy["primary_metric"] == "mae" and legacy["primary_metric_source"] == "run"
    assert legacy["primary_value"] == pytest.approx(next(iter(scores.values())), rel=1e-12)
    # Marked failed by the job store after its results were saved.
    assert runs[SINGLE]["status"] == "failed"


# ---------------------------------------------------------------------------
# Unreadable files, the bound and ids
# ---------------------------------------------------------------------------


def test_corrupt_and_partial_files_are_skipped_never_an_error(client):
    body = _rows(client)
    listed = {run["job_id"] for run in body["runs"]}
    assert TRUNCATED not in listed and NOT_AN_OBJECT not in listed
    assert body["skipped"] == 3
    # The same files do fail the single-run loader: the listing is what tolerates them.
    assert client.get(f"/api/results/{TRUNCATED}/stats").status_code == 500


def test_metadata_of_the_wrong_type_never_fails_the_listing(client, store, monkeypatch, tmp_path):
    """A result file whose metadata fields hold objects is listed with those fields
    left out, and the rest of the page is unaffected."""
    # A copy of the store, so the shared one keeps its counts for the other tests.
    for name in (SINGLE, MULTI):
        (tmp_path / f"{name}.json").write_text((store["results"] / f"{name}.json").read_text())
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    store = dict(store, results=tmp_path)
    odd = json.loads((store["results"] / f"{SINGLE}.json").read_text())
    odd["metadata"]["fit_mode"] = {"not": "text"}
    odd["metadata"]["tuning_method"] = ["a", "list"]
    odd["metadata"]["primary_metric"] = {"name": "rmse"}
    odd_id = "odd-metadata-run"
    (store["results"] / f"{odd_id}.json").write_text(json.dumps(odd))

    body = _rows(client, limit=100)
    runs = {run["job_id"]: run for run in body["runs"]}
    assert odd_id in runs
    assert runs[odd_id]["fit_mode"] is None
    assert runs[odd_id]["tuning_method"] is None
    assert runs[odd_id]["primary_metric_source"] == "default"
    assert SINGLE in runs and MULTI in runs


def test_a_summary_that_does_not_fit_the_schema_is_skipped(client, store, monkeypatch):
    """A cached or future summary that the response model rejects is counted in
    skipped, and the page still lists every other run."""
    real = run_history.run_summary

    def broken(job_id, *args, **kwargs):
        summary = real(job_id, *args, **kwargs)
        if summary is not None and job_id == SINGLE:
            summary = dict(summary, fit_mode={"not": "text"})
        return summary

    monkeypatch.setattr(run_history, "run_summary", broken)
    before = _rows(client, limit=100)
    assert SINGLE not in {run["job_id"] for run in before["runs"]}
    assert MULTI in {run["job_id"] for run in before["runs"]}
    assert before["skipped"] == 4


def test_only_corrupt_files_gives_an_empty_page(client, monkeypatch, tmp_path):
    (tmp_path / f"{TRUNCATED}.json").write_text('{"outputs": [')
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    body = _rows(client)
    assert body == {
        "runs": [],
        "total": 1,
        "stored": 1,
        "limit": 25,
        "offset": 0,
        "skipped": 1,
        "has_more": False,
    }


def test_empty_store(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    body = _rows(client)
    assert body["runs"] == [] and body["total"] == 0 and body["skipped"] == 0


def test_page_size_is_bounded_and_pages_do_not_overlap(client):
    first = _rows(client, limit=2)
    assert [run["job_id"] for run in first["runs"]] == [MULTI]  # the non-object file is skipped
    assert first["total"] == 7 and first["skipped"] == 1 and first["has_more"] is True

    seen = []
    offset = 0
    while True:
        page = _rows(client, limit=2, offset=offset)
        assert len(page["runs"]) + page["skipped"] <= 2
        seen.extend(run["job_id"] for run in page["runs"])
        if not page["has_more"]:
            break
        offset += 2
    assert seen == [MULTI, NESTED, SINGLE, LEGACY]

    assert client.get("/api/experiments/runs", params={"limit": 101}).status_code == 422
    assert client.get("/api/experiments/runs", params={"limit": 0}).status_code == 422
    assert client.get("/api/experiments/runs", params={"offset": -1}).status_code == 422
    assert _rows(client, limit=100)["limit"] == 100


def test_a_page_reads_no_more_result_files_than_its_limit(client, store, monkeypatch, tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    source = (store["results"] / f"{SINGLE}.json").read_bytes()
    for index in range(6):
        path = results_dir / f"run-{index}.json"
        path.write_bytes(source)
        os.utime(path, (store["base"] + index, store["base"] + index))
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)

    parsed = []
    real_parse = results_mod._parse_results_file

    def counting_parse(path):
        parsed.append(Path(path).name)
        return real_parse(path)

    monkeypatch.setattr(results_mod, "_parse_results_file", counting_parse)
    body = _rows(client, limit=2)
    assert [run["job_id"] for run in body["runs"]] == ["run-5", "run-4"]
    assert body["total"] == 6
    assert parsed == ["run-5.json", "run-4.json"]


def test_a_listed_run_is_not_parsed_again_until_its_file_changes(client, store, monkeypatch):
    _rows(client)  # every readable and unreadable file now has a stored summary
    before = _rows(client)

    def refuse(path):
        raise AssertionError(f"result file parsed again: {Path(path).name}")

    monkeypatch.setattr(results_mod, "_parse_results_file", refuse)
    again = _rows(client)
    assert again == before
    for job_id in (SINGLE, MULTI, NESTED, LEGACY, TRUNCATED, NOT_AN_OBJECT):
        assert (run_history.index_dir(store["results"]) / f"{job_id}.json").is_file()
    monkeypatch.undo()

    # Rewriting a run under the same id (a re-import) is summarised afresh.
    path = store["results"] / f"{LEGACY}.json"
    original = path.read_bytes()
    stat = path.stat()
    changed = json.loads(original)
    changed["stats"] = [row for row in changed["stats"] if row.get("metric") != "rmse"]
    try:
        path.write_text(json.dumps(changed))
        os.utime(path, (stat.st_atime, stat.st_mtime))
        monkeypatch.setattr(settings, "RESULTS_DIR", store["results"])
        monkeypatch.setattr(settings, "UPLOAD_DIR", store["uploads"])
        monkeypatch.setattr(workflow_mod, "_jobs", OrderedDict())
        run = {r["job_id"]: r for r in _rows(client)["runs"]}[LEGACY]
        assert run["primary_metric"] == "rmse"
        assert run["primary_value"] is None and run["best_model"] is None
    finally:
        path.write_bytes(original)
        os.utime(path, (stat.st_atime, stat.st_mtime))


def test_a_file_named_with_an_unsafe_id_is_refused(client, store):
    assert (store["results"] / f"{UNSAFE_NAME}.json").is_file()
    body = _rows(client, limit=100)
    assert UNSAFE_NAME not in {run["job_id"] for run in body["runs"]}
    assert not (run_history.index_dir(store["results"]) / f"{UNSAFE_NAME}.json").exists()
    # Reopen loads a run through the results routes, which refuse such an id too.
    for unsafe in (UNSAFE_NAME, "..%2F..%2Fetc%2Fpasswd", "a..b"):
        assert client.get(f"/api/results/{unsafe}/stats").status_code in (400, 404)
    assert client.get(f"/api/results/{UNSAFE_NAME}/stats").status_code == 400


def test_a_result_file_that_links_outside_the_store_is_refused(
    client, store, monkeypatch, tmp_path
):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_bytes((store["results"] / f"{SINGLE}.json").read_bytes())
    (results_dir / "linked.json").symlink_to(outside)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    body = _rows(client)
    assert body["runs"] == [] and body["total"] == 0


def test_reopened_run_serves_the_rows_the_listing_summarised(client, store):
    """Reopen fetches the listed id from the results routes; the scores agree."""
    run = {r["job_id"]: r for r in _rows(client)["runs"]}[MULTI]
    stats = client.get(f"/api/results/{MULTI}/stats")
    assert stats.status_code == 200
    frame = pd.DataFrame(stats.json())
    rows = frame[(frame["split"] == "test") & (frame["metric"] == "mae")]
    assert rows["value"].min() == pytest.approx(run["primary_value"], rel=1e-12)
    assert client.get(f"/api/results/{MULTI}/outputs", params={"limit": 5}).status_code == 200
