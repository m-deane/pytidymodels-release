"""Bundled example datasets are registered as saved datasets at startup."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from services.example_datasets import (  # noqa: E402
    BUNDLED_EXAMPLES,
    SAMPLE_DIR,
    example_file_id,
    seed_example_datasets,
)


def test_every_bundled_example_has_a_csv():
    for info in BUNDLED_EXAMPLES:
        assert (SAMPLE_DIR / f"{info['name']}.csv").is_file(), info["name"]


def test_seed_writes_every_example_with_roles(tmp_path):
    written = seed_example_datasets(tmp_path)
    assert written == [example_file_id(str(i["name"])) for i in BUNDLED_EXAMPLES]
    for info in BUNDLED_EXAMPLES:
        fid = example_file_id(str(info["name"]))
        meta = json.loads((tmp_path / f"{fid}.meta.json").read_text())
        df = pd.read_csv(tmp_path / f"{fid}.csv")
        assert meta["rows"] == len(df)
        assert meta["column_names"] == list(df.columns)
        assert meta["file_size_bytes"] == (SAMPLE_DIR / f"{info['name']}.csv").stat().st_size
        roles = {r["column"]: r["role"] for r in meta["column_roles"]}
        assert roles[info["default_outcome"]] == "outcome"
        if info["default_date"]:
            assert roles[info["default_date"]] == "date"
        if info["default_group"]:
            assert roles[info["default_group"]] == "group"
        if info.get("default_vintage"):
            assert roles[info["default_vintage"]] == "vintage"
        assert set(roles) == set(df.columns)


def test_seed_is_idempotent_and_keeps_user_edits(tmp_path):
    seed_example_datasets(tmp_path)
    fid = example_file_id("preem")
    meta_path = tmp_path / f"{fid}.meta.json"
    meta = json.loads(meta_path.read_text())
    meta["name"] = "My Preem"
    meta_path.write_text(json.dumps(meta))

    assert seed_example_datasets(tmp_path) == []
    assert json.loads(meta_path.read_text())["name"] == "My Preem"


def test_seed_restores_deleted_and_truncated_files(tmp_path):
    seed_example_datasets(tmp_path)
    fid = example_file_id("airpassengers")
    (tmp_path / f"{fid}.csv").write_text("date,passengers\n")
    (tmp_path / f"{example_file_id('preem')}.meta.json").unlink()

    written = seed_example_datasets(tmp_path)
    assert set(written) == {fid, example_file_id("preem")}
    assert (tmp_path / f"{fid}.csv").read_bytes() == (SAMPLE_DIR / "airpassengers.csv").read_bytes()


def test_saved_datasets_route_lists_seeded_examples(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from config import settings
    from main import app

    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    with TestClient(app) as client:
        resp = client.get("/api/data/datasets")
        assert resp.status_code == 200
        ids = {d["file_id"] for d in resp.json()}
        assert {example_file_id(str(i["name"])) for i in BUNDLED_EXAMPLES} <= ids

        loaded = client.post(f"/api/data/datasets/{example_file_id('preem')}/load")
        assert loaded.status_code == 200, loaded.text
        assert loaded.json()["rows"] == len(pd.read_csv(SAMPLE_DIR / "preem.csv"))


def test_gdist_examples_match_the_generator():
    """gdist_fvm is the generator's output; the vintage file's last revision equals it."""
    import importlib.util

    repo = BACKEND.parents[1]
    spec = importlib.util.spec_from_file_location(
        "gdist_generator_for_examples", repo / "_md" / "__data" / "generate_gdist_fvm_synthetic.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    expected = gen.generate_synthetic_data(
        n_samples=1461, random_seed=42, n_groups=2, start_date="2020-01-01"
    )
    final = pd.read_csv(SAMPLE_DIR / "gdist_fvm.csv", parse_dates=["date"])
    assert list(final.columns) == list(expected.columns)
    pd.testing.assert_frame_equal(final, expected, check_exact=False, rtol=1e-5, check_dtype=False)

    vintage = pd.read_csv(SAMPLE_DIR / "gdist_fvm_vintage.csv", parse_dates=["as_of_date", "date"])
    assert list(vintage.columns) == ["as_of_date"] + list(expected.columns)
    assert vintage.groupby(["date", "group"]).size().eq(3).all()
    last = (
        vintage.sort_values("as_of_date")
        .groupby(["date", "group"])
        .tail(1)
        .sort_values(["date", "group"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        last.drop(columns=["as_of_date"]), expected, check_exact=False, rtol=1e-5, check_dtype=False
    )
