"""Large-result serving tests + benchmark harness for ``api/routes/results.py``.

Covers the results-serving performance work (sprint perf-local, agent 3):

* ``_load_results`` parses with ``orjson`` when importable and falls back to
  the stdlib ``json`` parser for files orjson rejects (legacy files carrying
  bare ``NaN`` tokens, which older ``json.dump`` saves produced).
* ``GET /{job_id}/outputs`` filters through per-job row indexes
  (model / group / split -> ascending row positions) instead of walking the
  whole outputs list once per filter per request. Every filter combination
  must return exactly the rows, in exactly the order, of the original
  list-comprehension filters.
* ``/stats`` and ``/metadata`` reuse a per-job single-pass outputs scan.

The fixture is a synthetic results JSON shaped like a nested rand_forest /
boost_tree / linear_reg run written by ``workflow_executor._save_results``
(same column set, ``model_stats`` deduped to ``null``). Values come from
``numpy.random.default_rng(seed)``; this is a serving benchmark, not a fit.

Benchmark / equality-gate mode (not collected by pytest)::

    python react-dashboard/tests/test_results_large_outputs.py bench \
        --backend-dir react-dashboard/backend --out $TMPDIR/after.json \
        --dump $TMPDIR/after_bodies.pkl

``--backend-dir`` lets the same harness drive a pristine copy of the backend
(``results.py`` from ``git show HEAD:...``) for the before/after comparison
without touching the working tree.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

_DEFAULT_BACKEND_DIR = Path(__file__).parent.parent / "backend"
_BACKEND_DIR = Path(os.environ.get("RESULTS_BENCH_BACKEND_DIR", str(_DEFAULT_BACKEND_DIR)))
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

MODELS = ("rand_forest", "boost_tree", "linear_reg")
METRICS = ("rmse", "mae", "mape", "smape", "r_squared", "mda")
FEATURES = tuple(f"x{j}" for j in range(1, 9))
GROUP_COL = "country"


# ---------------------------------------------------------------------------
# Fixture builder
# ---------------------------------------------------------------------------
def build_large_results(
    n_groups: int = 100,
    rows_per_group: int = 1000,
    seed: int = 20261025,
    legacy_nan: bool = False,
) -> Dict[str, Any]:
    """Build a nested multi-model results payload.

    ``len(MODELS) * n_groups * rows_per_group`` output rows (300,000 at the
    defaults). Each (model, group) block is 80% train / 20% test, matching the
    executor's nested-fit layout (outputs grouped by workflow, then group).

    ``legacy_nan=True`` injects float NaN into ``coefficients.vif`` and a few
    ``outputs.residuals`` cells, reproducing legacy files saved by the stdlib
    ``json.dump`` path (bare ``NaN`` tokens on disk).
    """
    rng = np.random.default_rng(seed)
    groups = [f"group_{g:03d}" for g in range(n_groups)]
    dates = np.datetime_as_string(
        np.arange(
            np.datetime64("2020-01-01"),
            np.datetime64("2020-01-01") + np.timedelta64(rows_per_group, "D"),
        ),
        unit="s",
    ).tolist()
    n_train = int(rows_per_group * 0.8)

    outputs: List[Dict[str, Any]] = []
    coefficients: List[Dict[str, Any]] = []
    stats: List[Dict[str, Any]] = []

    for m_idx, model in enumerate(MODELS):
        wflow_id = f"formula_1_{model}_{m_idx + 1}"
        model_id = f"{wflow_id} | {model}"
        for group in groups:
            actuals = rng.normal(500.0, 80.0, rows_per_group)
            fitted = actuals + rng.normal(0.0, 20.0, rows_per_group)
            residuals = actuals - fitted
            act_l = actuals.tolist()
            fit_l = fitted.tolist()
            res_l = residuals.tolist()
            for i in range(rows_per_group):
                is_train = i < n_train
                outputs.append(
                    {
                        "date": dates[i],
                        GROUP_COL: group,
                        "actuals": act_l[i],
                        "fitted": fit_l[i],
                        "forecast": act_l[i] if is_train else fit_l[i],
                        "residuals": res_l[i],
                        "split": "train" if is_train else "test",
                        "model": model,
                        "model_group_name": "",
                        "group": group,
                        "wflow_id": wflow_id,
                        "model_id": model_id,
                    }
                )
            imp = rng.random(len(FEATURES))
            imp = (imp / imp.sum()).tolist()
            for f_idx, feat in enumerate(FEATURES):
                coefficients.append(
                    {
                        GROUP_COL: group,
                        "variable": feat,
                        "coefficient": float(rng.normal()) if model == "linear_reg" else None,
                        "std_error": None,
                        "t_stat": None,
                        "p_value": None,
                        "vif": float("nan") if legacy_nan else None,
                        "model": model,
                        "model_group_name": "",
                        "group": group,
                        "ci_0.025": None,
                        "ci_0.975": None,
                        "wflow_id": wflow_id,
                        "importance": imp[f_idx],
                        "model_id": model_id,
                    }
                )
            for split in ("train", "test"):
                for metric in METRICS:
                    stats.append(
                        {
                            "wflow_id": wflow_id,
                            "group": group,
                            "metric": metric,
                            "value": float(rng.random() * 100.0),
                            "split": split,
                            "preprocessor": "formula",
                            "model": model,
                            "model_id": model_id,
                        }
                    )
            stats.append(
                {
                    "wflow_id": wflow_id,
                    "group": group,
                    "metric": "formula",
                    "value": "y ~ " + " + ".join(FEATURES),
                    "split": "train",
                    "preprocessor": "formula",
                    "model": model,
                    "model_id": model_id,
                }
            )

    if legacy_nan:
        for i in range(0, len(outputs), 997):
            outputs[i]["residuals"] = float("nan")

    return {
        "outputs": outputs,
        "coefficients": coefficients,
        "stats": stats,
        "cv_results": [],
        # Executor dedups the identity alias stats/model_stats to null on save.
        "model_stats": None,
        "metadata": {
            "n_workflows": len(MODELS),
            "n_models": len(MODELS),
            "n_recipes": 1,
            "tuning_method": "none",
            "cv_type": "none",
            "mode": "nested",
            "group_col": GROUP_COL,
        },
    }


def write_results(results_dir: Path, job_id: str, payload: Dict[str, Any]) -> Path:
    """Write ``payload`` the way the executor does (orjson when available).

    NaN-bearing legacy payloads are written with the stdlib ``json.dump``
    (bare ``NaN`` tokens), exactly what the pre-orjson executor produced.
    """
    path = Path(results_dir) / f"{job_id}.json"
    has_nan = any(
        isinstance(c.get("vif"), float) and c["vif"] != c["vif"]
        for c in payload.get("coefficients", [])[:5]
    )
    try:
        import orjson
    except ImportError:  # pragma: no cover
        orjson = None
    if orjson is not None and not has_nan:
        with open(path, "wb") as f:
            f.write(orjson.dumps(payload))
    else:
        with open(path, "w") as f:
            json.dump(payload, f)
    return path


# ---------------------------------------------------------------------------
# pytest fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import api.routes.results as results_mod
    from config import settings

    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    results_mod._results_cache.clear()

    from main import app

    yield TestClient(app)

    results_mod._results_cache.clear()


def _naive_filter(outputs, model=None, group=None, split=None):
    """The original list-comprehension filters (reference semantics)."""
    if model:
        outputs = [o for o in outputs if o.get("model") == model]
    if group:
        outputs = [o for o in outputs if o.get("group") == group]
    if split:
        outputs = [o for o in outputs if o.get("split") == split]
    return outputs


def _small_payload(**kw) -> Dict[str, Any]:
    return build_large_results(n_groups=4, rows_per_group=50, **kw)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestFilteredOutputsMatchReference:
    @pytest.mark.parametrize(
        "query",
        [
            {},
            {"model": "rand_forest"},
            {"group": "group_002"},
            {"split": "test"},
            {"model": "boost_tree", "group": "group_001"},
            {"model": "linear_reg", "group": "group_003", "split": "train"},
            {"group": "group_000", "split": "test"},
            {"model": "no_such_model"},
            {"model": "rand_forest", "group": "no_such_group"},
        ],
    )
    def test_every_filter_combo_matches_list_comprehension(self, client, query):
        from config import settings

        payload = _small_payload()
        write_results(settings.RESULTS_DIR, "large-eq", payload)
        reference = json.loads(json.dumps(payload["outputs"]))
        expected = _naive_filter(reference, **query)

        # Twice: the first call builds the index, the second reuses it.
        for _ in range(2):
            r = client.get("/api/results/large-eq/outputs", params=query)
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["total"] == len(expected)
            assert body["data"] == expected
            assert body["columns"] == (list(expected[0].keys()) if expected else [])

    def test_offset_limit_window_over_filtered_rows(self, client):
        from config import settings

        payload = _small_payload()
        write_results(settings.RESULTS_DIR, "large-page", payload)
        expected = _naive_filter(
            json.loads(json.dumps(payload["outputs"])), model="boost_tree", split="train"
        )
        r = client.get(
            "/api/results/large-page/outputs",
            params={"model": "boost_tree", "split": "train", "offset": 37, "limit": 50},
        )
        body = r.json()
        assert body["total"] == len(expected)
        assert body["data"] == expected[37:87]
        # Offset past the end keeps the filtered schema.
        r2 = client.get(
            "/api/results/large-page/outputs",
            params={"model": "boost_tree", "offset": 10_000, "limit": 5},
        )
        b2 = r2.json()
        assert b2["rows"] == 0
        assert b2["columns"] == list(expected[0].keys())

    def test_index_rebuilt_after_cache_invalidation(self, client):
        """A re-imported / re-written job must not be served from a stale index."""
        import api.routes.results as results_mod
        from config import settings

        write_results(settings.RESULTS_DIR, "large-stale", _small_payload())
        r1 = client.get("/api/results/large-stale/outputs", params={"group": "group_001"})
        assert r1.json()["total"] == len(MODELS) * 50

        smaller = build_large_results(n_groups=2, rows_per_group=10, seed=7)
        write_results(settings.RESULTS_DIR, "large-stale", smaller)
        results_mod._results_cache.clear()
        r2 = client.get("/api/results/large-stale/outputs", params={"group": "group_001"})
        expected = _naive_filter(json.loads(json.dumps(smaller["outputs"])), group="group_001")
        assert r2.json()["data"] == expected

    def test_unhashable_filter_values_fall_back_to_scan(self, client):
        from config import settings

        payload = _small_payload()
        payload["outputs"][3]["group"] = ["not", "hashable"]
        write_results(settings.RESULTS_DIR, "large-unhash", payload)
        expected = _naive_filter(json.loads(json.dumps(payload["outputs"])), group="group_000")
        r = client.get("/api/results/large-unhash/outputs", params={"group": "group_000"})
        assert r.status_code == 200, r.text
        assert r.json()["data"] == expected


class TestOutputsSerializationBytes:
    """The orjson fast path must emit pydantic's exact bytes."""

    EDGE_VALUES = [
        0.1,
        1e-05,
        1e-07,
        1e16,
        1e21,
        1e22,
        -0.0,
        5e-324,
        1.7976931348623157e308,
        1 / 3,
        float("nan"),
        float("inf"),
        float("-inf"),
        12345678901234567,
        2**63 - 1,
        True,
        None,
        'a\u0000b\t"\\/é\U0001f600 \x7f',
        [1, {"k": [None, 2.5]}],
    ]

    def test_fast_path_matches_pydantic_bytes(self, client):
        from pydantic import TypeAdapter

        import api.routes.results as results_mod
        from config import settings

        payload = _small_payload()
        for j, v in enumerate(self.EDGE_VALUES):
            payload["outputs"][j]["extra"] = v
        # NaN/Inf need the legacy json writer (bare tokens on disk).
        with open(settings.RESULTS_DIR / "large-bytes.json", "w") as f:
            json.dump(payload, f)

        for params in ({"limit": 500000}, {"model": "rand_forest", "offset": 3, "limit": 40}):
            r = client.get("/api/results/large-bytes/outputs", params=params)
            assert r.status_code == 200, r.text
            assert r.headers["content-type"] == "application/json"
            loaded = results_mod._load_results("large-bytes")
            page_all = results_mod._filter_outputs(
                "large-bytes", loaded["outputs"], params.get("model"), None, None
            )
            off, lim = params.get("offset", 0), params["limit"]
            page = page_all[off : off + lim]
            reference = TypeAdapter(results_mod.OutputsResponse).dump_json(
                results_mod.OutputsResponse(
                    file_id="large-bytes",
                    rows=len(page),
                    data=page,
                    columns=list(page[0].keys()),
                    total=len(page_all),
                    offset=off,
                    limit=lim,
                )
            )
            assert r.content == reference

    def test_values_orjson_rejects_fall_back_to_pydantic(self, client):
        from config import settings

        payload = _small_payload()
        payload["outputs"][0]["huge"] = 2**70  # beyond orjson's 64-bit ints
        # orjson cannot write or read 2**70, so the fixture goes through json
        # and the loader takes its json fallback too.
        with open(settings.RESULTS_DIR / "large-bigint.json", "w") as f:
            json.dump(payload, f)
        r = client.get("/api/results/large-bigint/outputs", params={"limit": 5})
        assert r.status_code == 200, r.text
        assert r.json()["data"][0]["huge"] == 2**70


class TestLoaderParsing:
    def test_legacy_nan_file_still_loads_via_json_fallback(self, client):
        import api.routes.results as results_mod
        from config import settings

        payload = _small_payload(legacy_nan=True)
        path = write_results(settings.RESULTS_DIR, "large-nan", payload)
        assert b"NaN" in path.read_bytes()
        loaded = results_mod._load_results("large-nan")
        vif = loaded["coefficients"][0]["vif"]
        assert isinstance(vif, float) and vif != vif  # NaN preserved, as json.load did
        assert len(loaded["outputs"]) == len(payload["outputs"])

    def test_corrupt_file_is_still_a_500(self, client):
        from config import settings

        (settings.RESULTS_DIR / "large-corrupt.json").write_text('{"outputs": [1, 2,')
        r = client.get("/api/results/large-corrupt/metadata")
        assert r.status_code == 500
        assert "corrupt" in r.json()["detail"]

    def test_model_stats_alias_reinflated(self, client):
        import api.routes.results as results_mod
        from config import settings

        write_results(settings.RESULTS_DIR, "large-alias", _small_payload())
        loaded = results_mod._load_results("large-alias")
        assert loaded["model_stats"] is loaded["stats"]


class TestDerivedEndpointsMatchReference:
    def test_metadata_counts(self, client):
        from config import settings

        payload = _small_payload()
        write_results(settings.RESULTS_DIR, "large-meta", payload)
        for _ in range(2):
            body = client.get("/api/results/large-meta/metadata").json()
            assert body["n_outputs"] == len(payload["outputs"])
            assert body["n_groups"] == 4
            assert body["splits"] == ["test", "train"]
            assert sum(body["output_rows_by_model"].values()) == len(payload["outputs"])

    def test_stats_remaps_orphan_wflow_model_ids(self, client):
        from config import settings

        payload = _small_payload()
        payload["stats"].append(
            {
                "wflow_id": "formula_1_rand_forest_1",
                "group": "group_000",
                "metric": "rmse",
                "value": 1.0,
                "split": "cv",
                "model": "rand_forest",
                "model_id": "formula_1_rand_forest_1",
            }
        )
        write_results(settings.RESULTS_DIR, "large-stats", payload)
        for _ in range(2):
            body = client.get("/api/results/large-stats/stats").json()
            assert body[-1]["model_id"] == "formula_1_rand_forest_1 | rand_forest"
            assert len(body) == len(payload["stats"])


# ---------------------------------------------------------------------------
# Benchmark + equality-gate harness (run as a script; not collected by pytest)
# ---------------------------------------------------------------------------
JOB_ID = "bench-large-300k"
NAN_JOB_ID = "bench-legacy-nan"

# The frontend's actual first-render outputs query (resultsStore.ts:1070,
# workflowExecutionService.ts:727, AutoBuildButton.tsx:179 all use limit=500000).
ENDPOINTS = [
    ("metadata", "/api/results/{job}/metadata", None),
    ("outputs_first_render", "/api/results/{job}/outputs", {"limit": 500000}),
    (
        "outputs_model_group",
        "/api/results/{job}/outputs",
        {"model": "rand_forest", "group": "group_042"},
    ),
    ("summary", "/api/results/{job}/summary", None),
    ("stats", "/api/results/{job}/stats", None),
    ("coefficients", "/api/results/{job}/coefficients", None),
]


def _bench(backend_dir: Path, work_dir: Path, repeats: int, dump: Optional[Path]):
    import pickle
    import statistics
    import time

    from fastapi.testclient import TestClient

    import api.routes.results as results_mod
    from config import settings

    results_dir = work_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    settings.RESULTS_DIR = results_dir
    if not (results_dir / f"{JOB_ID}.json").exists():
        write_results(results_dir, JOB_ID, build_large_results())
    if not (results_dir / f"{NAN_JOB_ID}.json").exists():
        write_results(
            results_dir,
            NAN_JOB_ID,
            build_large_results(n_groups=10, rows_per_group=200, legacy_nan=True),
        )

    from main import app

    client = TestClient(app)
    file_mb = (results_dir / f"{JOB_ID}.json").stat().st_size / 1e6

    def _clear():
        results_mod._results_cache.clear()
        for name in ("_outputs_index_cache",):
            cache = getattr(results_mod, name, None)
            if cache is not None:
                cache.clear()

    def _get(path, params):
        t0 = time.perf_counter()
        r = client.get(path, params=params)
        dt = time.perf_counter() - t0
        assert r.status_code == 200, (path, r.status_code, r.text[:300])
        return dt, r

    # Raw parse cost (the loader's first step) for context.
    raw = (results_dir / f"{JOB_ID}.json").read_bytes()
    parse = {}
    t0 = time.perf_counter()
    json.loads(raw)
    parse["json_loads_s"] = time.perf_counter() - t0
    try:
        import orjson

        t0 = time.perf_counter()
        orjson.loads(raw)
        parse["orjson_loads_s"] = time.perf_counter() - t0
    except ImportError:  # pragma: no cover
        pass

    timings: Dict[str, Dict[str, Any]] = {}
    bodies: Dict[str, Any] = {}
    for name, tmpl, params in ENDPOINTS:
        path = tmpl.format(job=JOB_ID)
        cold, warm_first, warm = [], [], []
        for _ in range(repeats):
            _clear()
            dt, r = _get(path, params)
            cold.append(dt)
            # First request after the cache is populated by a *different*
            # endpoint (so per-endpoint lazy work is included here).
            _clear()
            client.get(f"/api/results/{JOB_ID}/summary")
            dt, _ = _get(path, params)
            warm_first.append(dt)
            dt, r = _get(path, params)
            warm.append(dt)
        timings[name] = {
            "cold_min": min(cold),
            "cold_median": statistics.median(cold),
            "warm_first_median": statistics.median(warm_first),
            "warm_min": min(warm),
            "warm_median": statistics.median(warm),
            "response_bytes": len(r.content),
        }
        bodies[name] = {"json": r.json(), "bytes": r.content}

    # Legacy NaN file: parsed bodies for the gate (exercises json fallback).
    # Pre-existing behaviour: some endpoints 500 on NaN (starlette's
    # allow_nan=False); record status + body rather than raising.
    client = TestClient(app, raise_server_exceptions=False)
    for name, tmpl, params in ENDPOINTS:
        if name == "outputs_model_group":
            params = {"model": "rand_forest", "group": "group_004"}
        _clear()
        r = client.get(tmpl.format(job=NAN_JOB_ID), params=params)
        bodies[f"nan_{name}"] = {
            "status": r.status_code,
            "json": (
                r.json()
                if r.headers.get("content-type", "").startswith("application/json")
                else None
            ),
            "bytes": r.content,
        }

    if dump is not None:
        with open(dump, "wb") as f:
            pickle.dump(bodies, f)
    return {"file_mb": file_mb, "n_outputs": 300000, "parse": parse, "timings": timings}


def _compare(before: Path, after: Path) -> int:
    import pickle

    a = pickle.load(open(before, "rb"))
    b = pickle.load(open(after, "rb"))
    failures = 0
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            sys.stdout.write(f"MISSING {key}\n")
            failures += 1
            continue
        same_json = a[key]["json"] == b[key]["json"]
        same_status = a[key].get("status") == b[key].get("status")
        same_bytes = a[key]["bytes"] == b[key]["bytes"]
        sys.stdout.write(
            f"{key:32s} parsed_equal={same_json} status_equal={same_status} "
            f"bytes_equal={same_bytes}\n"
        )
        failures += 0 if (same_json and same_status) else 1
    sys.stdout.write(f"GATE {'PASS' if failures == 0 else 'FAIL'} ({failures} failures)\n")
    return failures


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--work-dir", type=Path, default=Path(os.environ.get("TMPDIR", ".")) / "a3")
    b.add_argument("--repeats", type=int, default=3)
    b.add_argument("--out", type=Path, default=None)
    b.add_argument("--dump", type=Path, default=None)
    c = sub.add_parser("compare")
    c.add_argument("before", type=Path)
    c.add_argument("after", type=Path)
    args = ap.parse_args()
    if args.cmd == "bench":
        res = _bench(_BACKEND_DIR, args.work_dir, args.repeats, args.dump)
        res["backend_dir"] = str(_BACKEND_DIR)
        text = json.dumps(res, indent=2)
        sys.stdout.write(text + "\n")
        if args.out:
            args.out.write_text(text)
    else:
        sys.exit(1 if _compare(args.before, args.after) else 0)
