"""As-of signal workflow: real generated data, real fits, no stubs.

Fast tests cover input building, the vintage table and request validation. The slow test
runs the whole job (candidate backtests, selection, signal stage, trades) through the API.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "backend"))

from services import asof_signal_service as svc  # noqa: E402


@pytest.fixture(scope="module")
def planted():
    return svc.inputs_from_generator("planted", 1.0, 7, 900, 2, 0.35)


def test_inputs_have_no_audit_column_and_h0_equals_settlement(planted):
    assert "expectation" not in planted.forwards.columns
    assert "expectation" not in planted.settlements.columns
    assert set(planted.monthly) == {"GOE_MED", "GOE_NW"}
    h0 = planted.forwards[planted.forwards.relative_horizon == 0].merge(
        planted.settlements, on=["group", "target_period"])
    assert np.allclose(h0["forward_value"], h0["settlement"])
    for frame in planted.monthly.values():
        assert "settlement" in frame.columns and "expectation" not in frame.columns


def test_generated_inputs_carry_the_synthetic_data_note(planted):
    assert any("synthetic" in note for note in planted.notes)
    # the note belongs to generated data only, not to the list every job shares
    assert not any("synthetic" in text for text in svc.ASSUMPTIONS)


def test_backtest_folds_are_the_tuning_as_of_months(planted):
    frame = planted.monthly["GOE_NW"]
    table = svc.build_vintage_table(frame, planted.features, 3)
    initial, n_folds = 14, 5
    cv = svc.make_cv(table, initial, n_folds)
    months = list(frame["date"])
    fold_dates = [pd.Timestamp(split.get_vintage_info()["vintage_date"]) for split in cv]
    assert fold_dates == months[initial - 1: initial - 1 + n_folds]


def test_null_variant_ignores_planted_strength():
    a = svc.inputs_from_generator("null", 0.5, 7, 900, 2, 0.35)
    b = svc.inputs_from_generator("null", 5.0, 7, 900, 2, 0.35)
    pd.testing.assert_frame_equal(a.forwards, b.forwards)


def test_vintage_table_is_point_in_time(planted):
    frame = planted.monthly["GOE_NW"]
    table = svc.build_vintage_table(frame, planted.features, 3)
    assert (table["as_of_date"] >= table["date"]).all()
    v = frame["date"].iloc[20]
    fit, pred = svc._frames_for(table, v)
    assert (fit["publication_date"] <= v).all()
    assert (pred["publication_date"] == v).all()
    assert "settlement" not in pred.columns
    assert fit["date"].max() < v  # the as-of month itself is not yet published
    assert pred["date"].min() == v and pred["date"].max() <= v + pd.DateOffset(months=svc.MAX_HORIZON)


def test_integrity_guard_still_fires_on_look_ahead(planted):
    from py_signals.exceptions import VintageIntegrityError
    from py_signals.tidymodels import vintaged_forecast_from_predictions

    table = svc.build_vintage_table(planted.monthly["GOE_NW"], planted.features, 3)
    v = planted.monthly["GOE_NW"]["date"].iloc[20]
    fit, pred = svc._frames_for(table, v)
    pred = pred.assign(publication_date=v + pd.Timedelta(days=40))
    with pytest.raises(VintageIntegrityError):
        vintaged_forecast_from_predictions({v: (fit, pred, np.zeros(len(pred)))})


def test_holm_and_wilson():
    adj = svc.holm([0.01, 0.04, 0.5, float("nan")])
    assert adj[0] == pytest.approx(0.03) and adj[1] == pytest.approx(0.08) and np.isnan(adj[3])
    lo, hi = svc.wilson(7, 10)
    assert 0.3 < lo < 0.7 < hi < 0.95


def test_upload_requires_curve_columns_and_numeric_drivers():
    fund = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=5), "x": range(5)})
    with pytest.raises(ValueError, match="curve file is missing"):
        svc.inputs_from_upload(fund, pd.DataFrame({"target_period": ["2020-01"]}))


def test_upload_roundtrip_matches_generator(planted):
    gen = svc.load_generator()
    daily = gen.generate_synthetic_data(n_samples=900, random_seed=7, n_groups=2)
    fwd, sett = gen.generate_forward_settlement(daily, "planted", random_seed=7)
    curve = fwd.merge(sett[["group", "target_period", "settlement"]], on=["group", "target_period"])
    curve = curve.rename(columns={"forward_price": "forward_price"})[
        ["group", "observation_date", "target_period", "forward_price", "settlement"]]
    got = svc.inputs_from_upload(daily.drop(columns=[svc.TARGET_COLUMN]), curve)
    assert set(got.monthly) == set(planted.monthly)
    merged = got.forwards.merge(planted.forwards, on=["group", "observation_date", "target_period"])
    assert np.allclose(merged["forward_value_x"], merged["forward_value_y"])


def test_too_few_months_is_a_clear_error(planted):
    cfg = svc.AsofConfig(min_train_months=36)
    with pytest.raises(ValueError, match="need more months"):
        svc.run_variant(planted, cfg, "planted")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("asof_backend")
    for name in ("UPLOAD_DIR", "RESULTS_DIR", "WORKFLOWS_DIR"):
        os.environ[name] = str(root / name.lower())
    from fastapi.testclient import TestClient

    from main import app

    with TestClient(app) as test_client:
        yield test_client


def test_options_endpoint(client):
    body = client.get("/api/signals/asof/options").json()
    assert {c["id"] for c in body["candidates"]} == set(svc.CANDIDATES)
    assert body["generator_available"] is True
    assert "equity_curve" in body["figure_kinds"]


@pytest.mark.parametrize("payload", [
    {"variants": []}, {"variants": ["bogus"]}, {"planted_strength": -1}, {"n_groups": 1},
    {"trade_params": {"exit_fraction": 3}}, {"data_source": "upload"},
])
def test_run_rejects_bad_requests(client, payload):
    response = client.post("/api/signals/asof/run", json=payload)
    assert response.status_code in (400, 422)


def test_unknown_job_and_figure_are_404(client):
    assert client.get("/api/signals/figure/nope/equity_curve").status_code == 404


def _poll(client, job_id, timeout=3000):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/signals/status/{job_id}").json()
        if body["status"] != "running":
            return body
        time.sleep(1.0)
    raise AssertionError("job did not finish")


@pytest.mark.slow
def test_full_job_planted_vs_null(client):
    payload = {"planted_strength": 1.0, "seed": 42, "n_samples": 1500, "min_train_months": 14,
               "variants": ["planted", "null"]}
    start = client.post("/api/signals/asof/run", json=payload)
    assert start.status_code == 200, start.text
    job_id = start.json()["job_id"]
    job = _poll(client, job_id)
    assert job["status"] == "completed", job.get("error")
    result = job["result"]
    assert result["label"] == "Research signal — not investment advice"
    assert set(result["variants"]) == {"planted", "null"}
    assert result["comparison"]["available"] is True
    assert any("synthetic" in text for text in result["assumptions"])
    for name, v in result["variants"].items():
        # every candidate is fitted on the generator data
        fitted = {r["candidate"] for r in v["error_by_horizon"]}
        assert v["candidate_errors"] == {}
        assert fitted == set(svc.CANDIDATES)
        # every candidate is scored at every tuning as-of date
        assert {d["n_asof"] for d in v["direction_by_horizon"]} == {v["n_tuning_asof"]}
        assert {r["horizon"] for r in v["error_by_horizon"]} == set(range(1, 7))
        rmse = np.array([r["rmse"] for r in v["error_by_horizon"]], dtype=float)
        assert np.isfinite(rmse).all() and rmse.std() > 0
        for d in v["direction_by_horizon"]:
            assert d["ci_lower"] <= d["hit_rate"] <= d["ci_upper"]
        assert v["selection"]["chosen"] in svc.CANDIDATES
        # selection and tuning stats never use the holdout: horizon table has both slices, flagged
        assert {r["slice"] for r in v["signal_by_horizon"]} == {"tuning", "holdout"}
        assert v["n_tuning_asof"] + v["n_holdout_asof"] == v["n_asof_dates"]
        assert v["trade"]["status"] in ("ok", "no_entry_horizon")
        if v["trade"]["status"] == "ok":
            assert v["trade"]["holdout_scored_count"] >= 1
            assert set(v["trade"]["params"]) == set(svc.TRADE_PARAM_KEYS)
    # the planted effect is recovered on the tuning slice
    assert result["variants"]["planted"]["signal_detected"] is True
    ic = [r["ic"] for r in result["variants"]["planted"]["signal_by_horizon"] if r["slice"] == "tuning"]
    assert max(ic) > 0.3
    for variant in ("planted", "null"):
        for kind in svc.FIGURE_KINDS:
            fig = client.get(f"/api/signals/figure/{job_id}/{kind}", params={"variant": variant})
            assert fig.status_code == 200, (variant, kind, fig.text)
            assert fig.json()["variant"] == variant
    assert client.get(f"/api/signals/figure/{job_id}/equity_curve", params={"variant": "zzz"}).status_code == 404
