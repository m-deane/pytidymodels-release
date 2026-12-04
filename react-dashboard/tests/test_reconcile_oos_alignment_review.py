"""OOS reconciliation: residual date alignment (L3) and warning filtering (L4).

Groups are fitted on different training spans, so their residuals cover
different dates. The OOS route must pair residuals by date (inner join),
as the in-sample path does, and report how many dates it dropped. It must
also only silence the in-sample ``reconcile()`` notice, not every
``UserWarning``.
"""

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

pytest.importorskip("py_reconcile")

from py_parsnip import linear_reg  # noqa: E402
from py_reconcile import HierarchySpec, MinTrace  # noqa: E402
from py_workflows import Workflow  # noqa: E402
from py_workflows.nested_workflow_fit import NestedWorkflowFit  # noqa: E402

START = pd.Timestamp("2021-01-01")
# (region, store, first day, last day exclusive): spans differ per group.
SPANS = [("East", "S1", 0, 40), ("East", "S2", 10, 50), ("West", "S3", 5, 50)]
PAYLOAD = {
    "hierarchy_spec": {"group_columns": ["region", "store"], "total_name": "Total"},
    "workflow_id": "job1",
    "new_data_file_id": "newdata",
}


def _rows(spans, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for region, store, lo, hi in spans:
        for t in range(lo, hi):
            x = rng.normal()
            rows.append(
                {
                    "region": region,
                    "store": store,
                    "date": START + pd.Timedelta(int(t), unit="D"),
                    "x": x,
                    "y": 10 + 2 * x + 0.05 * t + rng.normal(scale=0.5),
                }
            )
    return pd.DataFrame(rows)


def _fit(train):
    wf = Workflow().add_formula("y ~ x").add_model(linear_reg())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wf.fit_nested(train, group_col="store", min_group_size=10)


@pytest.fixture
def env(tmp_path, monkeypatch):
    from config import settings

    results, uploads = tmp_path / "results", tmp_path / "uploads"
    results.mkdir()
    uploads.mkdir()
    monkeypatch.setattr(settings, "RESULTS_DIR", results)
    monkeypatch.setattr(settings, "UPLOAD_DIR", uploads)

    nested = _fit(_rows(SPANS, 0))
    joblib.dump({"lm": nested}, results / "job1_nested.pkl")
    new = _rows([(r, s, 50, 55) for r, s, _, _ in SPANS], 1)
    new.to_csv(uploads / "newdata.csv", index=False)
    from main import app

    return TestClient(app), nested, new


def _date_aligned(nested):
    """Expected bottom residual frame: pivot on date, keep common dates only."""
    cols = {}
    for region, store, _, _ in SPANS:
        out = nested.group_fits[store].extract_outputs()[0]
        tr = out[out["split"] == "train"]
        cols[f"{region}/{store}"] = pd.Series(
            tr["residuals"].to_numpy(), index=pd.to_datetime(tr["date"]).to_numpy()
        )
    return pd.DataFrame(cols).dropna(how="any").sort_index()


def test_residual_frame_aligns_on_date_not_tail(env):
    from api.routes.reconcile import _oos_residual_frame

    _, nested, _ = env
    bottom_of = {s: f"{r}/{s}" for r, s, _, _ in SPANS}
    frame, note = _oos_residual_frame(nested, bottom_of)
    expected = _date_aligned(nested)
    # Common dates are days 10..39 (S1 ends at 39, S2 starts at 10).
    assert len(frame) == 30
    assert frame.index.min() == START + pd.Timedelta(10, unit="D")
    assert frame.index.max() == START + pd.Timedelta(39, unit="D")
    pd.testing.assert_frame_equal(frame[expected.columns], expected, check_freq=False)
    # The old tail alignment would pair S1's days 10..39 with S2's 20..49.
    s2_tail = nested.get_group_residuals()["S2"].to_numpy()[-30:]
    assert not np.allclose(frame["East/S2"].to_numpy(), s2_tail)
    # Union of dates is 0..49 (50 dates); 20 are not shared by every group.
    assert "20 of 50" in note


def test_mint_shrink_route_uses_date_aligned_covariance(env):
    client, nested, new = env
    r = client.post("/api/reconcile/reconcile", json={**PAYLOAD, "method": "mint_shrink"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["is_coherent"] is True
    assert any("20 of 50" in w for w in body["warnings"])

    spec = HierarchySpec.from_groups(new, levels=["region", "store"], total_name="Total")
    bottom = _date_aligned(nested)[list(spec.bottom_names)]
    resid = pd.DataFrame(
        bottom.to_numpy() @ np.asarray(spec.S).T, columns=list(spec.names), index=bottom.index
    )
    exp = nested.reconcile(spec, MinTrace("mint_shrink"), new_data=new, residuals=resid)
    for name in exp.forecasts.columns:
        assert body["reconciled_forecasts"][name] == pytest.approx(exp.forecasts[name].tolist())


def test_equal_spans_report_no_dropped_dates(tmp_path, monkeypatch):
    from config import settings

    results, uploads = tmp_path / "results", tmp_path / "uploads"
    results.mkdir()
    uploads.mkdir()
    monkeypatch.setattr(settings, "RESULTS_DIR", results)
    monkeypatch.setattr(settings, "UPLOAD_DIR", uploads)
    same = [(r, s, 0, 40) for r, s, _, _ in SPANS]
    joblib.dump({"lm": _fit(_rows(same, 0))}, results / "job1_nested.pkl")
    _rows([(r, s, 40, 45) for r, s, _, _ in SPANS], 1).to_csv(uploads / "newdata.csv", index=False)
    from main import app

    r = TestClient(app).post("/api/reconcile/reconcile", json={**PAYLOAD, "method": "mint_wls"})
    assert r.status_code == 200, r.text
    assert r.json()["warnings"] == []


def test_disjoint_spans_rejected_400(tmp_path, monkeypatch):
    from config import settings

    results, uploads = tmp_path / "results", tmp_path / "uploads"
    results.mkdir()
    uploads.mkdir()
    monkeypatch.setattr(settings, "RESULTS_DIR", results)
    monkeypatch.setattr(settings, "UPLOAD_DIR", uploads)
    disjoint = [("East", "S1", 0, 20), ("East", "S2", 20, 40), ("West", "S3", 40, 60)]
    joblib.dump({"lm": _fit(_rows(disjoint, 0))}, results / "job1_nested.pkl")
    _rows([(r, s, 60, 65) for r, s, _, _ in disjoint], 1).to_csv(
        uploads / "newdata.csv", index=False
    )
    from main import app

    r = TestClient(app).post("/api/reconcile/reconcile", json={**PAYLOAD, "method": "mint_wls"})
    assert r.status_code == 400
    assert "common date" in r.json()["detail"]


def test_only_in_sample_warning_is_silenced(env, monkeypatch):
    client, _, _ = env
    original = NestedWorkflowFit.reconcile

    def noisy(self, *args, **kwargs):
        warnings.warn(
            "reconcile(): new_data=None — reconciling on in-sample (training) predictions.",
            UserWarning,
        )
        warnings.warn("unrelated review warning", UserWarning)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(NestedWorkflowFit, "reconcile", noisy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = client.post("/api/reconcile/reconcile", json={**PAYLOAD, "method": "bottom_up"})
    assert r.status_code == 200, r.text
    messages = [str(w.message) for w in caught]
    assert "unrelated review warning" in messages
    assert not any(m.startswith("reconcile(): new_data=None") for m in messages)


def test_residual_frame_never_densifies_date_union(env, monkeypatch):
    # Vercel review on #493: building pd.DataFrame(dated) first allocates
    # n_groups x n_union_dates cells, so disjoint training spans could make one
    # request allocate unbounded memory. The frame must be built on the common
    # dates only. Every DataFrame the helper builds is recorded (real fit, real
    # residuals) and none may be wider in rows than the 30 common dates.
    import api.routes.reconcile as rec

    _, nested, _ = env
    bottom_of = {s: f"{r}/{s}" for r, s, _, _ in SPANS}
    real_df = pd.DataFrame
    sizes = []

    def recording_df(*args, **kwargs):
        out = real_df(*args, **kwargs)
        sizes.append(len(out))
        return out

    # Patch only for the helper call; extract_outputs() runs inside it too, so
    # residuals are pulled first and the patch wraps the frame build alone.
    outputs = {g: f.extract_outputs() for g, f in nested.group_fits.items()}
    monkeypatch.setattr(
        type(next(iter(nested.group_fits.values()))),
        "extract_outputs",
        lambda self: outputs[next(g for g, f in nested.group_fits.items() if f is self)],
    )
    monkeypatch.setattr(rec.pd, "DataFrame", recording_df)
    frame, note = rec._oos_residual_frame(nested, bottom_of)
    monkeypatch.setattr(rec.pd, "DataFrame", real_df)
    assert len(frame) == 30
    assert sizes and max(sizes) <= 30, sizes  # union is 50 dates
    assert "20 of 50" in note
