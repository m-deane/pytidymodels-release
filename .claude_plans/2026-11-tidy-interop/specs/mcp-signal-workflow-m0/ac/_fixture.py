"""Fixture for the MCP run_signal_workflow M+0 acceptance checks (copied from
tests/test_mcp/test_signals_tool.py::env so the checks do not depend on pytest)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "tests"))

from py_parsnip import linear_reg  # noqa: E402
from py_workflows import workflow  # noqa: E402
from test_mcp.conftest import make_mock_ctx  # noqa: E402


def payload(text):
    start = text.index("```json") + len("```json")
    return json.loads(text[start : text.index("```", start)])


def env(date_col="date", pub_col="publication_date"):
    rng = np.random.default_rng(0)
    months = pd.date_range("2020-01-01", periods=48, freq="MS")
    x = rng.normal(size=48)
    y = 2.0 * x + rng.normal(scale=0.3, size=48)
    data = pd.DataFrame({date_col: months, pub_col: months - pd.Timedelta(days=45), "x": x, "y": y})
    vintages = list(pd.date_range("2022-01-01", periods=12, freq="MS"))
    fwd, sett = [], []
    for v in vintages:
        for h in range(1, 4):
            tp = (v + pd.DateOffset(months=h)).strftime("%Y-%m")
            fwd.append((v, tp, float(rng.normal())))
    for tp in sorted({r[1] for r in fwd}):
        sett.append((tp, float(rng.normal())))
    for tp in sorted({r[1] for r in fwd}):
        fwd.append((pd.Timestamp(tp + "-01"), tp, float(rng.normal())))
    forwards = pd.DataFrame(fwd, columns=["observation_date", "target_period", "forward_value"])
    settlements = pd.DataFrame(sett, columns=["settlement_period", "settlement_value"])
    train = data.iloc[:24].rename(columns={date_col: "date", pub_col: "publication_date"})
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train)
    ctx = make_mock_ctx()
    ids = {
        "model_id": ctx.lifespan_context.models.register(fit, "linear_reg", "sklearn"),
        "data_dataset_id": ctx.lifespan_context.datasets.register(data, "d"),
        "forwards_dataset_id": ctx.lifespan_context.datasets.register(forwards, "f"),
        "settlements_dataset_id": ctx.lifespan_context.datasets.register(settlements, "s"),
    }
    return ctx, ids, json.dumps([v.strftime("%Y-%m-%d") for v in vintages])
