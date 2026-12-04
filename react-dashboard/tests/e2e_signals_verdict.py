"""Non-fabrication verdict for a signals job, run through the real service layer."""

import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backend"))


def run_signals_config(config: Dict[str, Any], verdict) -> None:
    from services import signals_service as svc
    from signals_fixture import build

    spec = config["signals"]
    expect = config.get("_expect", {})
    tables = build(Path(tempfile.gettempdir()) / "signals_e2e_fixture")
    ds = svc.build_dataset(
        pd.read_csv(tables["fundamentals"]), pd.read_csv(tables["forwards"]),
        pd.read_csv(tables["settlements"]), spec["target"], spec["drivers"],
        spec.get("product_type", "outright"))
    dates = [f"{d:%Y-%m-%d}" for d in svc.list_vintages(ds)[-spec.get("n_forecast_dates", 24):]]
    _, result = svc.run_signals(ds, dates, spec.get("model", "linear_reg"))
    panel = result["panel"]

    div = panel["divergence"].to_numpy(dtype=float)
    verdict.record("divergence_finite", bool(np.isfinite(div).all()) and len(div) > 100,
                   f"{int(np.isfinite(div).sum())}/{len(div)} finite")
    verdict.record("divergence_not_constant", float(np.nanstd(div)) > 1e-9, f"std={np.nanstd(div):.4g}")
    fair = panel["fundamental_value"].to_numpy(dtype=float)
    verdict.record("fair_values_vary", float(np.nanstd(fair)) > 1e-9, f"std={np.nanstd(fair):.4g}")
    verdict.record("fair_value_point_in_time",
                   bool((pd.to_datetime(panel["data_vintage"]) <= pd.to_datetime(panel["observation_date"])).all()),
                   "data_vintage <= observation_date on every row")
    verdict.record("complete_cohorts", result["n_complete_cohorts"] >= expect.get("min_complete_cohorts", 10),
                   f"{result['n_complete_cohorts']} complete cohorts")
    conf = str(result["assessment"].get("confidence"))
    verdict.record("confidence_not_insufficient", "insufficient" not in conf.lower(), conf)
    metrics = result["metrics"]
    verdict.record("metrics_finite", bool(np.isfinite(metrics["value"].to_numpy(dtype=float)).all()),
                   metrics[["metric", "value"]].to_dict("records").__repr__())
    verdict.summary = {"n_rows": result["n_rows"], "n_complete_cohorts": result["n_complete_cohorts"],
                       "verdict": result["overall_verdict"]}


def run_asof_signal_config(config: Dict[str, Any], verdict) -> None:
    """Real as-of job (generated planted + null data) through the service layer; refuses fabricated output."""
    from services import asof_signal_service as svc

    spec = config["asof_signal"]
    expect = config.get("_expect", {})
    cfg = svc.AsofConfig(
        planted_strength=spec.get("planted_strength", 1.0), seed=spec.get("seed", 42),
        n_samples=spec.get("n_samples", 1500), n_groups=spec.get("n_groups", 2),
        min_train_months=spec.get("min_train_months", 14), n_jobs=spec.get("n_jobs", 4),
        trade_overrides=spec.get("trade_params", {}))
    result, figures = svc.run_job(cfg)
    variants = result["variants"]
    for name, v in variants.items():
        err = np.array([r["rmse"] for r in v["error_by_horizon"]], dtype=float)
        verdict.record(f"{name}:rmse_finite_varying", bool(np.isfinite(err).all() and err.std() > 1e-9),
                       f"{len(err)} cells, std={err.std():.4g}")
        ids = {r["candidate"] for r in v["error_by_horizon"]}
        verdict.record(f"{name}:candidates_fitted_or_reported",
                       ids | set(v["candidate_errors"]) >= set(svc.CANDIDATES),
                       f"fitted={sorted(ids)} errors={v['candidate_errors']}")
        hit = np.array([r["hit_rate"] for r in v["direction_by_horizon"]], dtype=float)
        verdict.record(f"{name}:hit_rate_in_unit_interval", bool(((hit >= 0) & (hit <= 1)).all()), f"{len(hit)} cells")
        verdict.record(f"{name}:holdout_disjoint", v["n_tuning_asof"] + v["n_holdout_asof"] == v["n_asof_dates"]
                       and v["n_holdout_asof"] >= 1, f"{v['n_tuning_asof']}+{v['n_holdout_asof']}")
        verdict.record(f"{name}:figures", set(figures[name]) == set(svc.FIGURE_KINDS), f"{sorted(figures[name])}")
        t = v["trade"]
        if t["status"] == "ok":
            verdict.record(f"{name}:trades_costed", t["params"]["cost_per_trade"] > 0, str(t["params"]))
    verdict.record("planted_detected", bool(variants["planted"]["signal_detected"]), result["comparison"]["verdict"])
    verdict.record("null_not_detected", not variants["null"]["signal_detected"] or expect.get("allow_null_false_positive", False),
                   result["comparison"]["verdict"], warn=True)
    verdict.summary = {"comparison": result["comparison"], "chosen": {k: v["selection"]["chosen"] for k, v in variants.items()}}
