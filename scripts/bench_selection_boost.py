"""Holdout accuracy and wall time for selection recipes on the five models.

The small frame matches the holdout tests. The large frame is normalize +
outcome-correlation selection with explicit tree counts, which is the
dashboard-shaped case used to decide whether a fit-path change is worth it.

Prints one JSON object. Does not change defaults.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import time

import numpy as np
import pandas as pd

from py_parsnip.models.arima_boost import arima_boost
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.gam_boost import gam_boost
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.lm_boost import lm_boost
from py_recipes import recipe
from py_rsample import initial_time_split
from py_workflows.workflow import Workflow
from py_yardstick.metrics import mae, r_squared, rmse


def _frame(n, p, seed):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    data = {"x1": x1, "decoy": 0.85 * x1 + 0.05 * rng.normal(size=n)}
    for i in range(p - 2):
        data[f"n{i}"] = rng.normal(size=n)
    data["y"] = 2.0 * x1 + 0.2 * rng.normal(size=n)
    data["date"] = pd.date_range("2018-01-01", periods=n, freq="D")
    return pd.DataFrame(data)


def _models(trees):
    return {
        "linear_reg": linear_reg(engine="sklearn"),
        "boost_tree": boost_tree(
            trees=trees, tree_depth=3, learn_rate=0.1, seed=0, engine="xgboost"
        ),
        "lm_boost": lm_boost(
            trees=trees,
            tree_depth=2,
            learn_rate=0.1,
            penalty=0.1,
            mixture=0.0,
            engine="hybrid_lm_xgboost",
        ),
        "gam_boost": gam_boost(
            trees=min(trees, 20),
            tree_depth=2,
            learn_rate=0.1,
            n_splines=4,
            select_features=False,
            engine="hybrid_gam_xgboost",
        ),
        "arima_boost": arima_boost(
            seasonal_period=7,
            non_seasonal_ar=1,
            trees=min(trees, 20),
            tree_depth=2,
            learn_rate=0.1,
            engine="hybrid_arima_xgboost",
        ),
    }


def _recipe(train):
    return (
        recipe("y ~ .", train)
        .step_normalize()
        .step_select_corr("y", threshold=0.3, method="outcome")
    )


def _vif_recipe(train):
    return recipe("y ~ .", train).step_normalize().step_vif(threshold=10.0, outcome="y")


def _one(model, df, recipe_fn=_recipe):
    split = initial_time_split(df, prop=0.8, date_column="date")
    train, test = split.training(), split.testing()
    t0 = time.perf_counter()
    fit = Workflow().add_recipe(recipe_fn(train)).add_model(model).fit(train)
    fit_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    preds = fit.predict(test)
    predict_sec = time.perf_counter() - t1
    estimate = preds[".pred"]
    truth = test["y"]
    kept = [
        c
        for c in fit.pre.bake(train).columns
        if c not in ("y", "date")
    ]
    return {
        "fit_sec": round(fit_sec, 3),
        "predict_sec": round(predict_sec, 3),
        "rmse": round(float(rmse(truth, estimate)["value"].iloc[0]), 4),
        "mae": round(float(mae(truth, estimate)["value"].iloc[0]), 4),
        "r_squared": round(float(r_squared(truth, estimate)["value"].iloc[0]), 4),
        "n_selected": len(kept),
        "selected": kept,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
    }


def _profile(model, df, limit=12):
    splitter = {"out": None}

    def run():
        splitter["out"] = _one(model, df)

    buf = io.StringIO()
    prof = cProfile.Profile()
    prof.enable()
    run()
    prof.disable()
    stats = pstats.Stats(prof, stream=buf).sort_stats("cumulative")
    stats.print_stats(limit)
    lines = [
        line.strip()
        for line in buf.getvalue().splitlines()
        if line.strip() and not line.startswith(" ")
    ]
    # pstats header rows are indented; keep the function rows.
    func_rows = [
        line.strip()
        for line in buf.getvalue().splitlines()
        if "(" in line and "function calls" not in line and "ncalls" not in line
    ][:limit]
    return splitter["out"], func_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sha", default="working-tree")
    parser.add_argument("--large-rows", type=int, default=40000)
    parser.add_argument("--large-predictors", type=int, default=30)
    parser.add_argument("--trees", type=int, default=40)
    args = parser.parse_args()

    small = _frame(220, 8, seed=0)
    models = _models(25)
    accuracy = {name: _one(model, small) for name, model in models.items()}

    large = _frame(args.large_rows, args.large_predictors, seed=7)
    large_models = _models(args.trees)
    large_out = {}
    profiles = {}
    for name in ("boost_tree", "lm_boost"):
        measured, rows = _profile(large_models[name], large)
        large_out[name] = measured
        profiles[name] = rows
    large_out["boost_tree_vif"] = _one(
        large_models["boost_tree"], large, recipe_fn=_vif_recipe
    )

    print(
        json.dumps(
            {
                "sha": args.sha,
                "accuracy_small": accuracy,
                "large": large_out,
                "profile_top": profiles,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
