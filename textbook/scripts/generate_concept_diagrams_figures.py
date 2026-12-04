#!/usr/bin/env python3
"""Redraw the book's imported concept diagrams in ayu dark.

    python textbook/scripts/generate_concept_diagrams_figures.py [OUT_DIR] [name ...]

Written 2026-12-03. These diagrams came in with the 2026-09-15 import as PNGs
with no generator. Each function below redraws one of them box for box: the same
boxes, labels, arrows, table values and meaning, at the same file name.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ayu_diagram import (BLUE, BORDER, CYAN, GREEN, GREY, MUTED, ORANGE, PANEL, PURPLE, RED,  # noqa: E402
                          TEXT, Canvas, mix)

FIGS = {}


def fig(fn):
    FIGS[fn.__name__ + ".png"] = fn
    return fn


@fig
def ch01_engine_abstraction(out):
    c = Canvas(512, title="The Engine Abstraction: One Spec, Many Backends", title_y=20)
    c.card(348, 98, 676, 206, BLUE, "boost_tree(trees=500)", size=12)
    for x, col, name, eng, lx in [(210, GREEN, "XGBoost", "xgboost", 328), (512, ORANGE, "LightGBM", "lightgbm", 507),
                                  (812, PURPLE, "CatBoost", "catboost", 690)]:
        c.card(x - 108, 310, x + 108, 389, col, name, size=11)
        c.arrow(512, 200, x, 314, lw=2)
        c.text(lx, 249, f'engine="{eng}"', size=10, color=MUTED, mono=True)
    c.text(512, 436, "Same fit() / predict() / extract_outputs() API for all engines", size=10.5, color=TEXT)
    return c.save("ch01_engine_abstraction.png", out)


@fig
def ch01_package_dependency_map(out):
    c = Canvas(680, title="py-tidymodels Package Dependency Map", title_y=18)
    layers = [("Extensions", PURPLE, 140), ("Orchestration", ORANGE, 296), ("Processing", BLUE, 452),
              ("Foundation", GREEN, 608)]
    for name, col, y in layers:
        c.text(34, y, name, size=10, color=col, rotation=90)
    pos = {}

    def node(name, x, y, col):
        c.card(x - 100, y - 27, x + 100, y + 27, col, name, size=10)
        pos[name] = (x, y)

    for n, x in [("py-interpret", 108), ("py-stacks", 310), ("py-story", 562), ("py-mlflow", 813)]:
        node(n, x, 140, PURPLE)
    for n, x in [("py-tune", 360), ("py-workflowsets", 662)]:
        node(n, x, 296, ORANGE)
    for n, x in [("py-recipes", 210), ("py-yardstick", 511), ("py-workflows", 813)]:
        node(n, x, 452, BLUE)
    for n, x in [("py-hardhat", 210), ("py-parsnip", 511), ("py-rsample", 813)]:
        node(n, x, 608, GREEN)
    edges = [("py-interpret", "py-workflows", 0.05), ("py-stacks", "py-workflowsets", 0.12),
             ("py-story", "py-workflows", 0.05), ("py-mlflow", "py-workflows", 0.04),
             ("py-workflowsets", "py-tune", 0.08), ("py-workflowsets", "py-yardstick", 0.1),
             ("py-workflowsets", "py-workflows", -0.05), ("py-tune", "py-workflows", 0.03),
             ("py-tune", "py-yardstick", -0.1), ("py-tune", "py-rsample", 0.05),
             ("py-workflows", "py-recipes", 0.08), ("py-workflows", "py-hardhat", 0.08),
             ("py-workflows", "py-parsnip", -0.05), ("py-recipes", "py-hardhat", 0.04),
             ("py-yardstick", "py-parsnip", 0.04)]
    for a, b, rad in edges:
        (x0, y0), (x1, y1) = pos[a], pos[b]
        sy = 1 if y1 > y0 else -1
        if y1 == y0:
            c.arrow(x0, y0 - 27, x1, y1 - 27, rad=-0.15 if x1 > x0 else 0.15, lw=1.3)
        else:
            c.arrow(x0, y0 + 27 * sy, x1, y1 - 27 * sy, rad=rad, lw=1.3)
    return c.save("ch01_package_dependency_map.png", out)


@fig
def ch02_reshape_melt_pivot(out):
    c = Canvas(335, width_px=1785)
    c.text(256, 15, "Wide Format", size=12, weight="bold")
    c.text(767, 15, "Long Format (after melt)", size=12, weight="bold")
    c.table(8, 120, 124.5, 22.5, ["model", "rmse", "mae", "r2"],
            [["linear", "25,000", "18,000", "0.72"], ["forest", "22,000", "16,000", "0.81"],
             ["boost", "21,000", "15,500", "0.84"]], BLUE, size=8.5)
    rows = []
    vals = {"rmse": ["25,000", "22,000", "21,000"], "mae": ["18,000", "16,000", "15,500"], "r2": ["0.72", "0.81", "0.84"]}
    for m in ["rmse", "mae", "r2"]:
        for mod, v in zip(["linear", "forest", "boost"], vals[m]):
            rows.append([mod, m, v])
    c.table(518, 84, 166, 16.5, ["model", "metric", "value"], rows, ORANGE, size=8)
    c.box(292, 311, 732, 330, fill=mix(ORANGE, 0.25), edge=ORANGE, r=3)
    c.text(512, 320.5, 'wide.melt(id_vars="model", var_name="metric", value_name="value")', size=8.5, mono=True)
    return c.save("ch02_reshape_melt_pivot.png", out)


@fig
def ch03_blueprint_contents(out):
    c = Canvas(600, title="Blueprint: Immutable Preprocessing Record", title_y=18)
    c.box(141, 69, 883, 578, fill=mix(ORANGE, 0.08), edge=ORANGE, lw=2.4, r=14)
    c.text(512, 115, "Blueprint", size=14, color=ORANGE)
    items = [("Formula", '"sale_price ~ gr_liv_area + year_built + neighborhood"', BLUE),
             ("Factor Levels", '{"neighborhood": ["CollgCr", "Veenker", "Crawfor", ...]}', GREEN),
             ("Column Order", '["gr_liv_area", "year_built", "neighborhood_CollgCr", ...]', PURPLE),
             ("Outcome Column", '"sale_price"', RED),
             ("Column Types", '{"gr_liv_area": float64, "year_built": int64, ...}', CYAN)]
    for i, (h, body, col) in enumerate(items):
        y0 = 152 + i * 83
        c.box(201, y0, 822, y0 + 67, fill=mix(col, 0.2), edge=mix(col, 0.45), r=6)
        c.text(241, y0 + 21, h, size=11, color=col, ha="left")
        c.text(241, y0 + 43, body, size=9, mono=True, ha="left")
    return c.save("ch03_blueprint_contents.png", out)


@fig
def ch03_three_dataframe_output(out):
    c = Canvas(350, title="extract_outputs() \u2192 Three Standardized DataFrames", title_y=14, title_size=12)
    for x, col, t1, t2 in [(172, GREEN, "1. Outputs", "(Observation-Level)"), (512, BLUE, "2. Coefficients", "(Model Parameters)"),
                           (852, ORANGE, "3. Stats", "(Model-Level Metrics)")]:
        c.text(x, 51, t1, size=10.5, color=col)
        c.text(x, 67, t2, size=10.5, color=col)
    c.table(7, 158, 82.5, 20.5, ["actuals", "forecast", "residuals", "split"],
            [["215000", "212346", "2654", "train"], ["105000", "108234", "-3234", "train"],
             ["172000", "175890", "-3890", "test"], ["244000", "239012", "4988", "test"]], GREEN, size=7.5)
    c.table(347, 158, 82.5, 20.5, ["variable", "coefficient", "std_error", "p_value"],
            [["Intercept", "-29876", "5432", "0.000"], ["gr_liv_area", "110.56", "4.32", "0.000"],
             ["year_built", "548.23", "78.91", "0.000"], ["neighborhood", "12045", "3421", "0.001"]], BLUE, size=7.5)
    c.table(687, 158, 165, 20.5, ["metric", "value"],
            [["rmse", "23456.78"], ["mae", "17234.56"], ["r2", "0.82"], ["adj_r2", "0.81"]], ORANGE, size=7.5)
    return c.save("ch03_three_dataframe_output.png", out)


@fig
def ch03_unified_api(out):
    c = Canvas(460, title="py-tidymodels Unifies Two Modeling Ecosystems", title_y=17)
    for x0, x1, col, name, l1, l2, note in [
            (21, 340, RED, "scikit-learn", "model.fit(X, y)", "model.predict(X)", "Separate X and y"),
            (684, 1002, PURPLE, "statsmodels", "OLS.from_formula(f, data)", "result.predict(data)", "Formula-based API")]:
        cx = (x0 + x1) / 2
        c.box(x0, 91, x1, 255, fill=mix(col, 0.18), edge=mix(col, 0.4), r=8)
        c.text(cx, 125, name, size=11.5, color=col)
        c.text(cx, 161, l1, size=8.5, mono=True)
        c.text(cx, 190, l2, size=8.5, mono=True)
        c.text(cx, 220, note, size=8, color=MUTED)
    c.box(290, 281, 734, 445, fill=mix(GREEN, 0.18), edge=GREEN, lw=1.8, r=8)
    c.text(512, 314, "py-tidymodels (Unified)", size=11.5, color=GREEN)
    for y, s in [(351, "spec.fit(formula, data=train)"), (383, "fit.predict(test)"), (413, "fit.extract_outputs()")]:
        c.text(512, y, s, size=9, mono=True)
    c.arrow(182, 248, 382, 289, lw=2)
    c.arrow(842, 248, 642, 289, lw=2)
    return c.save("ch03_unified_api.png", out)


@fig
def ch06_prediction_output(out):
    c = Canvas(400, title="Prediction Output Formats", title_y=16, title_size=12)
    c.text(260, 64, 'Regression: type="numeric"', size=10.5, color=GREEN)
    c.text(763, 64, 'Classification: type="class" + type="prob"', size=10.5, color=BLUE)
    c.table(8, 141, 251.5, 30, ["index", ".pred"],
            [["0", "212,346"], ["1", "108,234"], ["2", "175,890"], ["3", "239,012"], ["4", "154,567"]], GREEN, size=8.5)
    c.table(512, 141, 125.75, 30, ["index", ".pred_class", ".pred_High", ".pred_Low"],
            [["0", "High", "0.82", "0.18"], ["1", "Low", "0.35", "0.65"], ["2", "High", "0.91", "0.08"],
             ["3", "Low", "0.22", "0.78"], ["4", "High", "0.67", "0.33"]], BLUE, size=8.5)
    return c.save("ch06_prediction_output.png", out)


@fig
def ch07_model_branching(out):
    c = Canvas(450, title="Workflow Branching: One Recipe, Many Models", title_y=18)
    c.card(46, 193, 338, 300, BLUE, "Base Recipe\n(shared preprocessing)", size=10.5)
    for y, col, spec, rmse, rad in [(111, GREEN, "linear_reg()", "RMSE: $28,400", -0.2),
                                    (246, ORANGE, "rand_forest(trees=200)", "RMSE: $23,200", 0.05),
                                    (382, PURPLE, "boost_tree(trees=300)", "RMSE: $21,500", 0.2)]:
        c.card(458, y - 29, 730, y + 29, col, spec, size=9.5, mono=True)
        c.box(776, y - 27, 978, y + 27, fill=PANEL, edge=col, lw=1.8, r=6)
        c.text(877, y, rmse, size=9.5)
        c.arrow(332, 246, 464, y if y == 246 else y + (1 if y > 246 else 0), rad=rad, lw=1.8)
        c.arrow(724, y, 782, y, lw=1.5)
    return c.save("ch07_model_branching.png", out)


@fig
def ch07_recipe_vs_formula(out):
    c = Canvas(450)
    c.text(256, 14, "Formula Path", size=12, color=BLUE)
    c.text(256, 31, "(Simple Preprocessing)", size=12, color=BLUE)
    c.text(767, 14, "Recipe Path", size=12, color=PURPLE)
    c.text(767, 31, "(Advanced Feature Engineering)", size=12, color=PURPLE)
    f_steps = ['add_formula("y ~ x1 + x2 + cat")', "Auto dummy encoding", "Column selection", "add_model(linear_reg())"]
    for i, s in enumerate(f_steps):
        y0 = 79 + i * 84
        col = GREEN if i == len(f_steps) - 1 else BLUE
        c.box(53, y0, 460, y0 + 49, fill=mix(col, 0.22), edge=mix(col, 0.5), r=4)
        c.text(256, y0 + 24.5, s, size=9.5, mono=True)
        if i:
            c.arrow(256, y0 - 35, 256, y0 - 2)
    c.text(256, 409, "Best for: tree-based models,\nquick exploration", size=8, color=MUTED)
    r_steps = ['recipe(train, "y ~ .")', "step_impute_median()", "step_dummy()", "step_interact()", "step_normalize()",
               "add_model(boost_tree())"]
    for i, s in enumerate(r_steps):
        y0 = 62 + i * 63
        col = GREEN if i == len(r_steps) - 1 else PURPLE
        c.box(564, y0, 970, y0 + 41, fill=mix(col, 0.22), edge=mix(col, 0.5), r=4)
        c.text(767, y0 + 20.5, s, size=9.5, mono=True)
        if i:
            c.arrow(767, y0 - 22, 767, y0 - 2)
    c.text(767, 431, "Best for: linear models, SVMs,\nserious feature engineering", size=8, color=MUTED)
    return c.save("ch07_recipe_vs_formula.png", out)


@fig
def ch07_workflow_lifecycle(out):
    c = Canvas(290, title="Workflow Lifecycle", title_y=14, title_size=12)
    c.text(259, 61, "Configuration Phase", size=10, color=BLUE)
    c.line([43, 498], [77, 77], color=BLUE, lw=1)
    c.text(763, 61, "Execution Phase", size=10, color=GREEN)
    c.line([526, 988], [77, 77], color=GREEN, lw=1)
    steps = [(GREY, "workflow()", "Specification"), (BLUE, "add_formula()\nor add_recipe()", "Specification"),
             (PURPLE, "add_model()", "Specification"), (GREEN, "fit(train)", "WorkflowFit"),
             (ORANGE, "predict(test)", "DataFrame"), (RED, "evaluate()", "DataFrame")]
    xs = [37, 196, 362, 520, 686, 852]
    for x0, (col, lab, typ) in zip(xs, steps):
        c.card(x0, 108, x0 + 142, 205, col, lab, size=8.5, mono=True)
        c.text(x0 + 71, 228, typ, size=7.5, color=MUTED)
    for a, b in zip(xs[:-1], xs[1:]):
        c.arrow(a + 136, 156.5, b + 4, 156.5, lw=1.4)
    return c.save("ch07_workflow_lifecycle.png", out)


@fig
def ch10_bootstrap(out):
    c = Canvas(330, title="Bootstrap Sampling: Drawing With Replacement", title_y=13, title_size=11)
    cols = [("Original Sample\n(n = 10)", list(range(10, 0, -1)), None),
            ("Bootstrap #1\n(with replacement)", [9, 8, 10, 8, 8, 4, 4, 7, 10, 5], "OOB: {1, 2, 3, 6}"),
            ("Bootstrap #2\n(with replacement)", [7, 8, 1, 8, 1, 5, 7, 8, 9, 10], "OOB: {2, 3, 4, 6}"),
            ("Bootstrap #3\n(with replacement)", [9, 3, 1, 1, 6, 8, 9, 9, 6, 4], "OOB: {2, 5, 7, 10}")]
    for k, (title, vals, oob) in enumerate(cols):
        x0 = 31 + k * 255
        c.text(x0 + 98, 53, title, size=8.5)
        for i, v in enumerate(vals):
            y0 = 84 + i * 23.4
            again = oob is not None and v in vals[i + 1:]  # drawn again further down
            col = BLUE if again else GREEN
            c.box(x0, y0, x0 + 196, y0 + 18.5, solid=col if again else None, fill=None if again else mix(GREEN, 0.55),
                  edge=None if again else mix(GREEN, 0.55), r=0)
            c.text(x0 + 98, y0 + 9.25, str(v), size=8.5, color="#0F1626" if again else TEXT)
        if oob:
            c.text(x0 + 98, 318, oob, size=7.5, color=RED)
    return c.save("ch10_bootstrap.png", out)


def _fold_axes(figsize, title):
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=figsize)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    return f, ax


def _save_plain(f, name, out):
    from _ayu_diagram import IMAGES, BG, ay
    import matplotlib.pyplot as plt
    path = (Path(out) if out else IMAGES) / name
    f.tight_layout()
    (ay._orig_savefig or type(f).savefig)(f, path, dpi=150, facecolor=BG)
    plt.close(f)
    return path


@fig
def ch10_cv_folds(out):
    from matplotlib.patches import Patch
    f, ax = _fold_axes((11.9, 4.65), "5-Fold Cross-Validation")
    for k in range(5):
        fold = k + 1
        for b in range(5):
            test = b == 5 - fold
            ax.barh(k, 1, left=b, height=0.68, color=RED if test else GREEN, edgecolor="#0F1626", lw=1.2)
    ax.set_yticks(range(5), [f"Fold {k + 1}" for k in range(5)])
    ax.set_xlim(0, 5.25)
    ax.set_xlabel("Data Blocks")
    ax.legend(handles=[Patch(color=GREEN, label="Training"), Patch(color=RED, label="Test")],
              loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return _save_plain(f, "ch10_cv_folds.png", out)


@fig
def ch10_repeated_cv(out):
    from matplotlib.patches import Patch
    f, ax = _fold_axes((11.9, 6.7), "Repeated Cross-Validation: 3 Repeats x 5 Folds = 15 Total Fits")
    ticks, labels = [], []
    for r in range(3):
        for k in range(5):
            y = -(r * 5.6 + k)
            for b in range(5):
                test = b == k
                ax.barh(y, 0.2, left=b * 0.2, height=0.6, color=RED if test else mix(GREEN, 0.8),
                        edgecolor="#0F1626", lw=1)
            ticks.append(y)
            labels.append(f"R{r + 1} F{k + 1}")
        ax.text(-0.075, -(r * 5.6) - 0.5, f"Repeat {r + 1}", ha="right", va="center", fontsize=10, color=TEXT,
                transform=ax.transData)
    ax.set_yticks(ticks, labels, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_xlabel("Data Proportion")
    ax.legend(handles=[Patch(color=mix(GREEN, 0.8), label="Training"), Patch(color=RED, label="Test (held out)")],
              loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return _save_plain(f, "ch10_repeated_cv.png", out)


@fig
def ch10_ts_cv_folds(out):
    from matplotlib.patches import Patch
    f, ax = _fold_axes((11.9, 4.65), "Time Series CV (Expanding Window)")
    for k in range(5):
        tr = 5 + k
        ax.barh(k, tr, left=0, height=0.68, color=GREEN, edgecolor="#0F1626", lw=1.2)
        ax.barh(k, 2, left=tr, height=0.68, color=RED, edgecolor="#0F1626", lw=1.2)
        ax.barh(k, 12 - tr - 2, left=tr + 2, height=0.68, color=GREY, alpha=0.35, edgecolor="#0F1626", lw=1.2)
    ax.set_yticks(range(5), [f"Fold {k + 1}" for k in range(5)])
    ax.set_xlim(0, 12.6)
    ax.set_xlabel("Time \u2192")
    ax.legend(handles=[Patch(color=GREEN, label="Training"), Patch(color=RED, label="Test"),
                       Patch(color=GREY, alpha=0.35, label="Unused")], loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return _save_plain(f, "ch10_ts_cv_folds.png", out)


@fig
def ch17_onehot(out):
    c = Canvas(420, title="One-Hot Encoding: Categorical to Binary Columns", title_y=17, title_size=12)
    c.text(199, 68, "Before: Raw Categorical", size=11)
    c.text(709, 68, "After: One-Hot Encoded", size=11)
    raw = [("Red", "Small"), ("Blue", "Large"), ("Green", "Small"), ("Red", "Large"), ("Blue", "Medium")]
    c.table(8, 167, 191, 23.5, ["Color", "Size"], [list(r) for r in raw], GREEN, size=8.5)
    hdr = ["color_blue", "color_red", "color_green", "size_small", "size_large"]
    rows = [[int(col == "Blue"), int(col == "Red"), int(col == "Green"), int(sz == "Small"), int(sz == "Large")]
            for col, sz in raw]
    xs, _ = c.table(403, 167, 122.4, 23.5, hdr, rows, BLUE, size=8.5)
    for i, row in enumerate(rows):  # highlight the 1s
        for j, v in enumerate(row):
            if v:
                y0 = 167 + 23.5 * (i + 1)
                c.box(xs[j], y0, xs[j + 1], y0 + 23.5, fill=mix(GREEN, 0.45), edge=BORDER, lw=0.6, r=0, z=3)
    return c.save("ch17_onehot.png", out)


@fig
def ch23_hierarchy(out):
    c = Canvas(660, title="Hierarchical Time Series: Total -> Region -> Store", title_y=20)
    for y, a, b in [(115, "Level 0", "(Total)"), (318, "Level 1", "(Region)"), (522, "Level 2", "(Store)")]:
        c.text(31, y, f"{a}\n{b}", size=9, color=MUTED, ha="left")

    def node(x, y, col, a, b, w=38):
        c.card(x - w, y - 22, x + w, y + 22, col, f"{a}\n{b}", size=10)

    node(512, 115, RED, "Total", "1000", 24)
    c.line([512, 263], [151, 283], lw=1.8)
    c.line([512, 762], [151, 283], lw=1.8)
    c.box(442, 204, 581, 229, fill=mix(GREEN, 0.25), edge=GREEN, r=4, z=4)
    c.text(511.5, 216.5, "600 + 400 = 1000", size=9.5, color=GREEN)
    node(261, 318, GREEN, "Region A", "600")
    node(762, 318, BLUE, "Region B", "400")
    stores = [(110, ORANGE, "Store 1", "250"), (261, ORANGE, "Store 2", "200"), (411, ORANGE, "Store 3", "150"),
              (612, PURPLE, "Store 4", "180"), (762, PURPLE, "Store 5", "120"), (913, PURPLE, "Store 6", "100")]
    for parent, kids, label in [(261, stores[:3], "250 + 200 + 150 = 600"), (762, stores[3:], "180 + 120 + 100 = 400")]:
        for x, *_ in kids:
            c.line([parent, x], [355, 486], lw=1.8)
        c.box(parent - 80, 403, parent + 80, 425, fill=mix(GREEN, 0.25), edge=GREEN, r=4, z=4)
        c.text(parent, 414, label, size=9, color=GREEN)
    for x, col, a, b in stores:
        node(x, 522, col, a, b, 32)
    return c.save("ch23_hierarchy.png", out)


@fig
def ch24_panel_structure(out):
    c = Canvas(406, width_px=1745, title="Panel Data Structure: Entities x Time", title_y=16, title_size=12)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    data = {"Store A": (GREEN, [142, 121, 152, 264, None, 149, 180, None, 285, 179, 70, 107]),
            "Store B": (BLUE, [285, None, 219, None, 64, 224, 157, 113, 278, 70, 67, 109]),
            "Store C": (ORANGE, [299, 102, 141, 248, 57, None, 213, 181, 183, 53, 240, 93]),
            "Store D": (PURPLE, [239, 144, 249, 298, 262, 131, 73, 237, 90, 94, None, 137]),
            "Store E": (RED, [185, None, 130, 212, 54, 299, 184, 61, 97, 111, 148, 263])}
    c.arrow(520, 82, 152, 82, lw=1.6, color=MUTED)
    c.arrow(520, 82, 888, 82, lw=1.6, color=MUTED)
    c.text(520, 66, "12 time periods (longitudinal)", size=9, color=MUTED)
    for j, m in enumerate(months):
        c.text(180 + j * 62.4, 96, m, size=8.5)
    for i, (store, (col, vals)) in enumerate(data.items()):
        y0 = 104 + i * 40.6
        c.text(112, y0 + 16, store, size=9, color=col)
        for j, v in enumerate(vals):
            x0 = 152 + j * 62.4
            if v is None:
                c.box(x0, y0, x0 + 55, y0 + 32, fill=PANEL, edge=BORDER, lw=0.6, r=1)
            else:
                c.box(x0, y0, x0 + 55, y0 + 32, solid=col, r=1, alpha=0.9)
                c.text(x0 + 27.5, y0 + 16, str(v), size=7, color="#0F1626")
    c.arrow(915, 200, 915, 114, lw=1.6)
    c.arrow(915, 200, 915, 294, lw=1.6)
    c.text(935, 194, "5 entities\n(cross-section)", size=8.5, color=MUTED, ha="left")
    return c.save("ch24_panel_structure.png", out)


@fig
def ch33_crossover(out):
    c = Canvas(840, title="GA Crossover Operators", title_y=18, title_size=12)
    A = [1, 1, 0, 1, 0, 0, 1, 1]
    B = [0, 0, 1, 0, 1, 1, 0, 0]
    sections = [("Single-Point Crossover", 76, [0, 0, 0, 0, 1, 1, 1, 1], [4]),
                ("Two-Point Crossover", 335, [1, 1, 0, 0, 0, 0, 1, 1], [2, 6]),
                ("Uniform Crossover", 594, [1, 0, 1, 0, 1, 1, 1, 1], [])]
    for title, ty, child_from_b, cuts in sections:
        c.text(512, ty, title, size=11)
        rows = [("Parent A", A, [0] * 8), ("Parent B", B, [1] * 8),
                ("Child", [B[i] if child_from_b[i] else A[i] for i in range(8)], child_from_b)]
        for r, (lab, bits, src) in enumerate(rows):
            y0 = ty + 42 + r * 63
            c.text(153, y0 + 24, lab, size=9.5, ha="right")
            for i, b in enumerate(bits):
                x0 = 203 + i * 95.6
                col = BLUE if src[i] else GREEN
                c.card(x0, y0, x0 + 83, y0 + 48, col, str(b), size=11)
        for k in cuts:
            x = 203 + k * 95.6 - 6.3
            c.line([x, x], [ty + 27, ty + 42 + 3 * 63 - 12], color=RED, lw=2.2, ls="--")
    return c.save("ch33_crossover.png", out)


@fig
def ch90_repo_layout(out):
    c = Canvas(680, title="Directory layout, built from the cloned tree", title_y=28, title_size=12)
    lines = [(37, "pytidymodels-skills-standalone/"),
             (96, "README.md  CLAUDE.md  CHANGELOG.md  PINNED_SHA  inventory.json"),
             (96, ".claude-plugin/marketplace.json   (2 plugins)"),
             (96, "users/   24 skills, 88 examples, 41 references"),
             (96, "developers/   4 skills, 5 examples, 4 references"),
             (155, "<skill>/SKILL.md  references/  examples/  evals/evals.json"),
             (96, "skill-development/   SKILL-TEMPLATE.md"),
             (96, "scripts/   9 files"),
             (96, "evals/skills/   22 tasks, scores.json"),
             (96, ".github/workflows/ci.yml")]
    for i, (x, s) in enumerate(lines):
        c.text(x, 71 + i * 55.8, s, size=10.5, mono=True, ha="left", color=ORANGE if i == 0 else TEXT)
    return c.save("ch90_repo_layout.png", out)


def main():
    args = sys.argv[1:]
    out = Path(args[0]) if args and not args[0].endswith(".png") else None
    names = [a for a in args if a.endswith(".png")] or list(FIGS)
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for n in names:
        print("wrote", FIGS[n](out))


if __name__ == "__main__":
    main()
