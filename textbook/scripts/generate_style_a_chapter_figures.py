# Recovered 2026-12-03 from git history (snapshot 10065ec0, the version that
# produced the committed PNGs in #238) and re-pointed at the ayu dark theme.
# Rerun via textbook/scripts/regen_ddods_plots.sh (order matters).
"""Generate sleek Style A teaching figures for textbook chapters.

Uses the native DDODS API only (flow_diagram, comparison, partition_bars,
width_comparison, transformation). Style A default — no Style B here.

Coverage: workflows, recipes, yardstick, resampling, workflowsets, conformal,
parsnip families, forecast dual-path, nested skip, causal, monitoring.

Writes PNG + SVG twins under ``textbook/textbook/images/style-a/``.

    python textbook/scripts/generate_style_a_chapter_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from textbook.ddods_styling_guide import (  # noqa: E402
    comparison,
    flow_diagram,
    partition_bars,
    save,
    transformation,
    width_comparison,
)

OUT_DIR = REPO_ROOT / "textbook" / "textbook" / "images" / "style-a"


def _workflow_bundle():
    return flow_diagram(
        steps=[
            {"label": "workflow", "sub": "add_recipe + add_model", "color": "mint"},
            {"label": "fit()", "sub": "bundle", "color": "amber"},
        ],
        sources=[
            {"label": "recipe", "sub": "prep later", "kind": "data", "color": "blue"},
            {"label": "model_spec", "sub": "unfitted", "kind": "hex", "color": "lavender"},
        ],
        title="Workflow  =  recipe  +  spec",
        footnote="Ingredients combine — never fit the estimator alone",
        height=4.55,
    )


def _prep_bake():
    return transformation(
        title="prep learns  ·  bake applies",
        rows=[
            [
                {"label": "train", "kind": "data", "color": "blue"},
                {"label": "prep()", "sub": "learn stats", "color": "mint", "icon": "magnifier"},
                {"label": "blueprint", "sub": "leak-safe", "color": "mint", "icon": "checkmark"},
            ],
            [
                {"label": "new_data", "kind": "data", "color": "blue"},
                {"label": "bake()", "sub": "apply only", "color": "amber", "icon": "gear"},
                {"label": "baked", "sub": "same stats", "color": "mint"},
            ],
        ],
        reuse=("blueprint", "bake()"),
        reuse_label="reuse",
        warning="never prep(test)  —  that path leaks the future",
    )


def _holdout_cv_nested():
    return partition_bars(
        [
            {
                "title": "Holdout",
                "kicker": "1 look",
                "api": "initial_time_split",
                "bars": [[(0.78, "data"), (0.22, "coral")]],
                "body": "Train once.\nTest once.",
            },
            {
                "title": "CV",
                "kicker": "k windows",
                "api": "time_series_cv",
                "bars": [
                    [(0.55, "data"), (0.20, "gold"), (0.25, "rest")],
                    [(0.70, "data"), (0.20, "gold"), (0.10, "rest")],
                    [(0.85, "data"), (0.15, "gold")],
                ],
                "body": "Many trains.\nAssess slides.",
            },
            {
                "title": "Nested CV",
                "kicker": "outer sealed",
                "api": "time_series_nested_cv",
                "bars": [
                    [(0.78, "data"), (0.22, "coral")],
                    [(0.40, "data"), (0.18, "gold"), (0.20, "data"), (0.22, "rest")],
                    [(0.55, "data"), (0.18, "gold"), (0.05, "data"), (0.22, "rest")],
                ],
                "body": "Tune inside.\nTest stays shut.",
            },
        ],
        title="How many times the test stays sealed",
        subtitle="Holdout  ·  CV  ·  Nested CV",
        legend="Blue = train   ·   gold = assess   ·   coral = sealed / do-not-touch",
        height=5.45,
    )


def _tune_path():
    return flow_diagram(
        [
            {"label": "tune()", "sub": "hole in spec", "color": "amber", "icon": "gear"},
            {"label": "resample", "sub": "tune_grid / random", "color": "blue", "icon": "chart"},
            {"label": "select_best()", "sub": "then finalize", "color": "mint", "icon": "target"},
        ],
        title="Mark  ·  search  ·  keep",
        footnote="fit_resamples() with no tune() holes is the untuned baseline",
        height=4.55,
    )


def _iterative_search():
    return flow_diagram(
        [
            {"label": "WorkflowSet", "sub": "formula × model", "color": "blue", "icon": "database"},
            {"label": "IterationState", "sub": "shortlist / tried", "color": "amber", "icon": "gear"},
            {"label": "converge", "sub": "or max_rounds", "color": "mint", "icon": "target"},
        ],
        title="Search remembers  ·  then expands",
        footnote="iterative_search  ·  resume from state_path=  ·  Studio /api/formula-search",
        height=4.55,
    )


def _point_vs_conformal():
    return width_comparison(
        title="Point vs conformal",
        subtitle="One number  ·  or a coverage band",
        left={
            "title": "predict()",
            "kicker": "one number",
            "body": "No width.\nNo coverage claim.",
            "visual": "point",
        },
        right={
            "title": "conformal_predict",
            "kicker": "interval",
            "body": "Score residuals.\nTake a quantile.",
            "visual": "band",
        },
    )


def _parallel_vs_sequential():
    return comparison(
        [
            {
                "title": "Bagging",
                "kicker": "parallel",
                "body": "rand_forest  ·  bag_tree",
                "visual": "fanout",
            },
            {
                "title": "Boosting",
                "kicker": "sequential",
                "body": "boost_tree  ·  fit_residuals",
                "visual": "chain",
            },
        ],
        title="Parallel vs sequential",
        subtitle="ensembles fan out   ·   residuals chain",
        height=5.6,
    )


def _approve_gate():
    return flow_diagram(
        steps=[
            {"label": "Proposal", "sub": "draft", "color": "amber", "icon": "gear"},
            {"label": "approve()", "sub": "human gate", "color": "lavender", "icon": "checkmark"},
            {"label": "execute", "sub": "mark_executed", "color": "mint", "icon": "target"},
        ],
        reject={"label": "reject()", "sub": "dead end", "color": "rose", "icon": "warning"},
        title="Approve before execute",
        footnote="OperatorSession  ·  Proposal must be approved before executed",
        height=4.55,
    )


def _workflowset_cross():
    return flow_diagram(
        [
            {"label": "formulas", "sub": "preprocessors", "color": "blue", "icon": "database"},
            {"label": "from_cross", "sub": "Cartesian", "color": "amber", "icon": "gear"},
            {"label": "WorkflowSet", "sub": "then resample", "color": "mint", "icon": "chart"},
        ],
        title="Every formula  ×  every model",
        footnote="Same folds for every workflow — rank_results() is then comparable",
        height=4.55,
    )


def _modelspec_contract():
    return flow_diagram(
        [
            {"label": "ModelSpec", "sub": "frozen", "color": "lavender", "icon": "gear"},
            {"label": "engine", "sub": "set_engine", "color": "blue", "icon": "database"},
            {"label": "ModelFit", "sub": "new object", "color": "mint", "icon": "checkmark"},
        ],
        title="Spec is a description",
        footnote="linear_reg()  ·  set_engine()  ·  fit() returns ModelFit — never mutate",
        height=4.55,
    )


def _ts_step_order():
    return flow_diagram(
        [
            {"label": "step_lag", "sub": "lags=[1, 7]", "color": "blue", "icon": "database"},
            {"label": "step_rolling", "sub": "stats mean", "color": "amber", "icon": "chart"},
            {"label": "step_fourier", "sub": "season", "color": "lavender", "icon": "gear"},
            {"label": "step_naomit", "sub": "drop warmup", "color": "mint", "icon": "checkmark"},
        ],
        title="Lag  ·  roll  ·  then drop NaNs",
        footnote="Build features first  ·  naomit last so warmup rows do not vanish mid-pipe",
        height=4.55,
    )


def _metric_set():
    return transformation(
        title="One callable  ·  two columns",
        rows=[
            [
                {"label": "actuals + ŷ", "kind": "data", "color": "blue"},
                {
                    "label": "metric_set()",
                    "sub": "one call",
                    "color": "amber",
                    "icon": "chart",
                },
                {"label": "metric / value", "sub": "not .estimate", "color": "mint"},
            ]
        ],
        footnote="rmse  ·  mae  ·  r_squared  —  columns are metric and value",
    )


def _from_variants():
    return comparison(
        [
            {
                "title": "from_cross",
                "kicker": "enumerate",
                "api": "WorkflowSet.from_cross",
                "body": "Every formula\n× every model",
                "visual": "items",
                "items": ["formulas", "models", "Cartesian"],
            },
            {
                "title": "from_variants",
                "kicker": "named stacks",
                "api": "DatasetVariant",
                "body": "Your names.\nSame product.",
                "visual": "items",
                "items": ["price_only", "macro", "all"],
            },
        ],
        title="Enumerate  ·  or name the stacks",
        subtitle="Same Cartesian  ·  different left-hand IDs",
        height=5.35,
    )


def _dual_path():
    return comparison(
        [
            {
                "title": "Standard",
                "kicker": "tabular",
                "api": "mold / forge",
                "body": "Feature matrix.\nRow by row.",
                "visual": "items",
                "items": ["mold()", "fit(X, y)", "predict()"],
            },
            {
                "title": "Raw path",
                "kicker": "time series",
                "api": "fit_raw",
                "body": "Full frame.\nDate stays in.",
                "visual": "items",
                "items": ["fit_raw()", "predict_raw()"],
            },
        ],
        title="Two paths  ·  one dispatch",
        subtitle="hasattr(engine, fit_raw) chooses",
        height=5.35,
    )


def _skip_vs_pool():
    return comparison(
        [
            {
                "title": "Skip",
                "kicker": "default",
                "api": "min_group_size=30",
                "body": "Small groups\nstay out.",
                "visual": "items",
                "items": ["n ≥ 30 fit", "n < 30 skip"],
            },
            {
                "title": "Pooled",
                "kicker": "leaky opt-in",
                "api": "allow_pooled_fallback",
                "body": "Other groups\nenter prep.",
                "visual": "items",
                "items": ["global_recipe", "do not default"],
            },
        ],
        title="Skip the tail  ·  or leak",
        subtitle="per_group_prep needs a recipe",
        height=5.35,
    )


def _predict_vs_cause():
    return comparison(
        [
            {
                "title": "Predict",
                "kicker": "what will",
                "api": "linear_reg",
                "body": "Accuracy.\nNot a lever.",
                "visual": "point",
            },
            {
                "title": "Intervene",
                "kicker": "what if",
                "api": "causal_forest",
                "body": "Treatment T.\nEffect on Y.",
                "visual": "dots",
            },
        ],
        title="What will  ·  what if",
        subtitle="Correlation is not a lever",
        height=5.35,
    )


def _monitor_loop():
    return flow_diagram(
        [
            {"label": "fit()", "sub": "WorkflowFit", "color": "blue", "icon": "gear"},
            {"label": "flavor", "sub": "save_model", "color": "amber", "icon": "database"},
            {"label": "registry", "sub": "dev / prod", "color": "lavender", "icon": "checkmark"},
            {"label": "monitor", "sub": "drift", "color": "mint", "icon": "chart"},
        ],
        title="Track  ·  register  ·  watch",
        footnote="py_mlflow flavor keeps the Blueprint with the model",
        height=4.55,
    )


def _selector_policy():
    return comparison(
        [
            {
                "title": "Multivariate",
                "kicker": "exclude y",
                "api": "all_numeric_predictors",
                "body": "Predictors only.\nNo target leak.",
                "visual": "items",
                "items": ["scale X", "leave y"],
            },
            {
                "title": "Univariate",
                "kicker": "fallback",
                "api": "all_numeric()",
                "body": "Zero predictors.\nUse the series.",
                "visual": "items",
                "items": ["step_lag", "hits y"],
            },
        ],
        title="Predictors first  ·  then fallback",
        subtitle="Omit columns  ·  leak-safe default",
        height=5.35,
    )


def _quantile_vs_wrap():
    return width_comparison(
        title="Model the tail  ·  or wrap",
        subtitle="Quantile is the model  ·  conformal wraps any point",
        left={
            "title": "quantiles=",
            "kicker": "model-side",
            "body": "Pinball loss.\nAsymmetric tails.",
            "visual": "band",
        },
        right={
            "title": "conformal_predict",
            "kicker": "wrap any",
            "body": "Coverage band.\nScore residuals.",
            "visual": "band",
        },
    )


CHAPTER_STEMS = {
    "sa_ch06_modelspec": _modelspec_contract,
    "sa_ch07_workflow_bundle": _workflow_bundle,
    "sa_ch08_prep_bake": _prep_bake,
    "sa_ch08_ts_step_order": _ts_step_order,
    "sa_ch09_metric_set": _metric_set,
    "sa_ch10_holdout_cv_nested": _holdout_cv_nested,
    "sa_ch11_workflowset_cross": _workflowset_cross,
    "sa_ch12_tune_path": _tune_path,
    "sa_ch14_iterative_search": _iterative_search,
    "sa_ch15_from_variants": _from_variants,
    "sa_ch19_point_vs_conformal": _point_vs_conformal,
    "sa_ch20_parallel_vs_sequential": _parallel_vs_sequential,
    "sa_ch21_dual_path": _dual_path,
    "sa_ch24_skip_vs_pool": _skip_vs_pool,
    "sa_ch26_predict_vs_cause": _predict_vs_cause,
    "sa_ch29_monitor_loop": _monitor_loop,
    "sa_ch35_selector": _selector_policy,
    "sa_ch42_approve_gate": _approve_gate,
    "sa_ch45_quantile_vs_wrap": _quantile_vs_wrap,
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for stem, factory in CHAPTER_STEMS.items():
        for path in save(factory(), stem, OUT_DIR):
            print("wrote", path)


if __name__ == "__main__":
    main()
