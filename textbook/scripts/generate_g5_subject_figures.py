#!/usr/bin/env python3
# Recovered 2026-12-03 from git history (snapshot 10065ec0, the version that
# produced the committed PNGs in #238) and re-pointed at the ayu dark theme.
# Rerun via textbook/scripts/regen_ddods_plots.sh (order matters).
"""Generate Style A teaching figures for the G5 subject-matter wave.

Native DDODS API only (flow_diagram, comparison, transformation, partition_bars,
width_comparison). Canonical whiteboard — no Style B.

Coverage: feature-selection playbook (ch 25 / 47), agentic workflows (ch 48),
and extra inline diagrams for chapters that still taught a contract without a
Style A figure beside the heading.

    python textbook/scripts/generate_g5_subject_figures.py

Writes PNG + SVG twins under ``textbook/textbook/images/style-a/``.
"""

from __future__ import annotations

import shutil


def _copy2(src, dst):
    """copy2 that tolerates textbook-site/docs/images being a symlink to the same dir."""
    import os as _os
    if _os.path.exists(dst) and _os.path.samefile(src, dst):
        return dst
    return shutil.copy2(src, dst)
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
SITE_OUT = REPO_ROOT / "textbook-site" / "docs" / "images" / "style-a"


def _select_ladder():
    return flow_diagram(
        [
            {"label": "filter", "sub": "VIF / corr / NZV", "color": "blue", "icon": "magnifier"},
            {"label": "screen", "sub": "perm / knockoff", "color": "amber", "icon": "chart"},
            {"label": "search", "sub": "GA / NSGA-II", "color": "lavender", "icon": "dna"},
            {"label": "bake", "sub": "keep survivors", "color": "mint", "icon": "checkmark"},
        ],
        title="Cheap first  ·  then search",
        footnote="Recipe.prep on train only  ·  bake filters new_data",
        height=4.55,
    )


def _select_vs_reduce():
    return comparison(
        [
            {
                "title": "Select",
                "kicker": "keep columns",
                "api": "step_vif  ·  step_boruta",
                "body": "Same units.\nDrop noise.",
                "visual": "items",
                "items": ["price stays", "id dropped"],
            },
            {
                "title": "Reduce",
                "kicker": "new axes",
                "api": "step_pca  ·  step_pls",
                "body": "New space.\nHarder to name.",
                "visual": "items",
                "items": ["PC1, PC2", "not price"],
            },
        ],
        title="Keep names  ·  or rotate",
        subtitle="Selection drops columns   ·   PCA invents axes",
        height=5.35,
    )


def _when_filter():
    return comparison(
        [
            {
                "title": "Filter",
                "kicker": "fast",
                "api": "step_vif / pvalue",
                "body": "Wide table.\nFirst pass.",
            },
            {
                "title": "Wrapper",
                "kicker": "model-aware",
                "api": "boruta / RFE / SHAP",
                "body": "Need importance.\nPay for fits.",
            },
            {
                "title": "Causal",
                "kicker": "intervene",
                "api": "granger / PCMCI",
                "body": "Leading series.\nNot just corr.",
            },
            {
                "title": "Evolve",
                "kicker": "subsets",
                "api": "GA / RL-GA",
                "body": "Interactions.\nSlow, thorough.",
            },
        ],
        title="Match the question to the step",
        subtitle="Speed  ·  importance  ·  cause  ·  subsets",
        height=5.45,
    )


def _studio_templates():
    return flow_diagram(
        [
            {"label": "Filtering", "sub": "NZV · corr · VIF", "color": "blue", "icon": "magnifier"},
            {"label": "Screening", "sub": "perm · knockoff", "color": "amber", "icon": "chart"},
            {"label": "Genetic", "sub": "NSGA-II template", "color": "lavender", "icon": "dna"},
            {"label": "Run", "sub": "Hub Execute", "color": "mint", "icon": "target"},
        ],
        title="Studio stages  ·  same recipe steps",
        footnote="Build curated grids  ·  per_group_prep stays on for supervised selects",
        height=4.55,
    )


def _ga_vs_rl():
    return comparison(
        [
            {
                "title": "GA",
                "kicker": "uniform flip",
                "api": "step_select_genetic_algorithm",
                "body": "Bit-flip mutation.\nStart here.",
                "visual": "chain",
            },
            {
                "title": "RL-GA",
                "kicker": "learned mutate",
                "api": "step_select_genetic_rl",
                "body": "CQL / IQL / BC.\nHarder search.",
                "visual": "chain",
            },
        ],
        title="Same evolution  ·  different mutation",
        subtitle="Vanilla GA first   ·   RL when p is large",
        height=5.6,
    )


def _regularize_vs_filter():
    return comparison(
        [
            {
                "title": "Penalty",
                "kicker": "embedded",
                "api": "lasso / SGL",
                "body": "Shrink then keep.\nLinear-ish.",
            },
            {
                "title": "Threshold",
                "kicker": "filter",
                "api": "VIF / variance",
                "body": "No model fit.\nDrop collinear.",
            },
        ],
        title="Shrink inside  ·  or drop first",
        subtitle="L1 is a model   ·   VIF is a screen",
        height=5.2,
    )


def _four_agent_layers():
    return flow_diagram(
        [
            {"label": "search", "sub": "iterative_search", "color": "blue", "icon": "chart"},
            {"label": "approve", "sub": "OperatorSession", "color": "amber", "icon": "checkmark"},
            {"label": "host", "sub": "90 MCP tools", "color": "lavender", "icon": "robot"},
            {"label": "tick", "sub": "ScheduledAgentLoop", "color": "mint", "icon": "gear"},
        ],
        title="Four loops  ·  one human gate",
        footnote="None of these start a daemon  ·  you own cron and the approve click",
        height=4.55,
    )


def _human_gate():
    return flow_diagram(
        steps=[
            {"label": "Proposal", "sub": "llm or search", "color": "amber", "icon": "gear"},
            {"label": "approve()", "sub": "Operator panel", "color": "lavender", "icon": "checkmark"},
            {"label": "run", "sub": "POST /workflow/run", "color": "mint", "icon": "target"},
        ],
        reject={"label": "409", "sub": "run_block_reason", "color": "rose", "icon": "warning"},
        title="Draft  ·  click  ·  then execute",
        footnote="Hub Operator panel  ·  Formula Search uses the same Proposal",
        height=4.55,
    )


def _agent_tick():
    return transformation(
        title="One tick  ·  you own cron",
        rows=[
            [
                {"label": "residuals", "kind": "data", "color": "blue", "icon": "chart"},
                {"label": "tick()", "sub": "n_sigmas", "color": "amber", "icon": "gear"},
                {"label": "triage", "sub": "alerts", "color": "mint", "icon": "warning"},
            ],
        ],
        warning="register_schedule returns a cron hint — no in-process daemon",
        height=5.0,
    )


def _studio_agent_loop():
    return flow_diagram(
        [
            {"label": "Build", "sub": "formula × model", "color": "blue", "icon": "database"},
            {"label": "Search", "sub": "/api/formula-search", "color": "amber", "icon": "magnifier"},
            {"label": "Operator", "sub": "approve Proposal", "color": "lavender", "icon": "checkmark"},
            {"label": "Run", "sub": "Mission Overview", "color": "mint", "icon": "target"},
        ],
        title="Hub search  ·  then Global Run",
        footnote="Do not resurrect /api/iteration/*  ·  Spatial Hub is the shell",
        height=4.55,
    )


def _mcp_chain():
    return flow_diagram(
        [
            {"label": "load", "sub": "profile_panel", "color": "blue", "icon": "database"},
            {"label": "fit", "sub": "build_and_fit", "color": "amber", "icon": "gear"},
            {"label": "evaluate", "sub": "evaluate_model", "color": "lavender", "icon": "chart"},
            {"label": "tick", "sub": "run_agent_tick", "color": "mint", "icon": "robot"},
        ],
        title="Host drives  ·  library executes",
        footnote="90 tools / 15 modules  ·  no planner lives in OperatorSession",
        height=4.55,
    )


def _eight_layers():
    return flow_diagram(
        [
            {"label": "hardhat", "sub": "mold / forge", "color": "blue", "icon": "database"},
            {"label": "parsnip", "sub": "ModelSpec", "color": "lavender", "icon": "gear"},
            {"label": "workflows", "sub": "recipe + spec", "color": "amber", "icon": "checkmark"},
            {"label": "tune", "sub": "resample", "color": "mint", "icon": "chart"},
        ],
        title="Layer N may import 1..N-1",
        footnote="Acyclic stack  ·  not a left-to-right pipeline",
        height=4.55,
    )


def _mold_forge():
    return transformation(
        title="mold trains  ·  forge predicts",
        rows=[
            [
                {"label": "train", "kind": "data", "color": "blue"},
                {"label": "mold()", "sub": "learn Blueprint", "color": "mint", "icon": "magnifier"},
                {"label": "Blueprint", "sub": "levels + order", "color": "mint", "icon": "checkmark"},
            ],
            [
                {"label": "new_data", "kind": "data", "color": "blue"},
                {"label": "forge()", "sub": "apply only", "color": "amber", "icon": "gear"},
                {"label": "aligned", "sub": "same columns", "color": "mint"},
            ],
        ],
        reuse=("Blueprint", "forge()"),
        reuse_label="reuse",
        warning="arg order is new_data first  —  forge(new_data, blueprint)",
    )


def _spend_data():
    return partition_bars(
        [
            {
                "title": "Train",
                "kicker": "learn",
                "api": "initial_time_split",
                "bars": [[(0.80, "data"), (0.20, "rest")]],
                "body": "Fit here.\nPrep here.",
            },
            {
                "title": "Assess",
                "kicker": "tune",
                "api": "time_series_cv",
                "bars": [[(0.55, "data"), (0.20, "gold"), (0.25, "rest")]],
                "body": "Many windows.\nNever the end.",
            },
            {
                "title": "Test",
                "kicker": "once",
                "api": "testing()",
                "bars": [[(0.80, "rest"), (0.20, "coral")]],
                "body": "One look.\nAfter select_best.",
            },
        ],
        title="Spend the future last",
        subtitle="Train  ·  CV  ·  sealed test",
        legend="Blue = train   ·   gold = assess   ·   coral = do-not-touch",
        height=5.45,
    )


def _grid_vs_random():
    return comparison(
        [
            {
                "title": "Grid",
                "kicker": "lattice",
                "api": "tune_grid",
                "body": "Every cell.\nSmall spaces.",
            },
            {
                "title": "Random",
                "kicker": "draws",
                "api": "tune_random",
                "body": "size= not n=.\nWide spaces.",
            },
        ],
        title="Cover the box  ·  or sample it",
        subtitle="Grid when cheap   ·   random when the cube is huge",
        height=5.2,
    )


def _prior_posterior():
    return transformation(
        "prior",
        {"label": "MCMC", "sub": "pymc engine", "color": "lavender", "icon": "brain"},
        {"label": "posterior", "sub": "rhat_ok", "color": "mint", "icon": "checkmark"},
        title="Prior in  ·  posterior out",
        warning="check_convergence keys are rhat_ok / ess_ok / divergences_ok",
    )


def _reconcile_flow():
    return flow_diagram(
        [
            {"label": "leaves", "sub": "group fits", "color": "blue", "icon": "database"},
            {"label": "HierarchySpec", "sub": "levels=", "color": "amber", "icon": "gear"},
            {"label": "MinTrace", "sub": "or BottomUp", "color": "mint", "icon": "checkmark"},
        ],
        title="Fit bottom  ·  then reconcile",
        footnote="levels= is the param  ·  not group_col=  ·  pass new_data= for OOS",
        height=4.55,
    )


def _story_arc():
    return flow_diagram(
        [
            {"label": "fit", "sub": "WorkflowFit", "color": "blue", "icon": "gear"},
            {"label": "ModelStory", "sub": "analyze", "color": "amber", "icon": "chart"},
            {"label": "summary", "sub": "split='test'", "color": "mint", "icon": "target"},
        ],
        title="Narrate the holdout",
        footnote="generate_executive_summary defaults to split='test'",
        height=4.55,
    )


def _vintage():
    return flow_diagram(
        [
            {"label": "as-of", "sub": "VintageCV", "color": "blue", "icon": "database"},
            {"label": "refit", "sub": "that vintage", "color": "amber", "icon": "gear"},
            {"label": "score", "sub": "later revision", "color": "mint", "icon": "chart"},
        ],
        title="Train as-of  ·  score later",
        footnote="Point-in-time CV  ·  FoldContext carries the vintage date",
        height=4.55,
    )


def _regime():
    return flow_diagram(
        [
            {"label": "series", "sub": "price / volume", "color": "blue", "icon": "chart"},
            {"label": "step_detect_regime", "sub": "bull · bear", "color": "amber", "icon": "magnifier"},
            {"label": "features", "sub": "oscillators", "color": "mint", "icon": "gear"},
        ],
        title="Mark the regime  ·  then engineer",
        footnote="Financial steps live in the recipe  ·  not a separate model class",
        height=4.55,
    )


def _njobs_cap():
    return comparison(
        [
            {
                "title": "Small",
                "kicker": "< 120 groups",
                "api": "n_jobs=-1",
                "body": "All cores.\nFan out.",
            },
            {
                "title": "Many",
                "kicker": "OOM guard",
                "api": "cap to 4",
                "body": "UserWarning.\nPass n_jobs=N.",
            },
        ],
        title="Workers cap when groups explode",
        subtitle="fit_nested will not n_jobs=-1 the whole panel",
        height=5.2,
    )


def _ga_loop():
    return flow_diagram(
        [
            {"label": "mask", "sub": "chromosome", "color": "blue", "icon": "dna"},
            {"label": "CV fitness", "sub": "rmse / r²", "color": "amber", "icon": "chart"},
            {"label": "next gen", "sub": "crossover", "color": "lavender", "icon": "gear"},
            {"label": "keep", "sub": "best mask", "color": "mint", "icon": "checkmark"},
        ],
        title="Evolve subsets  ·  not hyperparameters",
        footnote="tune_genetic is Chapter 14  ·  this mask is step_select_genetic_algorithm",
        height=4.55,
    )


def _sensitivity_when():
    return comparison(
        [
            {
                "title": "PFI",
                "kicker": "global",
                "api": "method='pfi'",
                "body": "Shuffle a col.\nDrop in score.",
            },
            {
                "title": "PDP / ICE",
                "kicker": "curve",
                "api": "pdp  ·  ice",
                "body": "Average vs one.\nPartial effect.",
            },
            {
                "title": "What-if",
                "kicker": "scenario",
                "api": "elasticity",
                "body": "Move a lever.\nHub What-If.",
            },
        ],
        title="Importance  ·  curve  ·  lever",
        subtitle="WorkflowFit.sensitivity  ·  nine methods one dispatcher",
        height=5.45,
    )


def _tabular_vs_raw():
    return comparison(
        [
            {
                "title": "Tabular",
                "kicker": "mold / forge",
                "api": "linear_reg",
                "body": "Predictors in.\nRows align.",
            },
            {
                "title": "Raw TS",
                "kicker": "fit_raw",
                "api": "arima_reg",
                "body": "Date column.\nHorizon out.",
            },
        ],
        title="Two fit paths  ·  one Workflow",
        subtitle="Engine hasattr fit_raw decides the path",
        height=5.2,
    )


def _import_up():
    return transformation(
        title="Imports point up the stack",
        rows=[
            [
                {"label": "hardhat", "kind": "data", "color": "blue"},
                {"label": "parsnip", "sub": "may import L1", "color": "lavender", "icon": "gear"},
                {"label": "tune", "sub": "never down", "color": "mint", "icon": "checkmark"},
            ],
        ],
        warning="parsnip must not import workflows  —  the graph is acyclic",
        height=5.0,
    )


def _desire_vs_pareto():
    return comparison(
        [
            {
                "title": "Desirability",
                "kicker": "one score",
                "api": "desirability()",
                "body": "Geo-mean.\nZero kills all.",
            },
            {
                "title": "Pareto",
                "kicker": "front",
                "api": "pareto()",
                "body": "Rank 0 wins.\nNo weights.",
            },
        ],
        title="A target  ·  or a front",
        subtitle="Weighted product vs NSGA-II non-dominated set",
        height=5.2,
    )


def _hampel():
    return flow_diagram(
        [
            {"label": "window", "sub": "trailing MAD", "color": "blue", "icon": "chart"},
            {"label": "flag", "sub": "or impute / cap", "color": "amber", "icon": "warning"},
            {"label": "series", "sub": "leak-safe", "color": "mint", "icon": "checkmark"},
        ],
        title="Despike on the past",
        footnote="center=False is causal  ·  center=True is EDA only",
        height=4.55,
    )


def _when_special():
    return comparison(
        [
            {
                "title": "Intermittent",
                "kicker": "many zeros",
                "api": "croston_reg",
                "body": "Demand size.\nSeparate from interval.",
            },
            {
                "title": "Multi-season",
                "kicker": "two periods",
                "api": "tbats_reg",
                "body": "Week + year.\nNo Fourier stew.",
            },
            {
                "title": "Several y",
                "kicker": "system",
                "api": "varmax_reg",
                "body": "y1 + y2 ~ date.\nJoint dynamics.",
            },
        ],
        title="Reach for the specialist",
        subtitle="Not every series wants ARIMA",
        height=5.45,
    )


def _stage_stack():
    return flow_diagram(
        [
            {"label": "stage-1", "sub": "lm / ETS / STL", "color": "blue", "icon": "chart"},
            {"label": "remainder", "sub": "residuals", "color": "amber", "icon": "gear"},
            {"label": "stage-2", "sub": "boost / GAM", "color": "mint", "icon": "target"},
        ],
        title="Structure first  ·  then remainder",
        footnote="lm_boost / ets_boost / stl_boost / gam_boost / lm_gam  ·  not hybrid_model()",
        height=4.55,
    )


def _class_mode():
    return flow_diagram(
        [
            {"label": "spec", "sub": 'mode="classification"', "color": "lavender", "icon": "gear"},
            {"label": "predict", "sub": "class / prob", "color": "amber", "icon": "chart"},
            {"label": "score", "sub": "f_meas / roc_auc", "color": "mint", "icon": "target"},
        ],
        title="Set the mode  ·  then the metric",
        footnote="Names are f_meas / roc_auc / bal_accuracy  ·  not f1_score",
        height=4.55,
    )


def _select_in_workflow():
    return transformation(
        title="Selection is a recipe step",
        rows=[
            [
                {"label": "train", "kind": "data", "color": "blue"},
                {"label": "prep()", "sub": "choose columns", "color": "mint", "icon": "magnifier"},
                {"label": "mask", "sub": "survivors", "color": "mint", "icon": "checkmark"},
            ],
            [
                {"label": "new_data", "kind": "data", "color": "blue"},
                {"label": "bake()", "sub": "apply mask", "color": "amber", "icon": "gear"},
                {"label": "narrow", "sub": "same cols", "color": "mint"},
            ],
        ],
        reuse=("mask", "bake()"),
        reuse_label="reuse",
        warning="never prep(test)  —  selection on the holdout leaks",
    )


def _agent_vs_oneshot():
    return width_comparison(
        title="One fit  ·  or a loop",
        subtitle="Workflow.fit is a shot  ·  agentic is memory + a gate",
        left={
            "title": "fit()",
            "kicker": "once",
            "body": "One spec.\nOne recipe.",
            "visual": "point",
        },
        right={
            "title": "iterative_search",
            "kicker": "rounds",
            "body": "IterationState.\nThen approve.",
            "visual": "band",
        },
    )


def _agent_vs_oneshot():
    return width_comparison(
        title="One fit  ·  or a loop",
        subtitle="Workflow.fit is a shot  ·  agentic is memory + a gate",
        left={
            "title": "fit()",
            "kicker": "once",
            "body": "One spec.\nOne recipe.",
            "visual": "point",
        },
        right={
            "title": "iterative_search",
            "kicker": "rounds",
            "body": "IterationState.\nThen approve.",
            "visual": "band",
        },
    )


def _pandas_chain():
    return flow_diagram(
        [
            {"label": "DataFrame", "sub": "pandas table", "color": "blue", "icon": "database"},
            {"label": "chain", "sub": "filter · assign", "color": "amber", "icon": "gear"},
            {"label": "recipe", "sub": "then model", "color": "mint", "icon": "checkmark"},
        ],
        title="Tidy the table  ·  then model",
        footnote="pandas / numpy / plotly underneath  ·  py-tidymodels on top",
        height=4.55,
    )


def _ames_roles():
    return comparison(
        [
            {
                "title": "Outcome",
                "kicker": "Sale_Price",
                "api": "left of ~",
                "body": "Log it.\nThen split.",
            },
            {
                "title": "Predictors",
                "kicker": "size · quality",
                "api": "right of ~",
                "body": "Neighborhood.\nThen dummy.",
            },
        ],
        title="One y  ·  many named x",
        subtitle="Ames is the running example through Parts I–IV",
        height=5.2,
    )


def _encode_kinds():
    return comparison(
        [
            {
                "title": "Dummy",
                "kicker": "unsupervised",
                "api": "step_dummy",
                "body": "One column.\nPer level.",
            },
            {
                "title": "Target / WoE",
                "kicker": "supervised",
                "api": "step_target_encode",
                "body": "Needs y.\nListed supervised.",
            },
        ],
        title="Levels to numbers  ·  two families",
        subtitle="Dummy explodes  ·  target encode when cardinality bites",
        height=5.2,
    )


def _explain_path():
    return flow_diagram(
        [
            {"label": "WorkflowFit", "sub": "already fit", "color": "blue", "icon": "gear"},
            {"label": "explain()", "sub": "SHAP values", "color": "amber", "icon": "magnifier"},
            {"label": "explain_plot", "sub": "show=False", "color": "mint", "icon": "chart"},
        ],
        title="Fit first  ·  then interrogate",
        footnote="Raw-path TS engines raise NotImplementedError  ·  use sensitivity() instead",
        height=4.55,
    )


def _hub_run():
    return flow_diagram(
        [
            {"label": "Data", "sub": "CSV / SQL", "color": "blue", "icon": "database"},
            {"label": "Build", "sub": "recipe + spec", "color": "amber", "icon": "gear"},
            {"label": "Run", "sub": "Mission Overview", "color": "mint", "icon": "target"},
        ],
        title="Hub first session  ·  three beats",
        footnote="Spatial Hub at /  ·  Classic /workflow/* is opt-in",
        height=4.55,
    )


def _walk_vs_update():
    return comparison(
        [
            {
                "title": "DLM",
                "kicker": "walks",
                "api": "dynamic_reg",
                "body": "β_t random walk.\nLast state forecasts.",
            },
            {
                "title": "update()",
                "kicker": "batch",
                "api": "pymc engines",
                "body": "New priors.\nNew MCMC slice.",
            },
        ],
        title="Walking β  ·  or a new batch",
        subtitle="dynamic_reg has no update()  ·  four PyMC engines do",
        height=5.2,
    )


CHAPTER_STEMS = {
    "sa_ch01_eight_layers": _eight_layers,
    "sa_ch03_mold_forge": _mold_forge,
    "sa_ch05_spend_data": _spend_data,
    "sa_ch13_grid_vs_random": _grid_vs_random,
    "sa_ch16_reduce_vs_select": _select_vs_reduce,
    "sa_ch22_prior_posterior": _prior_posterior,
    "sa_ch23_reconcile_flow": _reconcile_flow,
    "sa_ch25_select_ladder": _select_ladder,
    "sa_ch25_when_filter": _when_filter,
    "sa_ch25_select_in_workflow": _select_in_workflow,
    "sa_ch27_story_arc": _story_arc,
    "sa_ch28_vintage": _vintage,
    "sa_ch31_regime": _regime,
    "sa_ch32_njobs_cap": _njobs_cap,
    "sa_ch33_ga_loop": _ga_loop,
    "sa_ch34_sensitivity_when": _sensitivity_when,
    "sa_ch36_tabular_vs_raw": _tabular_vs_raw,
    "sa_ch37_import_up": _import_up,
    "sa_ch38_desire_vs_pareto": _desire_vs_pareto,
    "sa_ch39_hampel": _hampel,
    "sa_ch40_when_special": _when_special,
    "sa_ch43_stage_stack": _stage_stack,
    "sa_ch44_mcp_chain": _mcp_chain,
    "sa_ch46_class_mode": _class_mode,
    "sa_ch47_select_ladder": _select_ladder,
    "sa_ch47_studio_templates": _studio_templates,
    "sa_ch47_ga_vs_rl": _ga_vs_rl,
    "sa_ch47_when_to_use": _when_filter,
    "sa_ch47_regularize": _regularize_vs_filter,
    "sa_ch48_four_layers": _four_agent_layers,
    "sa_ch48_human_gate": _human_gate,
    "sa_ch48_agent_tick": _agent_tick,
    "sa_ch48_studio_loop": _studio_agent_loop,
    "sa_ch48_oneshot_vs_loop": _agent_vs_oneshot,
    "sa_ch02_pandas_chain": _pandas_chain,
    "sa_ch04_ames_roles": _ames_roles,
    "sa_ch17_encode_kinds": _encode_kinds,
    "sa_ch18_explain_path": _explain_path,
    "sa_ch30_hub_run": _hub_run,
    "sa_ch41_walk_vs_update": _walk_vs_update,
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SITE_OUT.mkdir(parents=True, exist_ok=True)
    for stem, factory in CHAPTER_STEMS.items():
        for path in save(factory(), stem, OUT_DIR):
            print("wrote", path)
            if path.suffix == ".png":
                _copy2(path, SITE_OUT / path.name)
            elif path.suffix == ".svg":
                _copy2(path, SITE_OUT / path.name)


if __name__ == "__main__":
    main()
