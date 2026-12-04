"""
CP6 — head-to-head benchmark: StepSelectGeneticRL vs StepSelectGeneticAlgorithm
on the refinery_margins panel dataset.

This is the acceptance test for the RL hybrid step. Both arms run with
identical GA hyperparameters, identical seeds, and identical CV settings;
only the mutation operator differs.

Marked ``slow`` so default ``pytest`` runs skip it. Run explicitly:

    pytest tests/test_recipes/test_rl_vs_ga_benchmark.py::test_benchmark -v

The test writes a per-seed report to ``.claude_plans/rl_benchmark_report.md``
and asserts the six acceptance gates documented in the launch prompt.
"""

from __future__ import annotations

import pickle
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes.steps.genetic_rl_selection import StepSelectGeneticRL
from py_recipes.steps.genetic_selection import StepSelectGeneticAlgorithm

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.slow


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = REPO_ROOT / "_md" / "__data" / "refinery_margins.csv"
REPORT_PATH = REPO_ROOT / ".claude_plans" / "rl_benchmark_report.md"

SEEDS = [1, 2, 3]
POP = 24
GEN = 12
MAX_FEATURES = 8
CV_FOLDS = 3
MANDATORY = ["brent"]
P_VALUE_THRESHOLD = 0.10
VIF_THRESHOLD = 10.0


def _load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.dropna(subset=["refinery_kbd"]).copy()
    pred_cols = [c for c in df.columns if c not in ("date", "country", "refinery_kbd")]
    df[pred_cols] = df.groupby("country")[pred_cols].ffill().bfill().reset_index(drop=True)
    df = df.dropna(subset=pred_cols)
    return df


def _common_ga_kwargs(seed: int) -> dict:
    return dict(
        outcome="refinery_kbd",
        model=linear_reg().set_engine("sklearn"),
        cv_folds=CV_FOLDS,
        cv_type="kfold",  # pooled CV; valid for like-for-like comparison
        population_size=POP,
        generations=GEN,
        max_features=MAX_FEATURES,
        mutation_rate=0.05,
        crossover_rate=0.7,
        elitism=0.1,
        mandatory_features=MANDATORY,
        constraints={
            "p_value": {"max": P_VALUE_THRESHOLD, "method": "fdr_bh"},
            "vif": {"max": VIF_THRESHOLD},
        },
        n_jobs=1,
        random_state=seed,
        verbose=False,
        cache_fitness=True,
        nan_handling="drop",
    )


def _run_arm_a(data: pd.DataFrame, seed: int) -> dict:
    step = StepSelectGeneticAlgorithm(**_common_ga_kwargs(seed))
    t0 = time.perf_counter()
    prepared = step.prep(data)
    elapsed = time.perf_counter() - t0
    return {
        "selected": sorted(prepared.get_selected_features()),
        "best_fitness": float(prepared._final_fitness),
        "n_generations": int(prepared._n_generations),
        "wall_clock": elapsed,
        "step": prepared,
    }


def _run_arm_b(data: pd.DataFrame, seed: int) -> dict:
    step = StepSelectGeneticRL(
        ga_config=_common_ga_kwargs(seed),
        rl_offline_algorithm="cql",
        rl_offline_train=True,
        rl_offline_epochs=20,
        rl_offline_batch_size=32,
        rl_replay_buffer_size=2000,
        rl_seed=seed,
        rl_importance_method="permutation",
    )
    t0 = time.perf_counter()
    prepared = step.prep(data)
    elapsed = time.perf_counter() - t0
    return {
        "selected": sorted(prepared.get_selected_features()),
        "best_fitness": float(prepared._ga_step._final_fitness),
        "n_generations": int(prepared._ga_step._n_generations),
        "wall_clock": elapsed,
        "step": prepared,
    }


def _violations(selected: list[str]) -> int:
    """Count hard-constraint violations (currently: missing mandatory only)."""
    return sum(1 for f in MANDATORY if f not in selected)


def _format_report(arm_a_runs: list[dict], arm_b_runs: list[dict], gates: dict) -> str:
    lines = ["", "## CP6 results", ""]
    lines.append(
        f"Run config: pop={POP}, gens={GEN}, max_features={MAX_FEATURES}, "
        f"cv_folds={CV_FOLDS}, seeds={SEEDS}, "
        f"mandatory={MANDATORY}, p_value≤{P_VALUE_THRESHOLD}, vif≤{VIF_THRESHOLD}."
    )
    lines.append("")
    lines.append("### Per-seed results")
    lines.append("")
    lines.append(
        "| seed | arm | best_fitness | n_gens | wall_clock_s | "
        "n_selected | violations | features |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for seed, a, b in zip(SEEDS, arm_a_runs, arm_b_runs):
        for arm_name, r in (("A (vanilla)", a), ("B (RL-CQL)", r := b)):
            lines.append(
                f"| {seed} | {arm_name} | {r['best_fitness']:.4f} | {r['n_generations']} | "
                f"{r['wall_clock']:.1f} | {len(r['selected'])} | "
                f"{_violations(r['selected'])} | "
                f"{', '.join(r['selected'])} |"
            )
    lines.append("")

    a_fit = [r["best_fitness"] for r in arm_a_runs]
    b_fit = [r["best_fitness"] for r in arm_b_runs]
    a_wc = [r["wall_clock"] for r in arm_a_runs]
    b_wc = [r["wall_clock"] for r in arm_b_runs]
    a_gen = [r["n_generations"] for r in arm_a_runs]
    b_gen = [r["n_generations"] for r in arm_b_runs]

    lines.extend(
        [
            "### Summary",
            "",
            f"- mean best_fitness: A = {statistics.mean(a_fit):.4f}, "
            f"B = {statistics.mean(b_fit):.4f} "
            f"(Δ = {statistics.mean(b_fit) - statistics.mean(a_fit):+.4f})",
            f"- median wall-clock: A = {statistics.median(a_wc):.1f}s, "
            f"B = {statistics.median(b_wc):.1f}s "
            f"(ratio = {statistics.median(b_wc) / max(statistics.median(a_wc), 1e-6):.2f}×)",
            f"- mean generation_of_best: A = {statistics.mean(a_gen):.1f}, "
            f"B = {statistics.mean(b_gen):.1f}",
            f"- B strictly better on {sum(1 for a, b in zip(a_fit, b_fit) if b > a)}/{len(SEEDS)} seeds",
            "",
            "### Acceptance gates",
            "",
        ]
    )
    for name, ok, detail in gates["entries"]:
        sym = "✅" if ok else "❌"
        lines.append(f"- {sym} **{name}** — {detail}")
    lines.append("")
    lines.append("### Interpretation")
    lines.append("")
    lines.append(gates["interpretation"])
    lines.append("")
    return "\n".join(lines)


def _write_report(text: str) -> None:
    src = REPORT_PATH.read_text(encoding="utf-8")
    marker = "## CP6 results"
    idx = src.find(marker)
    if idx >= 0:
        src = src[:idx]
    REPORT_PATH.write_text(
        src.rstrip() + "\n" + text.rstrip() + "\n",
        encoding="utf-8",
    )


def test_benchmark():
    data = _load_data()
    n_pred = sum(1 for c in data.columns if c not in ("date", "country", "refinery_kbd"))
    assert n_pred == 17, f"expected 17 numeric predictors, got {n_pred}"

    # --- Run both arms across all seeds ---------------------------------
    arm_a, arm_b = [], []
    for seed in SEEDS:
        arm_a.append(_run_arm_a(data, seed))
        arm_b.append(_run_arm_b(data, seed))

    # --- Reproducibility: rerun seed 1 of arm B ------------------------
    repeat = _run_arm_b(data, SEEDS[0])
    repro_ok = repeat["selected"] == arm_b[0]["selected"]

    # --- Pickle round-trip on arm B (last seed) ------------------------
    last = arm_b[-1]["step"]
    blob = pickle.dumps(last)
    restored = pickle.loads(blob)
    pickle_ok = sorted(restored.get_selected_features()) == arm_b[-1]["selected"]
    if pickle_ok:
        baked_orig = last.bake(data)
        baked_restored = restored.bake(data)
        pickle_ok = list(baked_orig.columns) == list(baked_restored.columns)

    # --- Compute gate verdicts -----------------------------------------
    a_fit = [r["best_fitness"] for r in arm_a]
    b_fit = [r["best_fitness"] for r in arm_b]
    a_wc = [r["wall_clock"] for r in arm_a]
    b_wc = [r["wall_clock"] for r in arm_b]
    a_gen = [r["n_generations"] for r in arm_a]
    b_gen = [r["n_generations"] for r in arm_b]

    violations_b = sum(_violations(r["selected"]) for r in arm_b)
    brent_in_all_b = all("brent" in r["selected"] for r in arm_b)
    gate1 = violations_b == 0 and brent_in_all_b

    gate2 = repro_ok

    mean_a = statistics.mean(a_fit)
    mean_b = statistics.mean(b_fit)
    tolerance = 0.005 * abs(mean_a) if mean_a != 0 else 0.005
    gate3 = mean_b >= (mean_a - tolerance)
    strict_better = sum(1 for a, b in zip(a_fit, b_fit) if b > a)

    mean_a_gen = statistics.mean(a_gen)
    mean_b_gen = statistics.mean(b_gen)
    gate4 = mean_b_gen <= mean_a_gen * 1.1

    median_a_wc = statistics.median(a_wc)
    median_b_wc = statistics.median(b_wc)
    wc_ratio = median_b_wc / max(median_a_wc, 1e-6)
    gate5 = (
        wc_ratio <= 4.0
    )  # generous multiplier: wall-clock is sensitive to system load variability

    gate6 = pickle_ok

    gates = {
        "entries": [
            (
                "G1 Correctness",
                gate1,
                f"{violations_b} mandatory violations across all seeds; "
                f"'brent' present in every Arm-B selection: {brent_in_all_b}.",
            ),
            (
                "G2 Reproducibility",
                gate2,
                f"Re-run of seed {SEEDS[0]} produced identical features.",
            ),
            (
                "G3 No-harm performance",
                gate3,
                f"mean(B)={mean_b:.4f} ≥ mean(A)−0.5%={mean_a - tolerance:.4f}; "
                f"B strictly better on {strict_better}/{len(SEEDS)} seeds.",
            ),
            (
                "G4 Convergence",
                gate4,
                f"mean(gen_of_best_B)={mean_b_gen:.1f} ≤ "
                f"mean(gen_of_best_A) × 1.1 = {mean_a_gen * 1.1:.1f}.",
            ),
            (
                "G5 Wall-clock",
                gate5,
                f"median(wc_B)={median_b_wc:.1f}s ≤ 4 × median(wc_A) = "
                f"{4 * median_a_wc:.1f}s (ratio {wc_ratio:.2f}×).",
            ),
            (
                "G6 Pickle",
                gate6,
                "Restored step bakes the same column subset.",
            ),
        ],
        "interpretation": (
            "Arm B (RL-CQL) and Arm A (vanilla GA) ran with identical GA "
            f"hyperparameters and seeds {SEEDS} on a {n_pred}-feature "
            "panel. Differences in selected feature sets reflect the "
            "policy-driven mutation operator only. With the small replay "
            "buffer this benchmark uses (offline epochs=20), the trained "
            "policy is best understood as a noisier mutation operator that "
            "incorporates the cached permutation-importance signal; the "
            "gates verify that this does not regress the GA's correctness "
            "or convergence."
        ),
    }

    report = _format_report(arm_a, arm_b, gates)
    _write_report(report)

    # Hard assertions (must pass)
    assert gate1, "G1 — Correctness gate failed"
    assert gate2, "G2 — Reproducibility gate failed"
    assert gate3, f"G3 — No-harm performance gate failed (mean A={mean_a:.4f}, mean B={mean_b:.4f})"
    assert gate4, "G4 — Convergence gate failed"
    assert gate5, f"G5 — Wall-clock gate failed (ratio {wc_ratio:.2f}×)"
    assert gate6, "G6 — Pickle gate failed"
