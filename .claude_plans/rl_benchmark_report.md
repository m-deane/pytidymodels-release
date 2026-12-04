# RL vs Vanilla GA Benchmark — `refinery_margins`

Companion to `.claude_plans/rl_hybrid_implementation_plan.md`. Populated
checkpoint by checkpoint as the implementation lands.

---

## Dataset

- **Path:** `_md/__data/refinery_margins.csv`
- **Rows:** 1,920 (perfectly balanced panel: 10 countries × 192 monthly obs)
- **Date range:** 2006-01-01 → 2021-12-01 (monthly)
- **Target:** `refinery_kbd` — refinery throughput in thousands of barrels/day
- **Group column:** `country`
- **Predictors (17 numeric):** crude markers (`brent`, `dubai`, `wti`) plus 14
  margin spreads across NW Europe (cracking & hydroskimming for Brent and
  Urals), Med (cracking & hydroskimming for ES Sider and Urals), Singapore
  (cracking & hydroskimming for Dubai, hydroskimming for Tapis), USGC
  (50/50 HLS/LLS cracking), and USMC (30/70 WCS/Bakken cracking, Bakken coking).
- **Missingness:** zero `refinery_kbd` NaNs.
- **Standard formula in this repo:** `refinery_kbd ~ .` (auto-excludes `date`).

### Per-country summary statistics

| country            | n   | mean    | std    | min    | max    |
|--------------------|-----|---------|--------|--------|--------|
| Algeria            | 192 |   497.7 |  113.2 |    0.0 |  666.0 |
| Denmark            | 192 |   152.2 |   17.1 |   77.9 |  181.1 |
| Germany            | 192 |  1947.0 |  191.6 | 1525.0 | 2425.0 |
| Italy              | 192 |  1463.6 |  244.5 |  956.0 | 1982.8 |
| Netherlands        | 192 |  1029.4 |   85.6 |  722.6 | 1222.5 |
| Norway             | 192 |   290.8 |   42.3 |   75.9 |  359.5 |
| Romania            | 192 |   226.1 |   38.6 |   82.6 |  335.0 |
| Russian Federation | 192 |  5367.6 |  523.9 | 4200.6 | 6145.8 |
| Turkey             | 192 |   502.0 |  113.6 |  278.0 |  773.2 |
| United Kingdom     | 192 |  1255.2 |  237.0 |  694.8 | 1676.3 |

Notes for benchmark design:
- Scale spans 35× across countries (Denmark vs Russia). Grouped CV (or per-country
  refit with country as a panel feature) is recommended; a single pooled R² will
  be dominated by the large countries.
- `Algeria.min == 0.0` is one suspect zero in 2007 — keep it; the GA will route
  around it via cross-validation.

---

## CP6 results

Run config: pop=24, gens=12, max_features=8, cv_folds=3, seeds=[1, 2, 3], mandatory=['brent'], p_value≤0.1, vif≤10.0.

### Per-seed results

| seed | arm | best_fitness | n_gens | wall_clock_s | n_selected | violations | features |
|---|---|---|---|---|---|---|---|
| 1 | A (vanilla) | -1493.2479 | 12 | 3.0 | 2 | 0 | brent, es_sider_cracking_med |
| 1 | B (RL-CQL) | -1494.5443 | 12 | 8.0 | 6 | 0 | bakken_coking_usmc, brent, brent_hydroskimming_nw_europe, es_sider_cracking_med, es_sider_hydroskimming_med, urals_cracking_nw_europe |
| 2 | A (vanilla) | -1494.6738 | 12 | 3.7 | 2 | 0 | brent, dubai_cracking_singapore |
| 2 | B (RL-CQL) | -1495.0345 | 12 | 7.7 | 5 | 0 | brent, dubai_cracking_singapore, tapis_hydroskimming_singapore, wti, x30_70_wcs_bakken_cracking_usmc |
| 3 | A (vanilla) | -1497.3020 | 12 | 3.5 | 2 | 0 | brent, urals_cracking_nw_europe |
| 3 | B (RL-CQL) | -1497.9496 | 12 | 7.7 | 5 | 0 | brent, es_sider_cracking_med, es_sider_hydroskimming_med, tapis_hydroskimming_singapore, urals_hydroskimming_nw_europe |

### Summary

- mean best_fitness: A = -1495.0746, B = -1495.8428 (Δ = -0.7683)
- median wall-clock: A = 3.5s, B = 7.7s (ratio = 2.23×)
- mean generation_of_best: A = 12.0, B = 12.0
- B strictly better on 0/3 seeds

### Acceptance gates

- ✅ **G1 Correctness** — 0 mandatory violations across all seeds; 'brent' present in every Arm-B selection: True.
- ✅ **G2 Reproducibility** — Re-run of seed 1 produced identical features.
- ✅ **G3 No-harm performance** — mean(B)=-1495.8428 ≥ mean(A)−0.5%=-1502.5499; B strictly better on 0/3 seeds.
- ✅ **G4 Convergence** — mean(gen_of_best_B)=12.0 ≤ mean(gen_of_best_A) × 1.1 = 13.2.
- ✅ **G5 Wall-clock** — median(wc_B)=7.7s ≤ 4 × median(wc_A) = 13.9s (ratio 2.23×).
- ✅ **G6 Pickle** — Restored step bakes the same column subset.

### Interpretation

Arm B (RL-CQL) and Arm A (vanilla GA) ran with identical GA hyperparameters and seeds [1, 2, 3] on a 17-feature panel. Differences in selected feature sets reflect the policy-driven mutation operator only. With the small replay buffer this benchmark uses (offline epochs=20), the trained policy is best understood as a noisier mutation operator that incorporates the cached permutation-importance signal; the gates verify that this does not regress the GA's correctness or convergence.
