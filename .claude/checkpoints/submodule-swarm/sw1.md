# SW1 ledger: py_signals

Workstream: SW1. Branch: `submodule-swarm/sw1-signals`. Base: `origin/main` at `3ae628157`.

Credences are a working heuristic, not calibrated probabilities. The word after each number (low / medium / high) says how firmly it is held. Nothing here is a measured percentage.

## Status

Phase 0 committed in `374b2ffbf` before any read of `py_signals`. Phases 1 and 2 committed in `b1a9e43da` before the library edit. S1 is implemented. The SHAP `expected_value` array crash showed up when the signals suite was run (5 failures in `tests/test_signals/explanation/test_shap_explainer.py`, `TypeError` at `float(expected_value)`). That line was already on `main`. It is fixed in the same change.

Package measured this run: 38 Python files, 24,925 lines. `tests/test_signals`: 71 `test_*.py` files, 24,065 lines.

## Prior updates

| # | Prior | Start | Posterior | Evidence | Disconfirming observation |
|---|---|---|---|---|---|
| P1 | visualization helpers duplicate `py_visualize` or `py_story` | 0.55 (medium) | **0.15** (low) | **Moderate.** AST intersection of function names across `py_signals/visualization`, `py_visualize` and `py_story` is empty (0 shared names). Signals palette is horizon blues and outcome greens (`config.py` hexes `#1a1a2e`, `#2ecc71`). `py_visualize` themes use emerald `#10b981`. `apply_style` is not `apply_theme`. | Searched both theme modules for a shared save/axis helper name and found none. Role is similar. The code is not a copy. |
| P2 | signals SHAP and `py_interpret.shap_engine` disagree on an edge case | 0.50 (medium) | **0.20** (low) | **Moderate.** `DivergenceExplainer` fits a surrogate on a `DivergencePanel` (`shap_explainer.py` `_fit_for_date`). `ShapEngine.explain` takes a `ModelFit`. They do not accept the same object, so they cannot disagree on one fit. Signals calls `shap.TreeExplainer` directly and does not use `shap_values_exact`. | Looked for a shared sign guard or a common entry point. There is none. A version-skew bug is possible and unrun; it is not an observed disagreement. |
| P3 | point-in-time guards run in `core/` and are missing on analysis entry points | 0.40 (medium) | **0.20** (low) | **Moderate.** 19 public `panel`/`cohorts` functions take `as_of`. The analysis functions named in `py_signals/__init__.py` (`validate_signal`, `optimal_timing`, `posterior_convergence_probability`, and the other panel-first functions in `analysis/`) call `_apply_as_of`. `collect_convergence_trials` takes cohorts, which are already built. | The gap that is real is not `as_of`. It is cross-series pooling. That is H1, not P3. |
| P4 | some `__all__` names have no direct test | 0.55 (medium) | **0.40** (medium) | **Strong.** Substring search of `tests/test_signals` against the public lists. Root `__all__` misses only `TradeResult`. `analysis.__all__` misses `ConvergenceTrial`, `collect_convergence_trials`, `ConclusionEnum`. `visualization.__all__` (35 names) misses `plot_convergence_by_quantile`. The other names appear in tests. | The miss list is four names plus one alias, not a dark public surface. Chapter 77 calls `plot_convergence_by_quantile`, so the hole is real and narrow. |
| P5 | textbook signals chapters describe behaviour the live code no longer has | 0.35 (low) | **0.20** (low) | **Moderate.** Chapters 54, 77 and 78 call `z_score`, `convergence_by_quantile`, `plot_convergence_by_quantile`, `estimate_half_life`, `half_life_by_target` and `as_of=`. Those names and the `as_of` contract match the code. Chapter 78 says `half_life_by_target` fits one AR(1) per target month, which is what the ungrouped code does. | Did not execute the chapter snippets in this phase (falsifier in Phase 4). No stale name turned up in the grep. |
| P6 | a signal object cannot enter `py_backtest` or `py_optimize` without hand-built glue | 0.25 (low) | **0.55** (medium) | **Moderate.** `vintaged_forecast_from_backtest` already builds a `VintagedForecast` from duck-typed `BacktestResults` (backtest to signals). Nothing accepts a `DivergencePanel` as a `VintageCV` or an `opt_spec` fit. The column roles also disagree: signals rejects a vintage after the observation date; backtest `validate_vintage_data` rejects an as-of before the observation date (ran both; see H2). | The backtest-to-signals adapter disconfirms "no handoff exists". The reverse direction is still glue. |
| P7 | the three vintage checkers reject different panels for the same leak | 0.25 (low) | **0.80** (high) | **Strong.** One-row frames. Late vintage (observation 2024-06-01, vintage +3 days): `_validate_vintage_integrity` raises `VintageIntegrityError`, `validate_vintage_data` accepts. Early vintage (−3 days): signals accepts, backtest raises `ValueError`. `validate_future_predictors` is a policy enum, not a row check. | They are not three copies of one check. Merging them would break a real difference. |
| H1 | statistics keyed only on date or `target_period` mix stacked `group` series. New, started at 0.25. | 0.25 (low) | **0.90** (high) | **Strong.** Ran on current `main` code. `z_score(window=5, within='target_period')`: max abs diff on series A after stacking a 100x series is 1.093 (38 finite rows). `half_life_by_target`: series A alone `n=30`, half-life 0.518; stacked with a second series on the same target, `n=60`, half-life 0.168, no `group` column. `signal_rank_autocorrelation` lag 1: series A alone 0.9999; stacked result NaN. | `#534` already refuses stacked groups in `as_cohorts` and `detect_convergence_failures`. `z_score`, `half_life_by_target` and `signal_rank_autocorrelation` were not in that pass. Same `groupby` shape is still in `percentile_rank`, `deseasonalize`, `seasonal_z_score`, `seasonal_metrics`, `signal_divergence_autocorrelation`, `test_cointegration`, `test_stability`, `walk_forward_test`, `convergence_by_quantile`, `detect_regime_breaks` (`mean_divergence`) and the SHAP rolling features. |

Priors did not all get stronger. P1, P2, P3 and P5 moved down. H1 and P7 moved up on commands that were run. That is the opposite of a confirming pass.

## Surviving change set ranked by fitness

Arithmetic: `fitness = 1.2*F1 + 1.2*F2 + 1.0*F3 + 0.8*F4 - 2*blast - 1*gap + 1.5*realised`. Each axis is 0 to 5.

### S1. Implement. Series identity includes `group`. Fitness 15.9

When `group` has more than one value, score inside each series where the return can grow a row or stay a panel (`z_score`, `percentile_rank`, `deseasonalize`, `seasonal_metrics`, `seasonal_z_score`, `half_life_by_target`, `signal_rank_autocorrelation`, `signal_divergence_autocorrelation`, SHAP rolling features). Where the function returns one pooled statistic, raise `ConfigurationError` through the existing `_refuse_stacked_groups`, naming the groups and the function (`test_cointegration`, `test_stability`, `walk_forward_test`, `convergence_by_quantile`, `detect_regime_breaks`). One group, or no `group` column, keeps today's result.

F1=5 -> 6.0; F2=4 -> 4.8; F3=2 -> 2.0; F4=2 -> 1.6; blast 3 -> -6; gap 0 -> 0; realised 5 -> +7.5. Sum of weighted axes 14.4; minus 6; plus 7.5; total 15.9.

Blast is 3 because `DivergencePanel` and `half_life_by_target` are public. The ungrouped path is not edited. The grouped path currently returns a wrong number.

### S2. Deliberate omission (F3). Do not merge the three vintage checkers. Fitness not competed

`_validate_vintage_integrity` means "publication date is not after the observation". `validate_vintage_data` means "the snapshot date is not before the observation". `validate_future_predictors` checks a string policy. H2/P7 showed they accept opposite rows. A shared helper would need a flag for the direction of time, which is a new API in `py_backtest` (not this workstream). Left for a consolidation agent, with the direction written down.

### S3. Deliberate omission (F3). Do not route signals SHAP through `py_interpret`. Fitness not competed

Different input types (`DivergencePanel` surrogate vs `ModelFit`). Importing `py_interpret` from `py_signals` would be a new cross-package edge for a path that was not shown to disagree. `shap.TreeExplainer` staying local is the smaller risk. Noted for the consolidation agent: signals does not use `tree_explainer_kwargs` / `shap_values_exact`.

## Culled candidates

Gen 0 seeds (claim, axis, seed), then the cut.

| ID | Claim | Axis | Seed | Why it died |
|---|---|---|---|---|
| G0-1 | viz theme/save helpers are copies | F3 | prior P1 | Name intersection 0. Culled. Becomes S3's neighbour, not a change. |
| G0-2 | SHAP sign handling disagrees | F1 | prior P2 | Different objects. No shared run. Culled as a defect. Survives only as omission S3. |
| G0-3 | analysis entry points skip `as_of` | F2 | prior P3 | The named analysis functions call `_apply_as_of`. Culled. |
| G0-4 | add direct tests for `collect_convergence_trials`, `TradeResult`, `plot_convergence_by_quantile` | F2 | prior P4 | A test of current behaviour would pass today. Status quo, not a defect. Culled. |
| G0-5 | textbook snippets no longer run | F1 | prior P5 | Names match. Snippets not executed yet. Not a change. |
| G0-6 | add `panel_to_vintage_frame` for `VintageCV` | F4 | absence | Column roles point opposite ways (P7). A mapper would invent a convention. Deferred. |
| G0-7 | `as_of=` on every plot function | F2 | contract | Plots draw the panel they are given. `as_of` already lives on the analysis calls. Low realised risk, wide public surface. Culled. |
| G0-8 | stacked groups are mixed outside `as_cohorts` | F1 | lineage #534 | Survives. This is H1 / S1. |
| G0-9 | zero `forward_value` still blows up a ratio | F1 | lineage #518 | `compute_divergence` already replaces inf with NaN. SHAP `price_ratio` already uses `.where(!= 0)`. No new failure found. Culled. |
| G0-10 | `signal_ic` should take `as_of` | F2 | contract | It scores a completed cohort, including the later settlement. Filtering rows with `as_of` would drop the settlement the metric needs. Needs a design. Deferred. |
| G0-11 | unify WAPE/Gini with `py_yardstick` | F3 | absence | `py_signals` does not define `wape` or `gini`. `py_yardstick` does. Nothing to merge inside this package. Culled. |
| G0-12 | doctest failures are broken examples | F1 | contract | Spot-read examples use a free name `panel`. They are illustrations. Not run as a gate. Culled as a defect. |
| G0-13 | `half_life_by_target` concatenates groups that share a target | F1 | lineage, sibling of G0-8 | Folded into S1 at Gen 2. |
| G0-14 | rank and level autocorrelation average across groups | F1 | lineage, sibling of G0-8 | Folded into S1 at Gen 2. |
| G0-15 | single-statistic tests should refuse stacked groups the way `as_cohorts` does | F2 | lineage #534 | Folded into S1 at Gen 2. |
| G0-16 | SHAP `divergence_ma5` rolls through other groups' rows | F2 | lineage, same groupby | Folded into S1 at Gen 2. |

Gen 1 kept G0-8, G0-13, G0-14, G0-15, G0-16 and narrowed each to "only when `nunique(group) > 1`, so a one-series panel is byte-stable". Gen 2 merged those five into S1 because they share one root: the series key drops `group`.

Median of the Gen 0 numeric ideas was low once P1-P3 failed. Elitism kept the F1 best (G0-8) and the F3 omissions (S2, S3). Nothing in Gen 2 beat S1. Stop.

## Culled candidates (short list for the next agent)

Do not re-open these unless a new run shows a failure: plot-theme merge, SHAP-engine merge, vintage-checker merge, `as_of` on plots, `as_of` on `signal_ic`, yardstick metric merge, direct tests whose assertions already pass, zero-forward ratio (already NaN).

## Calibration statement

Falsifiers that were run, and what they did:

- Ungrouped `half_life_by_target` on a 24-row AR(1) returned one row, `n=24`, half-life 0.459834, and no `group` column. The same series inside a two-group panel returned that same half-life on the `brent` row. `wti` on the same target month was 0.201509. A second series no longer moves the first.
- `tests/test_signals/integration/test_grouped_series_stats.py` was 8 failed, 1 passed before the edit (the pass is the one-group control). After the edit the file is 9 passed, and `pytest tests/test_signals tests/test_architecture/test_signals_layer.py -q` is 1834 passed, 6 skipped.
- `pytest tests/test_architecture -q` is 298 passed, 4 skipped. `test_signals_layer.py` is in that run.
- `mkdocs build --strict --config-file textbook/mkdocs.yml` completed. `run_doc_snippets.py --changed origin/main` ran 0 fences.

Seen, not inferred: the three numeric diffs in H1, the vintage accept/reject pairs, the 8 failing tests, and the SHAP `TypeError` on `expected_value`. Inferred from the same `groupby` shape, then locked with tests that failed first: percentile, seasonal mean, divergence autocorrelation, cointegration, stability, walk-forward, quantile convergence, regime breaks, SHAP rolling window.

Least confident item: `detect_regime_breaks` on the default metric (`compression_rate`) already raised, via `as_cohorts`, before this change. The new guard fires earlier and covers `metric="mean_divergence"`, which averaged across series. I did not print a before/after number for that metric. The test only checks that a stacked panel raises `ConfigurationError` and names both groups.

Could not verify: numerical parity of signals `TreeExplainer` with `py_interpret.shap_values_exact` (different inputs), and the standalone `py-tidysignal` mirror (the sync test skips when that checkout is absent). `black --check --line-length 88 py_signals` still wants to reformat `analysis/bayesian.py`, which this change does not touch. `mypy py_signals` reports 168 errors in 19 files, including older ones in the files edited here (`DivergencePanel` annotations, `shap_explainer` `None` model). Priors P1, P2, P3 and P5 were not supported. H1 and P7 were.
