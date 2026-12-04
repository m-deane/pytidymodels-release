# Spec: sensitivity-history-and-kwargs
Status: DRAFT (autopilot, sign-off deferred to merge review)

## Problem Statement
Review findings A4-03 and A4-04 (`.claude/reviews/2026-11-08-tidy-interop-signals-backtest-optimize-sensitivity.md`).

A4-03: three lists of "history-dependent" recipe steps disagree: `py_sensitivity/ts_utils.py::required_history_buffer` (if/elif on class names), `py_sensitivity/preprocess.py::HISTORY_DEPENDENT_STEP_CLASSES`, and `py_workflows/history_bake.py::_HISTORY_CLASS_MARKERS` (substring match). `required_history_buffer` returns 0 for lead, stationary, cumcount_sign, hampel and impute_locf, so `perturb='raw'` is downgraded to `'baked'` with a warning that calls the modes "functionally identical". Repro: `step_cumcount_sign` + `perturb='raw'` returned `baked`.

A4-04: every engine takes `**_unused`, so an unknown keyword is swallowed (`pdp` with `grid_resoluton=3` used the 50-point default).

## Design
- One registry, `py_recipes/history_registry.py` (home chosen for no import cycle: `py_recipes` imports neither `py_sensitivity` nor `py_workflows`; `py_sensitivity` imports no other `py_*` at top level; `py_workflows` imports `py_sensitivity` only lazily). Entries are keyed by canonical step name (class name minus `Prepared`/`Step` prefix, lower-cased), so `StepStationary` (a step that is its own prepared form) and `PreparedStepLag` both resolve without importing optional step modules. Each entry maps a prepared step to a `HistoryNeed(rows, unbounded)`.
- `required_history_buffer`, `PreprocessBridge` history classification and `recipe_needs_history` all consult it. `HISTORY_DEPENDENT_STEP_CLASSES` is kept as a derived name for compatibility.
- A4-04: allow-list per method is derived from the engine's own signature (named parameters minus the dispatcher-injected ones), so it cannot drift and no engine signature changes. Unknown keyword raises `SensitivityError` naming the bad key(s), the method and the allowed keys. Accepted for every method: the dispatcher's named parameters plus the MCP shared-bag keys `grid_resolution`, `n_bins`, `n_trajectories`, `shock_pct` (py_mcp/tools/sensitivity.py sends all four to every method; ignored where the method has no such option, as before).

## History inclusions (step -> rows needed)
| Step | Rows | Basis |
|---|---|---|
| lag / lag_auto / best_lag | max lag | `shift(lag)` |
| lead | max lead | kept: all three prior lists treated lead as history-dependent; `history_bake` prepends rows for it today |
| rolling | max window | trailing window then `shift(1)` |
| ewm | span | prior behaviour kept (warm-up proxy, not exact) |
| expanding | max(min_periods,1), UNBOUNDED | cumulative over every earlier row |
| diff | lag*differences | prior behaviour |
| pct_change | max period | prior behaviour |
| stationary | max per-column diff order + seasonal_period if seasonal diff applied | `diff()` then `diff(seasonal_period)` |
| fractional_diff | window (auto window: unbounded) | FFD weights window |
| volatility_ewm | span (+1 when returns computed) | `pct_change` then ewm |
| cumcount_sign | 1, UNBOUNDED | run length depends on all earlier rows |
| hampel | window-1 trailing, window//2 centered | rolling median/MAD |
| impute_locf | max_gap, or 1 UNBOUNDED when max_gap is None; 0 when direction='backward' | `ffill(limit=max_gap)` |
| impute_roll | window-1 trailing, window//2 centered | rolling statistic |
| permutation_entropy | window, or order UNBOUNDED when window is None | rolling entropy |
| oscillators | max(rsi periods, macd_slow+macd_signal, stoch_period+stoch_smooth_k) | indicator warm-up |
| risk | hurst_window; drawdown is UNBOUNDED | running max |
| trend | 2*max(adx periods) | ADX smoothing |
| volatility | max(atr periods)+1, bbands_period | ATR / Bollinger warm-up |

Unbounded steps get the whole history buffer in `PreprocessBridge.bake_with_history` instead of `tail(n)`, otherwise their value would depend on how many rows were sliced.

Exclusions (read `bake()`; no earlier-row access): deseasonalize and detrend (calendar/position from fitted parameters), weight_time_decay (age against a stored reference date), step_select_* (column selection), date/fourier/holiday/timeseries_signature/cyclic (deterministic functions of the date), impute_mean/median/mode/knn/linear/bag (fitted constants or row-local), normalize/scale/center/dummy/encoders (fitted constants). `StepStationary` was previously matched by substring in `history_bake` but also `StepSelectStationary` (selection only); the latter is no longer treated as history-dependent.

## Scope (in)
`py_recipes/history_registry.py` (new); `py_sensitivity/ts_utils.py`, `preprocess.py`, `core.py`; `py_workflows/history_bake.py`; new tests.

## Scope (out)
Engine signatures; `py_mcp`; making expanding/ewm exact for every buffer length beyond the unbounded handling; steps not found history-dependent above.

## Acceptance Criteria (scripts in `ac/`, exit 0 = pass)
| AC | Kind | Claim |
|---|---|---|
| ac1_required_history.py | falsifying | `required_history_buffer` on real prepared recipes gives hand-computed lengths for lead, stationary (plain + seasonal), cumcount_sign, hampel, impute_locf, impute_roll, and keeps lag/rolling/diff values |
| ac2_raw_not_downgraded.py | falsifying | `sensitivity(method='pdp', perturb='raw')` on a `step_cumcount_sign` workflow keeps `raw`, emits no downgrade warning, and the shocked `x_signrun` column moves in the baked frame |
| ac3_single_source.py | falsifying | for 10 recipe builders written independently in the script, `recipe_needs_history`, `required_history_buffer` > 0 and the bridge's `requires_history` agree; non-history steps (normalize, deseasonalize) agree on False |
| ac4_unknown_kwarg.py | falsifying | `pdp` with `grid_resoluton=3` raises `SensitivityError` naming `grid_resoluton` and `grid_resolution`; a bogus key fails for all 11 methods |
| ac5_valid_kwargs.py | preservation | valid method kwargs and the MCP shared-bag keys still run for every method; `pdp grid_resolution=3` gives a 3-point grid |
| ac6_unbounded_full_buffer.py | falsifying | for an unbounded step the raw bake over a slice equals the baked full-series values (buffer is not tail-truncated) |

## Open Questions
- Should the MCP shared-bag keys be sent only to the methods that use them (py_mcp change, out of scope here)? The tolerance can then be removed.
- ewm stays a warm-up proxy (span rows); an exact value needs the full series.

## Falsification log
Run from /tmp with PYTHONPATH at a worktree of origin/main (6337d94b), then at the branch.

| AC | main | branch | Reason on main |
|---|---|---|---|
| ac1 | 1 | 0 | `required_history_buffer` returned 0 for lead, stationary, cumcount_sign, hampel, impute_locf, impute_roll |
| ac2 | 1 | 0 | downgrade warning "falling back to perturb='baked'" emitted |
| ac3 | 1 | 0 | history_bake missed cumcount/hampel/locf/roll; required_history_buffer missed 6 steps; bridge flag missed stationary and the same |
| ac4 | 1 | 0 | `pdp` accepted `grid_resoluton=3` silently |
| ac5 (preservation) | 0 | 0 | valid and shared-bag kwargs run on both |
| ac6 | 1 | 0 | no buffer was used (history 0), run length restarted at 1; mutant with the full-buffer rule disabled also exits 1 |

Test changes: none to existing tests. New: tests/test_sensitivity/test_history_registry_and_kwargs.py (52 tests).
