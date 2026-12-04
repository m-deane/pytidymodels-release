# Absorbing py-tidysignal into py-tidymodels2 — design and recommendation

Date: 2026-10-24/25. Scope: move the `py_tidysignals` package (py-tidysignal 0.6.1) into py-tidymodels2 (1.0.2) as a
top-level package, retire the standalone repo, and wire the full signals journey into the React dashboard.
Every claim below was checked by running code in throwaway copies of both repos; neither repo was changed.
The audit trail lives in `.claude_plans/tidysignal_absorption_2026-10-24/`.

## 1. Recommendation

**Recommendation: GO**

Absorb tidysignal, with the conditions listed in section 9 attached to the implementation plan.

- **It is feasible.** Copying the package and its test suite into py-tidymodels2 needed exactly one edit to get a
  fully green run: a `COPY py_tidysignals/ ./py_tidysignals/` line in the Space Dockerfile. All 1,551 tidysignal
  tests that pass on their own still pass inside py-tidymodels2 (under its `--strict-markers` configuration and
  root conftest), and the architecture suite is unchanged (244 passed, 3 skipped). The same result repeated in a
  fresh copy built from the original state.
- **Dependencies are not the blocker.** Both repos' core pins resolve together on Python 3.12 with no pin change
  (numpy 1.26.4, pandas 3.0.6), and also at their lowest allowed versions. The only real incompatibility is the
  Python floor: tidysignal needs 3.10+ and py-tidymodels2 still runs a 3.9 CI job (section 3).
- **It adds something py-tidymodels2 lacks.** py-tidymodels2 has nothing that joins vintaged fair values with a
  forward curve, builds delivery-month cohorts, measures convergence to settlement, picks entry timing, or turns
  that into a signal assessment. None of tidysignal's five analytics families has a counterpart; signal
  validation shares building blocks (cointegration, Brier score) but not the analysis itself.
- **The end-to-end journey works on a real backend.** Upload, fair-value model fit, point-in-time fair values per
  forecast date, signals, a chart, a fold-by-fold signal backtest, and a generated Python script were all run
  through the real FastAPI app (in-process test client, real settings, background jobs). The numbers matched an
  independent computation exactly, on two different synthetic datasets.
- **The HF Space can host it** with the packages it already installs; no additions are needed for the core calls.

What it is not: tidysignal does not replace py_backtest, and it is not a trading engine. Its recommendations are
research signals, not advice (section 5, labels).

## 2. What tidysignal adds and what it duplicates

**Value paths, by name.**

1. *Forecast-to-fair-value signals (adds capability).* A py-tidymodels2 workflow, refit at each forecast date on data
   published by that date, produces fair values for the next six delivery months; tidysignal aligns them with the
   forward curve and settlements and computes divergence, cohorts, convergence and an assessment. Demonstrated on 24
   and 36 monthly forecast dates of the distillates data (gasoil M2-M3 spread): 24 complete cohorts, 105 scored
   convergence trials, a non-degenerate assessment.
2. *Signal backtesting (adds capability).* py_rsample folds drive a refit of the fair-value model at each fold
   origin, and a per-fold signal metric (convergence hit rate, rank IC) comes out as a tidy `metric`/`value`
   frame. tidysignal's own walk-forward tools only take a finished panel; they cannot refit the fair-value model.
   On monthly data their default windows (756/63 rows, which assume daily data) return an inconclusive result.
3. *Analytics as they are (adds capability).* Alignment and divergence, cohorts and convergence, timing, and
   assessment have no py-tidymodels2 equivalent. Signal validation reuses ideas py-tidymodels2 also has.
4. *Other gaps found.* py-tidymodels2's own vintage backtester feeds post-forecast predictor values into test rows
   (section 4). That is a defect, so it does not count as a capability.

**Duplicated or overlapping capabilities, and how each is resolved** (py-tidymodels2 wins where both exist):

| capability | tidysignal | py-tidymodels2 | resolution |
|---|---|---|---|
| Brier score / ECE | `calibration_report` | `py_yardstick.brier_score`, `expected_calibration_error` | identical to machine precision; call yardstick, keep the reliability table |
| Cointegration (Engle-Granger) | `test_cointegration` | `StepSelectCointegration` (statsmodels `coint`) | identical p-values; keep tidysignal's panel-level wrapper, share one helper |
| HAC / Newey-West slope test | `hac_slope_test` | none public (HAC only inside `step_vif(method='ts')`) | keep tidysignal's; it is unique |
| Block-bootstrap CI | `block_bootstrap_ci` | none (MAPIE block resampler for conformal only) | keep tidysignal's |
| Diebold-Mariano / Newey-West | — | `dm_test` | no overlap |
| SHAP explanation | surrogate refit (`explain_divergence`) | `py_interpret` on the real fit | prefer `py_interpret` for model drivers; keep the surrogate only for divergence explanation |
| Plots | 23 functions, matplotlib default | Plotly + themes in `py_visualize` | dashboard uses `backend="plotly"`; bridge the palette to `py_visualize/themes.py` |
| Reports | `create_signal_report` | `py_story` | keep both; the signal report is domain-specific |

## 3. Library absorption design

**Name and layout.** Recommend `py_signals` as the package name. Keeping `py_tidysignals` costs nothing now
(the copy was green as-is), and renaming means 453 occurrences to rewrite in the package and tests, plus 209 in the example notebooks.
That is a mechanical sed job, so do it in the same change. It sits in the consumer tier with py_backtest and
py_optimize: no core layer may import it. Extend `tests/test_architecture/test_dependencies.py` with a rule that
nothing in `py_core` … `py_workflowsets` imports it, and add it to `ALL_PY_PACKAGES`.

**Python floor.** Recommend *gating the module to Python 3.10+* for this release, then dropping 3.9 at the next minor.
The package fails to import on 3.9.6 at `exceptions.py:29`. Construct count: one file with `X | Y` annotations and no
`from __future__ import annotations` (`exceptions.py`), one runtime union alias that fails even with the future
import (`utils/horizon.py:14`), 13 `zip(..., strict=...)` calls in 7 files (12 of them `strict=False`), no `match`
statements and no other 3.10-only APIs. A back-port is small (about 9 files). Gating means fewer edits now and
leaves 3.9 users with a clear error instead of a broken import:
- `py_signals/__init__.py` raises `ImportError("py_signals requires Python 3.10+")` on older versions;
- `tests/test_signals/conftest.py` skips the directory on 3.9;
- the 3.9 job in `.github/workflows/test.yml` keeps running everything else.

**Dependencies and package lists.** All runtime imports (pandas, numpy, scipy, statsmodels, matplotlib, plotly)
are already core dependencies of py-tidymodels2. tidysignal's optional extras map as follows. shap is already pinned
by `[interpret]` (0.48.0 satisfies `>=0.42`). seaborn and kaleido are declared but never imported, so drop them.
xarray is needed only by `to_xarray()`, so give it a small `[signals]` extra or leave it to users. Hand-kept lists
to update:
- the Dockerfile COPY line (enforced by a test);
- the CI wheel-smoke import list (`.github/workflows/test.yml`);
- `[tool.coverage.run] source` in `pyproject.toml`;
- `ALL_PY_PACKAGES`.

The last three already omit `py_optimize`, and coverage also omits `py_core` and `py_sensitivity`, so fix that
drift in the same change.

**Tests.** Move the suite to `tests/test_signals/`, merging tidysignal's root `conftest.py` collection hooks into
that directory's conftest. No marker registration was needed. Three library functions are named `test_*` (
`test_cointegration`, `test_predictive_power`, `test_stability`), and importing them unaliased into any test module
creates three spurious, erroring tests. Set `__test__ = False` on them, as `test_hac_slope` already has. Better still,
rename them `cointegration_test` and so on, with deprecated aliases.

**Overlaps and collisions.** The swaps in section 2 each get a parity test: a fixed seeded dataset, both
implementations, and a relative tolerance of 1e-6. Collision map:
- `relative_horizon`: py_backtest emits the string `"NM ahead"` clamped to at least 1; tidysignal uses an integer
  with M+0 as the settlement row. The adapter never parses py_backtest labels. It recomputes the month difference
  from dates, as `align()` does.
- `as_of`: the dashboard picks one vintage per date; tidysignal cuts the timeline at a date. Use distinct names in
  code (`vintage_as_of` vs `timeline_cutoff`) and in the UI.
- `ValidationResult`, `parse_period`, `plot_horizon_comparison`: names exist in both code bases. Export the
  tidysignal ones only under the package namespace, never re-exported at top level.
- Metric direction: py_tune minimises unknown metric names, while `WorkflowSet.rank_results` maximises them. A new
  signal metric (hit rate, IC) is ranked in opposite orders by the two paths (shown for `signal_ic` and
  `convergence_hit_rate`). Give yardstick metrics a `direction` attribute, read it in both places, and register
  the signal metrics as maximise.

**Runtime safety.** tidysignal has no JSON layer. `AssessmentResult.to_dict()` returns pandas Timestamps (so
`json.dumps` fails) and drops `key_factors` and `warnings`. `SignalReport` has no `to_dict`, and four of its fields
are result objects. Add a `to_json_dict()` on each result type (Timestamps to ISO strings, Enums to values, numpy to
lists, NaN/inf to null, all documented fields kept), or a single serializer module in the backend. The scratch
serializer used here was about 30 lines. `PlotConfig` is a process-global mutable singleton, so the server must
never call `set_config`; always pass `backend="plotly"` per call.

**Repo transition.** Recommend `git subtree add --prefix=py_signals` from a filter-repo'd branch of py-tidysignal
(`git filter-repo --path py_tidysignals/ --path tests/ --path-rename py_tidysignals/:py_signals/`). This keeps
blame for the 99 commits at a modest cost. A plain copy is acceptable if history is not wanted, but that cannot be
undone later. After absorption the version follows py-tidymodels2. Archive the GitHub repo with a README pointer.
Migrate:
- the README API section (into `docs/`);
- the ADR on as-of semantics (into `docs/design/`);
- `CHANGELOG.md` (as a historical section).

Leave behind `.claude_research/`, `NEXT_PHASE.md` and the old scope documents. Their "no dashboard, no backtesting"
statements describe the standalone package and are superseded.

**Façade.** A thin façade in tidymodels idiom was prototyped in 94 lines with no edits to tidysignal internals:
- `vintaged_forecast_from_predictions(per_vintage, ...)`: builds the fair-value input from per-forecast-date fits
  and raises if any input row was published after its forecast date;
- `signal_ic(panel, horizon)` and `convergence_hit_rate(panel, horizon)`: yardstick-shaped `metric`/`value` frames;
- `signals_from_workflow(wf, vintages, frames_for, forwards, settlements, ...)`: refit, align, assess and score in
  one call.

Ship it as `py_signals/tidymodels.py`.

## 4. Point-in-time fair-value path

**Adapter API.** `vintaged_forecast_from_predictions` (above) takes, for each forecast date, the frame passed to
`fit()`, the frame passed to `predict()` and the predictions. It maps forecast date to `observation_date`,
delivery month to `target_period` (YYYY-MM) and prediction to `fundamental_value`.

**How publication dates set the data vintage.** `data_vintage` is the latest publication date among all rows
actually passed to `fit()` and `predict()` for that forecast date. Never set it to the forecast date by assumption.
In the distillates data the driver forecasts carry no publication date; they are produced at the forecast date, so
their publication date is that date. With 24 and 36 forecast dates, and on a second seed, every forecast date's
inputs were published on or before it, and the stamped vintage equalled that maximum. A test should assert this for
every forecast date.

**Look-ahead guard.** tidysignal's integrity check compares only the stamped vintage columns with the observation
date (`core/vintaged_forecast.py:165-176`), so it cannot see leakage in the model inputs. Two consequences:
- Do not feed `py_backtest` predictions straight in. `VintageSplit.testing()` fills future test rows with the first
  release of each predictor, which is published after the forecast date. In every fold tried, all test-row driver
  values were published 4-8 weeks after the fold's vintage date (`py_backtest/vintage_split.py:243-283`). Either add
  a `point_in_time_only=True` mode that refuses such rows, or build fair values only through the adapter, which
  checks publication dates.
- The stored `/api/workflow/run` fit is trained on the latest data only, so it cannot supply earlier forecast dates.
  The signals job must refit per forecast date.

**Uploaded fair values (analytics as they are).** Also accept an uploaded long fair-value file with
`observation_date`, `target_period`, `fair_value` and `data_vintage` columns, validated with `validate=True`. The UI
labels it "user-supplied fair values (vintage not verified)".

## 5. Dashboard end-to-end wiring

Nothing in the dashboard auto-discovers a new panel: tab lists, labels and Spatial Hub stations are static, and the
smallest recent tab addition touched 7 files. The table lists every file. All existing paths were checked to exist,
and every new file's parent directory exists.

| step | backend files | classic shell | Spatial Hub | tests | precedent |
|---|---|---|---|---|---|
| Load | `api/routes/data.py` (upload, unchanged); new `api/routes/signals.py` `POST /api/signals/datasets` (register fundamentals / forwards / settlements file ids + column roles); new `services/signals_service.py` (split and pivot) | `features/workflow/DataUploadSection.tsx`; new `features/dashboard/SignalsTab.tsx` (table-role picker) | same `SignalsTab.tsx` mounted from `preview-orbital/sections.ts`, `types.ts`, `useOrbitalNav.ts`, `variations/hub/stationMeta.ts` | new `react-dashboard/tests/test_signals_route.py` | `3dc191600` |
| Fair-value model | `api/routes/workflow.py` `POST /api/workflow/run` on the pivoted training frame; per-forecast-date refit inside the signals job (`services/signals_service.py`); reload pattern from `api/routes/whatif.py` | model picker reused in `SignalsTab.tsx` | same | `test_payload_contract.py` entry for the new payload keys | `c35b7b755` |
| Signals | `/api/signals/run` + `/api/signals/status/{job_id}`; new `services/signals_serializer.py`; `main.py` include_router | new `api/signals.ts`; results in `SignalsTab.tsx` | same | `test_signals_route.py`; `e2e_harness.py` config | `c35b7b755` |
| Charts | `/api/signals/figure/{job_id}/{kind}` returns Plotly JSON from tidysignal (`backend="plotly"`) | new `features/dashboard/SignalsCharts.tsx`; `store/navigationStore.ts` (`DASHBOARD_TABS`), `navigation/routes.ts` (`DASHBOARD_TAB_LABELS`), `components/layout/Sidebar.tsx`, `App.tsx` | `stationMeta.ts`, `sections.ts` | Vitest for `SignalsCharts.tsx` | `ad7f6fecc` (and add the Hub registration that commit forgot) |
| Backtest | `/api/signals/backtest/run` (per-fold refit job) next to `api/routes/backtest.py` | panel in `SignalsTab.tsx`, reusing `features/backtest/BacktestTab.tsx` patterns | same | route test with a fold-count assertion | `c35b7b755` |
| Code export | — | `utils/codeGenerator.ts` emits load, refit loop, align, assess | same component | `.github/workflows/dashboard-codegen.yml` round-trip; `tests/test_codegen_api_verification.py` | `3dc191600` |
| Labels | `AssessmentResult` recommendation passed through unchanged plus a `label` field | "Research signal — not investment advice" banner; rename UI terms: "convergence" → "price convergence to settlement", "recommendation" → "signal direction", "as-of" → "timeline cutoff" (keep `AsOfRunNotice.tsx` wording for vintage selection) | same | Vitest snapshot of labels | — |

**Background jobs.** Every heavy call runs as a `/run` + `/status` job, never synchronously, matching the existing
workflow pattern. On the distillates data the calls are fast: validation, evolution, the full report and the SHAP
surrogate took 13 s at most under heavy machine load. Larger daily panels and the 2,000-resample bootstraps scale
with rows, so the job pattern stays. The prototype job finished 24 forecast-date refits plus signals in 15 s.

**Charts.** Use server-side Plotly figure JSON from tidysignal's 23 dual-backend functions. The cost is one
endpoint, a generic Plotly renderer component (the dashboard already renders Plotly), and a theme bridge to the
emerald palette. Rebuilding the charts natively in React would mean re-implementing about 23 chart types and their
aggregations in TypeScript, which is weeks of work and a second source of truth. Rebuild only the one or two charts
that need dashboard interactivity (cohort drill-down) later.

**Codegen.** Extend `frontend/src/utils/codeGenerator.ts` to emit the per-forecast-date refit loop, the fair-value
input, `align`, and `assess_signal`. A prototype script of that shape reproduced the backend's divergences exactly,
in a clean environment with only the repo on the path. Add a fixture to the existing codegen CI round-trip.

**Payload contract and parity tests.** The Pydantic `WorkflowConfig` silently drops undeclared keys, so the
signals payload gets its own model, plus an entry in `react-dashboard/tests/test_payload_contract.py`. TS types are
hand-written, so add a contract test that the signals response keys match `api/signals.ts`.

**Follow-ups (not required for this decision).** MCP tools for signals, report export (HTML/PDF), and
textbook/docs chapters.

## 6. Test data and acceptance tests

**Distillates (fair-value path).** Pin every argument:
```
python _md/__data/generate_distillate_quantamentals.py --fast --seed 42 --end-date 2026-10-23 --out-dir <tmp>
```
This gives 74,866 long rows in about 50 s. The forecast dates in this table are monthly (first of month, 106 dates),
not weekly. `fundamental_forecast` rows are driver forecasts, not fair values; the fair-value model maps drivers to
the spread. Use 24 monthly forecast dates (2024-10 … 2026-09), a `linear_reg` on three stock drivers, and the
`gasoil_spread_m2_m3` forward curve and settlements. A second seed (7) gave the same structure and the same pass
results.

**Example panels (analytics as they are).** The five bundled `examples/data/*.csv` panels are stale. None has an
M+0 row and every row carries a settlement, so as fixtures every cohort looks complete and every convergence trial
is censored. Re-running the notebooks' generation cells under the current `align()` gives zero M+0 rows and zero
settlements. The fix is one loop bound: observe through M+0 instead of stopping at M+1. That regenerates panels
whose settlement sits only on the M+0 row; copper and PSV-TTF then give 63 and 54 complete cohorts. Ship the
regeneration as a script (about 75 lines) that writes into a temporary directory. The notebooks write
`examples/data/*.csv` relative to the current directory, so never run them inside the repo.

**End-to-end acceptance.** Write a real-backend Playwright spec, `e2e/signals.spec.ts`, modelled on
`e2e/grouped-importance.spec.ts`: upload, `/api/workflow/run` and status polling, `/api/signals/run` and status
polling, then assert finite divergences, ≥ 10 complete cohorts, and an assessment that is not "insufficient data".
Never stub the backend the way `e2e/optimise.spec.ts` does. Add a `react-dashboard/tests/e2e_harness.py` config
whose verdict refuses fabricated output, cross-checking the route's numbers against a library-only computation
(they matched exactly here).

**CI gaps.** CI does not run `react-dashboard/tests` or Vitest. GitHub Actions may not be running at all (billing),
so treat local runs as the gate until that is fixed. Separately, 31 `tests/test_backtest` plot tests fail in
sandboxed or headless environments, because the plot functions default to `show=True` and `fig.show()` starts a
browser server. Default `show=False`.

## 7. Deployment and CI

**HF Space Dockerfile (`react-dashboard/deploy/Dockerfile`).**
- Add `COPY py_signals/ ./py_signals/` (the drift test enforces it).
- No pip additions are needed: align, cohorts, convergence, timing, validation, convergence probability,
  assessment and a Plotly figure all ran on the Space's package set (Python 3.11, without smooth/nlopt). shap
  is needed only for the optional divergence explanation; if that is exposed, add shap 0.48.0 as a deliberate
  image change.
- Fix a pre-existing defect: lines 19, 21-23 and 28-40 have unquoted `pkg>=ver` tokens, which `/bin/sh` reads as
  output redirections. Those packages install unpinned and stray files named `=ver` are written. Quote every
  specifier.

**Root `react-dashboard/Dockerfile`.** It is not guarded by the drift test and already lacks `py_optimize`. Add both
lines or delete the file; it is not required for the Space.

**CI matrix.**
- The 3.9 job ignores `tests/test_signals` (or relies on the conftest skip).
- Add the package to the wheel-smoke import list on 3.10+.
- `dashboard-e2e.yml` (Python 3.12) needs no new install step.
- `dashboard-codegen.yml` gains the signals fixture.

## 8. Effort by workstream

Estimates of files touched, based on the footprints of the py_optimize and calibration commits (14-20 files per
feature slice) and on what the prototypes needed.

| workstream | files | basis |
|---|---|---|
| Copy/history (one-off) | 95 | 36 package files + 59 test files, moved by subtree or copy |
| Packaging, dependencies, Python floor (gate option) | 6 | pyproject coverage/extra, test.yml, layer test, version gate, conftest skip, CHANGELOG (drop 3.9: 6; back-port: 14) |
| Façade, adapter, look-ahead guard | 6 | adapter + façade modules, exports, py_backtest guard, 2 tests |
| Overlap and naming reconciliation | 9 | yardstick/cointegration swaps, theme bridge, collision renames, metric-direction registry in 3 files, 2 parity tests |
| Ingest and data model | 4 | signals service, dataset registration, table-role picker, payload model |
| Backend routes, jobs, serialisation | 6 | route, serializer, main.py, route tests, payload contract, harness config |
| Frontend (both shells), charts, codegen | 15 | tab, charts, API client, types, 4 navigation files, 4 Spatial Hub files, codegen, 2 Vitest files |
| Tests, e2e, CI | 7 | Playwright spec, 2 fixtures, panel regeneration script, layer test, 2 workflow files |
| Deploy | 2 | Space Dockerfile (COPY + quoting), root Dockerfile note |

The frontend is the largest workstream; packaging and the Python floor are small. The version and pin work is not
on the critical path.

## 9. Risks, open questions and what would change this recommendation

- **R1 — look-ahead through py_backtest.** If fair values are ever taken from py_backtest predictions without the
  adapter's publication-date check, the signals inherit post-forecast data and every downstream verdict is biased.
  Mitigation: the adapter guard plus a py_backtest point-in-time mode, with a test on every forecast date.
- **R2 — silent drops in `align()`.** When fair values lack an M+0 row, the inner join silently discards the
  forward curve's M+0 rows, so no cohort completes and no warning is raised. Mitigation: the adapter always emits
  M+0 rows, and `align()` warns when one input has M+0 rows the other lacks.
- **R3 — small-sample signal verdicts.** With 24-36 monthly cohorts the assessment is "low" confidence, and the
  report's overall verdict changed from "moderate signal" (24 forecast dates) to "no signal" (36). Present verdicts
  with their sample size, and never as trade advice.
- **R4 — Python 3.9 users.** Gating leaves the module unavailable on 3.9. Mitigation: a clear import error, and a
  planned drop of 3.9 at the next minor release.
- **R5 — metric direction.** Until the direction registry lands, tuning and workflow-set ranking order signal
  metrics oppositely.
- **R6 — monthly-only delivery periods.** tidysignal supports monthly contracts only; quarterly, seasonal or
  balance-of-month products need new period parsing.
- **R7 — synthetic data only.** All checks used synthetic data, and real-data validation is still open in
  tidysignal's own TODO.

Open questions for the implementer:
- the final package name (`py_signals` recommended);
- whether to keep git history;
- whether to expose the SHAP divergence explanation on the Space (which adds shap to the image).

What would change this recommendation:
- vendoring stops being mechanical, for example a later tidysignal change that conflicts with py-tidymodels2's
  strict pytest configuration or layer rules;
- a point-in-time fair-value path cannot be guaranteed for the user's real data (publication dates unknown or not
  recorded);
- the Space cannot run the core calls without a forbidden or heavy package;
- py-tidymodels2 gains its own divergence and cohort analytics in the meantime, which removes the reason to absorb.

Any one of these would turn the recommendation into a conditional go or a no-go.
