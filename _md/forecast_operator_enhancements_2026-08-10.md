# Possible Enhancements — py-tidymodels

**Derived from:** the "8-Week Forecast Engineer Bootcamp + Operator System" checkout-video transcript, cross-referenced against `_md/forecast_operator_gap_bayesian_2026-08-10.md` and `_md/forecast_operator_gap_deterministic_2026-08-10.md` (121-row ledger: `.claude_plans/forecast_operator_gap_deterministic_2026-08-10/ledger.json`). Both independent passes (hypothesis-driven and enumeration-driven) converged on the same priority order — that convergence is itself the confidence signal behind this list.

Each item below is scoped to what the *transcript itself* motivates — i.e. this is not a general py-tidymodels wishlist, it's "what would make py-tidymodels look and feel like the production system this video demos." Tier reflects the reports' `Strategic` (no existing home, real new capability) / `High-value-cheap` (pieces exist, needs wiring) / `Ergonomic` (capability exists, discoverability/polish gap) classification.

---

## 1. New capability (Strategic)

### 1.1 Business-metric / $-decision translation layer — **highest priority**
The single most memorable moment in the whole demo (01:25:09–01:26:11): forecast → planned inventory/staffing → unit price/cost/stockout inputs → "$2.87 million of upside... the forecast now becomes an operating plan." **Zero counterpart anywhere across all 19 py-tidymodels packages** — actively searched (`py_recipes`, `py_story`'s `feature_units` — confirmed cosmetic labeling only, react-dashboard whatif tooling) and confirmed absent, not just undiscovered.
- **Sketch:** a small new module or `py_recipes` post-prediction step family (e.g. `step_business_metric`) accepting a user function `f(prediction_frame, **cost_params) -> business_metrics_df`, that (a) attaches to `WorkflowFit.forecast()`/`conformal_predict()` output, (b) propagates the prediction *interval* through `f` into a business-metric *range* (not just a point estimate — closes the separate dim-14 "uncertainty→KPI" gap in the same stroke), and (c) feeds `py_story.generate_executive_summary()` for a dollar-denominated narrative.
- **Why first:** most demo-time was spent here; closes 6 GAP rows across 3 dimensions (1/14/15) with one feature; has literally no partial infrastructure today unlike every other gap on this list.

### 1.2 Production-orchestration reference pattern (not a new dependency)
Zero Prefect/Airflow/APScheduler/celery/cron hits anywhere in the repo (`grep -ril` across `py_*/` and the dashboard backend). The demo names Prefect explicitly (00:34:46) and, tellingly, the presenter's own on-camera admission (01:28:13) is that fully autonomous/scheduled operation is **"still currently building right now... I don't even have a demo for it"** — this is a symmetric gap, not a competitive loss, which lowers urgency without lowering engineering value.
- **Sketch:** do **not** build/bundle a DAG engine — py-tidymodels is correctly scoped as a library, not a platform. Ship a documented `docs/`/`examples/` reference recipe: `py_mlflow` + `py_workflows`/`py_workflowsets` + a user-supplied Prefect/APScheduler/cron wrapper, with `py_mlflow/monitoring.py`'s alert list wired to an actual delivery channel (email/Slack/webhook) as the worked example.
- Closes the "runtime spec" claims (01:19:43, 01:20:37, 01:39:31) and dim 9's residual automation gap simultaneously — all three cite the *same* missing runtime loop, not three separate gaps.

### 1.3 Interactive exception-triage / review workflow
The demo's "exception explorer" (00:38:15) flags high-error entities and offers to route them to a different model. py-tidymodels has the *data* (`get_group_residuals()`, react-dashboard's worst-N-groups filter, `py_mlflow/monitoring.py`'s alert list, `py_backtest`'s `detect_performance_degradation()`) but no *actionable worklist* (triaged/resolved/assigned state).
- **Sketch:** a react-dashboard panel + small backend table, not new statistical capability.
- Lower urgency than 1.1/1.2 despite Strategic tier — the transcript's own framing ("90% of forecasting systems... don't have this feedback loop," 01:38:09) concedes it's rare even among competitors.

### 1.4 Online-updating / retraining-policy scope decision
`ModelFit.update()`/`WorkflowFit.update()` genuinely works — but for exactly 4 of ~67 engines (all PyMC/Bayesian), confirmed by reading the dispatcher's own `NotImplementedError` guard. No retraining *policy* layer (schedule- or alert-triggered) exists for any engine.
- **Two honest paths, pick one deliberately:** (a) document `.update()` as intentionally Bayesian-only, not a general online-learning mechanism (zero code, cheap, honest); (b) if broader online updating is a real roadmap item, scope it as new research — a `ModelFit.partial_fit()` protocol with per-engine opt-in (e.g. warm-start XGBoost), mirroring how `.update()` already opts in per-engine.
- Recommend (a) now, (b) only if there's independent product demand — this is the one item on the list that's a scoping decision, not a build.

---

## 2. Assembly / wiring (High-value, cheap — the pieces already exist)

These all share one root pattern: **individually real, well-engineered primitives that aren't pre-wired into the one-call convenience the demo shows.**

### 2.1 Wire `py_mlflow` logging into `WorkflowSet.fit_resamples()`
Demo (01:21:21): one call fits all models *and* logs every artifact/metric. Today, `fit_resamples()` fits everything in one call, but MLflow logging (`py_mlflow.register_model`) is a fully separate, manual per-model call (`grep -n mlflow py_workflowsets/*.py` → 0 hits inside the fitting path).

### 2.2 Single "load everything" convenience function
Demo (01:23:11): `load_bundle()` returns model + actualization data + metrics + dataset spec together. Today each piece (`py_mlflow.flavor.load_model`, registry lookups, blueprint metadata) requires a separate call.

### 2.3 Deliver `py_mlflow/monitoring.py`'s alerts somewhere
`detect_data_drift()`/`create_monitoring_dashboard_data()` (read in full, 529 lines) already produce a real, typed `alerts` list from a genuine KS-test — but it's just a Python list returned to whoever called it. No email/Slack/webhook delivery path exists. (Overlaps with 1.2's reference pattern — this is the specific missing leaf.)

### 2.4 Declarative "workflow/runtime spec" object
Demo (01:19:43, 01:20:37): one object bundles experiment + MLflow logging config + artifact-publish target + backtest choice + packaging spec + runtime (prediction/alerting/retraining) config. Every ingredient exists separately in py-tidymodels (`py_mlflow`, `py_backtest`, `py_workflows`); nothing unifies them into one declarative container.

### 2.5 Fix `py_mcp`'s stateful-tool crash against real MCP clients — **cheap, do soon**
Found late in verification, not in the original taxonomy: `py_mcp`'s tools assume `ctx.app_state`, which doesn't exist on the installed `fastmcp` 3.4.6's `Context` (only `.lifespan_context`/`.get_state()` do). `pyproject.toml` pins only `fastmcp>=0.4.0` with no upper bound; `tests/test_mcp/conftest.py`'s mock sets `.app_state` manually, hiding the break from CI. Net effect: an estimated 50+ of the 82 tools (anything needing `load_dataset` first) likely crash against a real MCP client today — only the stateless catalog tools were confirmed robust. This directly undermines the report's single strongest "undersold strength" finding (py_mcp beats the competitor's unbuilt MCP server) — worth fixing precisely *because* it's the thing you'd want to show off.

### 2.6 Model-promotion gating helper
Demo (01:19:01): a named threshold "gating metric" promotes a model out of a candidate group. `rank_results()` already returns everything needed; add `rank_results(...).promote(metric="rmse", threshold=...)` or similar as a thin wrapper. `tune_race_anova`/`tune_race_win_loss` already do something more statistically sophisticated but don't present as a simple named gate.

---

## 3. Recipe & pipeline introspection (Ergonomic — one utility closes many rows)

The demo previews everything before running it; py-tidymodels requires actually running `Recipe.prep()`+`bake()` to see a step's effect. This single missing capability class explains 9 of the ledger's Ergonomic-tier GAP rows in dimension 2 alone.

### 3.1 `Recipe.describe_step()` / `Recipe.preview(data, n=5)`
Per-step and per-pipeline dry-run: required/produced columns, before/after column diff, missingness introduced (%), a "warmup period" visualization for lag features — all without baking real data. **Single cheapest fix in the ledger relative to GAP-row count closed** (closes CLAIM-032/040/042/046/048/049 in one implementation).

### 3.2 `trace_pipeline()` / `plot_trace()`
Cumulative, step-by-step visualization of a recipe's effect on the dataset as each step completes (demo: 01:13:42).

### 3.3 Lag-coverage plot
`plot_lag_coverage()`-style visualization across all lagged features (demo: 01:14:41) — no counterpart in `py_visualize`'s current function list.

### 3.4 Event/holiday auto-overlay in EDA plots
Demo (00:54:10) auto-marks event/holiday columns from a declared dataset spec. Ties to §3.6 below (py-tidymodels has no first-class "event column" role distinct from an ordinary predictor).

---

## 4. Catalog & workflow ergonomics (Ergonomic)

### 4.1 Per-model default/paired recipe + curated "starter model set" bundles
Demo: every catalog model ships a paired default feature-engineering recipe; curated bundles like "naive, seasonal-naive-7, ETS, XGBoost" exist as one-line presets. Neither exists in py-tidymodels' core library today (react-dashboard's curated TS templates are a partial, UI-only, 7-of-164-step analogue).

### 4.2 SQL/DuckDB ingestion connector
Demo (00:50:34) trains directly off `SELECT * FROM ... JOIN ...`. Today `mold()`/`Recipe.prep()` only accept an in-memory `pandas.DataFrame` — one line of user glue (`pandas.read_sql`/`duckdb.query(...).df()`) closes this, but it's not shipped.

### 4.3 Dataset snapshot/versioning for lineage
Demo (01:33:24): point-in-time dataset snapshots for reproducibility. `py_backtest`'s "vintage" concept is a false friend here — it serves CV, not lineage record-keeping. No dataset-level immutable snapshot mechanism exists.

### 4.4 "Apply at inference = False" graceful degradation
Demo (01:10:06): a covariate missing at prediction time doesn't crash the pipeline, it degrades gracefully. `forge()` currently expects the same schema seen at `mold()` time — this one touches the blueprint/forge contract itself, not just a new recipe step, so it's the one Ergonomic-adjacent item that's really Strategic-scoped underneath.

### 4.5 Rank-by-business-consequence / %-improvement-over-baseline
Demo (00:37:06, 01:35:32): reports auto-surface "% improvement over baseline" and let model selection be driven by business outcome, not just lowest error. `rank_results()`/`desirability()` already support weighted multi-metric ranking — this needs a computed-column convenience, not new capability, and folds naturally into 1.1's business-metric layer once that exists.

### 4.6 CV-window visualization for `py_rsample`'s own splitters
`plot_vintage_cv_folds()` already exists and is genuinely good — but only for `VintageCV`. The splitters most users reach for first (`time_series_cv()`, `vfold_cv()`) have no visualization at all. Small: expose the same plotting logic against `RSplit` objects directly.

### 4.7 `metric_set()` bundling object
Demo (01:18:30): a reusable object bundling multiple metrics with one flagged primary. Today a metric name string is passed to `rank_results()` each time rather than declared once. Lowest-priority item on this list — narrow impact.

---

## 5. Documentation / discoverability (surfacing what already exists)

Not code changes, but genuinely load-bearing given how much of this list turned out to already exist once someone actually searched — several of the report's strongest findings are things py-tidymodels already does *better* than the demoed system but that aren't obviously marketed:

- **`py_mcp`'s 81 working, agent-callable tools** — vs. the competitor's own admittedly-unbuilt, un-locatable-on-camera MCP server. (Fix §2.5 first, then this is a strong story to tell.)
- **`py_mlflow/monitoring.py`'s real KS-test drift detection** — more statistically rigorous than the demo's own threshold-only exception flagging.
- **`py_reconcile`'s 4-method hierarchical reconciliation** and **`py_stacks.BlendedStack`'s elastic-net optimal-weight ensembling** — both directly answer capabilities the presenter himself flagged as *not* demoed (01:16:10).
- **Model/recipe/tuning breadth** — 57 models vs. their 27–50, 164 recipe steps vs. their 45, 8 named tuning strategies (including genetic algorithms and simulated annealing) vs. their one word "optimization."
- **Multi-objective Pareto/desirability search, the full Bayesian/PyMC stack, `dynamic_reg`, causal inference, and the named feature-selection taxonomy (VIF/Boruta/RFE/HSIC-Lasso/knockoffs)** — none of these were mentioned anywhere in over two hours of pitch content, and none have any counterpart in the demoed system at all.
- **A disclosed, reproduced leak-safety limitation** (`per_group_prep` below `min_group_size`) — this kind of engineering transparency has no counterpart in the pitch's marketing register and is worth being proud of, not just fixing quietly.

---

## 6. Explicitly not recommended

- **A pandas→Polars rewrite.** The demoed system runs entirely on Polars; py-tidymodels runs entirely on pandas. This is a genuine architectural difference (confirmed: `grep -rl 'import polars' py_*/*.py` → 0 files, `import pandas` → 73 files), not a missing feature — a stack-wide rewrite across 8 layers / 19 packages with real tradeoffs on both sides. Appropriate only as a deliberate, separately-scoped major-version decision, not a response to this analysis.
- **A named "middle-out" reconciliation method.** `py_reconcile` has `BottomUp`/`TopDown` but not the demo's specific "middle-out" — however `MinTrace`/`OptimalCombination` (GLS-based, statistically optimal) is arguably a superset capability under more rigorous terminology that the demo never mentions either. A documentation note suffices; don't implement a heuristic method py-tidymodels' existing method already generalizes.
- **A general-purpose DAG orchestration engine bundled into the library.** See §1.2 — the reference-pattern approach preserves py-tidymodels' scope as a library, not a platform.

---

## Priority order (suggested)

1. §1.1 Business-metric translation layer — biggest gap, zero existing infrastructure, most demo-time
2. §2.5 Fix `py_mcp`'s `fastmcp.Context` crash — cheap, protects the strongest existing differentiator
3. §1.2 Orchestration reference pattern (docs/example, not a new dependency)
4. §3.1 Recipe dry-run introspection — cheapest fix per GAP-row closed
5. §1.3 Exception-triage workflow
6. §2.1–2.4, §4.1–4.7 — opportunistic, bundle into whichever of 1–5 touches the same code path
7. §1.4 — a scoping decision, not a build; resolve with documentation now, revisit (b) only on demand

Full evidence (transcript timestamp + code citation) for every item above is in `.claude_plans/forecast_operator_gap_deterministic_2026-08-10/ledger.json`.
