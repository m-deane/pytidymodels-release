# Visual Atlas

This page is the visual index for the Streamlit textbook (and the Vercel MkDocs
mirror, which reads the same `textbook/textbook/` tree). It is a **teaching**
atlas: composition rules, the Recipe → Workflow → Tune → Forecast story, and a
short credit list for the vault shots that inspired the layout.

For a **worked sample** of the restored DDODS course styling (token board,
callouts, Style A canonical whiteboard / Style B special-case infographics,
annotated code window) see
[DDODS style preview](style-preview/ddods-style-examples.md). Style A was
finalized as the textbook default on 2026-09-17. Those figures are examples
of applying the guide — not a full textbook restyle.

It is not a social-media playbook.

---

## The modeling story as a 7-beat sequence

Vault carousel prompts (outline-then-copy; Hook → Problem → Shift → System →
Proof) compress one idea per slide. The same beat structure is a good way to
*teach* a tidymodels fit — not to grow an Instagram account.

![The modeling story as a 7-beat teaching sequence: Hook, Problem, Shift, System, Tune, Forecast, Proof — Recipe then Workflow then Tune then Forecast](images/visual_pipeline_carousel.png)

Read it left to right:

1. **Hook** — the series (or the Ames table) will leak if you are careless.
2. **Problem** — prep belongs on train only (`Recipe.prep`, `mold`).
3. **Shift** — bind preprocessor and model in a `Workflow`.
4. **System** — recipe steps + `ModelSpec` + engine.
5. **Tune** — resample; do not peek at the holdout (`tune_grid`, `time_series_cv`).
6. **Forecast** — `forecast(horizon=…)` and conformal / Bayesian intervals.
7. **Proof** — `metric_set`, `rank_results`, `desirability`, `pareto`.

Chapters 8, 9, 20–24, 35, and 32 walk those beats in prose. This figure is the
map.

---

## Visual hierarchy (what we reused from the vault)

We kept four composition rules and threw away growth spam, bios, niche-pickers,
and DM funnels.

![Visual hierarchy used in this wave: one idea per figure, left-to-right sequence, color equals role, caption is the lesson](images/visual_hierarchy_rules.png)

| Rule | Vault pattern | Tidymodels teaching |
|------|---------------|---------------------|
| One idea per slide | Carousel outline, headlines under 10 words | One figure, one contract (`prep` ≠ `bake`) |
| Left → right | Thread-to-carousel sequence | Time, CV folds, pipeline stages |
| Color = role | Geometric B2B cards, no photorealism | Blue = spec, green = fit, orange = evaluate |
| Caption first | Screenshot-worthy slide copy | Alt text states the API fact |

---

## Layout inspiration from the vault (not product UI)

These four frames are **real vault shots**, filed so the composition idea is
auditable. They are not screenshots of py-tidymodels or of the React dashboard.

### Whitespace / one idea

![Layout inspiration from vault entry 2026-09-13-04 (learn-second-brain-setup): large type and whitespace. Teaching analog — one idea per slide, not a product splash.](images/vault/vault_whitespace_hero.jpg)

### Card hierarchy

![Layout inspiration from vault entry 2026-09-16-res-01 (lfsadigital/content-to-carousel): title, subtitle, metadata. Teaching analog — ModelSpec cards and extract_outputs tables.](images/vault/vault_card_hierarchy.jpg)

### Sequence → slides

![Layout inspiration from vault entry 2026-09-14-01 (twitter-thread-to-carousel): a linear thread becomes ordered slides. Teaching analog — a notebook narrative becomes chapter figures.](images/vault/vault_sequence_to_slides.jpg)

### Reusable unit

![Layout inspiration from vault entry 2026-09-16-res-02 (AdityaDutta02/carousel-skill): a skill as one composable card. Teaching analog — a Workflow is one object you fit, save, and reuse.](images/vault/vault_reusable_skill_card.jpg)

Full file-level credits live in [CHAPTER_ASSETS.md](CHAPTER_ASSETS.md).

---

## Where the new original figures live

| Beat | Figure | Chapter |
|------|--------|---------|
| Recipe | Prep / bake cycle | 8 |
| Workflow | Pipeline carousel | 7 |
| Stack / compare | Stacking flow | 20 |
| Reconcile | Four methods | 23 |
| Production | Lifecycle knobs | 32 |
| Interrogate | Nine sensitivity methods | 34 |
| Catalog | 12 recipe categories · 57 model specs | 35, 36 |
| Architecture | 8-layer stack | 37 |
| Boost / rank | Residuals + desirability / Pareto | 38 |
| Panel safety | Hampel / LOCF / interval scores | 39 |
| Special TS | Five “when to reach for” cards | 40 |
| Bayesian TS | DLM walk vs `update()` | 41 |
| Approve | Propose → approve → run | 42 |
| Hub session | Station map + first-session path | 30 §30.13 |
| Hub run | Data → Build → Run | 30 |
| Hybrid residuals | Stage-1 + remainder stack | 43 |
| MCP | 18-module / 102-tool map (regenerated 2026-10-28) | 44 |
| Trust | Quantile vs conformal decision | 45 |
| Select playbook | Cheap→expensive ladder + Hub templates | 47 |
| Agentic | Four loops + human gate | 48 |

Chapters 31, 33, 43, 50, 134, 157, 181 and 182 had **no** figures before Wave C. That was the likelihood
that moved the first posterior: add teaching diagrams there first, then refresh the
sparse middle chapters (20, 23, 32) and the foundation pipeline (7, 8).

---

## Visual upgrade — plots next to the remaining dense contracts

Wave C filled the zero-figure tail with architecture cards. The next gap was
different: early and middle chapters already had *some* images, but several
contracts were still taught only as tables, mermaid, or a wall of untitled
code. This wave adds original teaching plots (matplotlib) and Material
`title="…"` fences that Streamlit and MkDocs both render.

| Beat | Figure | Chapter |
|------|--------|---------|
| Pit of success | Leak vs Workflow | 1 |
| Spec | Frozen `ModelSpec` contract | 6 |
| Metrics | `metric_set` → `metric` / `value` | 9 |
| Tune | `tune()` placeholder flow | 12 |
| Grid | Regular lattice vs random draws | 13 |
| Screen | `WorkflowSet.from_cross` | 15 |
| Named subsets | `from_variants` vs `from_cross` | 15 |
| Encode | dummy / other / novel / integer | 17 |
| Encode (supervised) | target / WoE / quantile vs unsupervised | 17 |
| Genetic tune | Population → fitness → next generation | 14 |
| Classification | Mode → predict type → `f_meas` / `roc_auc` | 42 |
| Trust | Five conformal methods | 19 |
| Forecast | Dual-path PNG (mermaid twin) | 21 |
| Forecast ops | Anomaly / nowcast / direct multi-horizon | 21 |
| Panel | Skip vs pooled fallback | 24 |
| Track | MLflow flavor loop | 29 |
| Interrogate | PFI + tornado (plot, not just cards) | 34 |
| Selectors | Outcome-excluded default + univariate fallback | 35 |
| Catalog | Tabular vs raw-path TS | 36 |
| Rank | Relative min-max vs absolute desirability | 38 |
| Intervals | Winkler width + miss penalty | 39 |
| Sparse TS | Intermittent demand vs Croston level | 40 |
| DLM | Walking β vs one OLS snapshot | 41 |

Code framing: a fence may now read `` ```python title="Fit a workflow" ``.
MkDocs Material shows that string as the code-block title. Streamlit
`render_markdown` parses the same info string and puts it in the
code-window header next to the language tag.

Still no invented product UI. Spatial Hub remains the default Studio shell
when the dashboard is mentioned; VERNIER / Calibrated Bench stay retired.

### Sleek Style A (canonical, 2026-09-17)

Cool-gray hairlines (`#D0D5DD` / `#B0B8C0`), soft gray arrows (`#95A5A6`),
`#2C3E50` ink. Generated through the native API. See the
[DDODS style preview](style-preview/ddods-style-examples.md).

![Style A: recipe + model_spec bind into a workflow, then fit() runs the bundle.](images/style-a/sa_ch07_workflow_bundle.png)

![Style A: prep learns a leak-safe blueprint; bake applies those stats only.](images/style-a/sa_ch08_prep_bake.png)

![Style A: holdout vs CV vs nested — how many times the test set stays sealed.](images/style-a/sa_ch10_holdout_cv_nested.png)

![Style A: bagging fans out in parallel; boosting chains residuals.](images/style-a/sa_ch20_parallel_vs_sequential.png)

![Style A: frozen ModelSpec → engine → ModelFit. Never mutate a spec in place.](images/style-a/sa_ch06_modelspec.png)

![Style A: metric_set() returns metric / value — not .estimate.](images/style-a/sa_ch09_metric_set.png)

![Style A: mold/forge versus fit_raw — hasattr(engine, fit_raw) dispatches.](images/style-a/sa_ch21_dual_path.png)

![Style A: predict answers what will; causal_forest answers what if.](images/style-a/sa_ch26_predict_vs_cause.png)

![Style A: skip undersized groups, or opt into a leaky pooled recipe.](images/style-a/sa_ch24_skip_vs_pool.png)

### Representative upgrade figures

![Pit of success: the easy sklearn path scales on every row then splits; a Workflow splits first and bakes test through the training Blueprint.](images/ch01_pit_of_success.png)

![Same 25-point budget: grid_regular is a lattice; grid_random scatters draws across (log penalty, mixture).](images/ch13_grid_regular_vs_random.png)

![Relative rank_results never fails a domain gate; desirability() zeroes workflows that miss an absolute RMSE bound.](images/ch38_desirability_ramp.png)

![Walking β_t (dynamic_reg coef_trace, schematic) vs one linear_reg snapshot for the whole window.](images/ch41_coef_walk.png)

### Wave G3 — residual hybrids, MCP, quantile vs conformal

![Hybrid residual-correction stack: five purpose-built specs share ŷ = stage-1 + remainder.](images/ch43_residual_boost_stack.png)

![py_mcp tool map: 18 modules / 102 tools (regenerated 2026-10-28).](images/ch44_mcp_tool_map.png)

![Quantile vs conformal decision: wrap any point model, or fit a percentile model.](images/ch45_quantile_vs_conformal.png)

### Wave G2 — classification, genetic tune, supervised encoding

![Classification path: split, recipe, set_mode("classification"), type=class/prob, then metric_set(accuracy, f_meas, roc_auc).](images/ch46_classification_pipeline.png)

![tune_genetic: initialize a population, score CV fitness, select, crossover/mutate, stop on n_generations or no_improve.](images/ch14_genetic_tune_loop.png)

![Encoding comparison: unsupervised dummy/other/novel/integer vs supervised step_target_encode, step_woe, step_quantile_encode.](images/ch17_supervised_encoding.png)

---

## Wave G1 — operator gate and Hub first session

Chapter 88 covers approval gates (the `OperatorSession` figures below are retired; the code was removed). Chapter 82 §30.13 is the Hub first-session lesson (What-If, Monitoring, SQL ingest, Server EDA). Figures are original matplotlib / SVG — not product screenshots.

| Beat | Figure | Chapter |
|------|--------|---------|
| Search vs approve (retired figure) | `IterationState` vs `OperatorSession` | 42 |
| Gate (retired figure) | Propose → approve → run | 42 |
| Shell | Four Hub bands / 13 stations | 30 |
| Session | Data → EDA → Run → What-If → Monitor | 30 |

![Propose a draft, approve it, pass run_block_reason, then POST /api/workflow/run. llm_wrapper drafts and a missing approved id block.](images/ch42_propose_approve_run.png)

![Spatial Hub station map: Workflow, Explore, Models, Analyze — Forecast, What-If, Causal Studio, and Monitoring sit on Hub. Teaching diagram, not a product screenshot.](images/ch30_hub_station_map.png)

## Wave G4 — named variants and forecast ops

Chapter 24 now screens named `DatasetVariant` stacks via `WorkflowSet.from_variants`. Chapter 35 walks `detect_anomalies`, `predict_nowcast`, and direct multi-horizon helpers (library / MCP only).

| Beat | Figure | Chapter |
|------|--------|---------|
| Named subsets | `from_variants` vs `from_cross` | 15 |
| Forecast ops | Anomaly / nowcast / multi-horizon cards | 21 |

![from_cross enumerates formulas; from_variants names DatasetVariant stacks and crosses them with models.](images/ch15_from_variants_vs_cross.png)

## QuickStart guides — setup, Hub paths, common errors

Chapters now have contract plots. The **QuickStart** tree (`textbook/textbook/quickstart/`)
was still a wall of untitled fences. This wave adds original diagrams (same
palette) for the first-session path: install → five-line fit → Spatial Hub
stations / auth → diagnostics.

| Beat | Figure | Guide |
|------|--------|-------|
| Setup | venv → first model → Hub | Getting Started |
| Spec | `linear_reg()` → `fit` → `.pred` | Getting Started |
| Compose | ModelSpec / formula / Workflow / 3-DF | Getting Started |
| Pitfalls | Formula, mode, metric DF, `conf_int` | Getting Started |
| Shell | Hub `/` vs Classic | Studio + Hub walkthrough |
| Session | Data → Build → Run → un-dim | Studio + Hub walkthrough |
| Stations | 13 stations / four bands | Studio + Hub walkthrough |
| Auth | Loopback vs public bind | Studio + Hub walkthrough |
| Diagnose | Four smoke checks | Troubleshooting |
| Errors | Five neighborhoods | Troubleshooting |
| Recipes | Holdout scale vs `prep`/`bake` | Data preprocessing |
| CV | Rolling `initial=` / `assess=` | Resampling |
| Workflow | One preprocessor + model | Workflow reference |
| MCP | load → profile → fit | MCP server |
| Catalog | Tabular vs raw-path TS | Model reference |
| Nested | `fit_nested` vs `fit_global` | Model / forecast / panel |
| Recipes | Five families + selector policy | Recipe reference |
| Tune | Eight `py_tune` methods | Tuning reference |
| Screen | `from_cross` Cartesian | WorkflowSet reference |
| TS steps | lag → rolling → Fourier → `naomit` | TS recipe config |
| Forecast | `horizon=` + reconcile | Forecasting |
| Panel skip | skip vs pooled fallback | Panel guide |
| Iterate | shortlist + `state_path=` | Iterative search |
| GA | NSGA-II front | Genetic FS |
| Track | MLflow run loop | MLflow |
| Story | ModelStory pipeline | Storytelling |
| Hybrid | `lm_gam` two stages | LM-GAM |

![First Hub session: Data → Build → Run workflow → result stations un-dim. Teaching diagram, not a product screenshot.](images/quickstart/qs_first_session.png)

![Spatial Hub station map: Workflow, Explore, Models, Analyze — Forecast, Causal Studio, and Monitoring sit on Hub.](images/quickstart/qs_hub_stations.png)

![Eight py_tune methods on one grid — mark holes with tune().](images/quickstart/qs_tune_eight.png)

![WorkflowSet.from_cross: 3 formulas × 3 models = 9 workflows.](images/quickstart/qs_from_cross.png)

Root `quickstart/` twins point at the same PNGs
(`../textbook/textbook/images/quickstart/`). Tree-specific cross-links stay
tree-specific. Still no invented Studio chrome; VERNIER / Calibrated Bench
stay retired.
