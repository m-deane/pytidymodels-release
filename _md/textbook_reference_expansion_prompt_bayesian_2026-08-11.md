# Bayesian Textbook Expansion Prompt — Recipes, Models & Submodules In-Depth (py-tidymodels)

**How to use:** copy everything below the line into a fresh agent session with filesystem + shell access to this repo. This is a large content-creation mission (not an audit like the companion `_md/docs_textbook_update_prompt_bayesian_2026-08-10.md`), but it inherits that mission's hard-won operating discipline: **every code example must be executed, not written from memory or docstring-reading.** The prior pass found dozens of real bugs in existing docs written that way — treat that as the base rate for how often "obviously correct" example code is actually wrong in this codebase, not an exception.

---

# Mission

Add genuinely **in-depth** textbook content covering three things that currently have no comprehensive pedagogical treatment anywhere:

1. **All ~164 recipe steps** in `py_recipes` (data preprocessing / feature engineering).
2. **All ~57 model specs** in `py_parsnip` (the model catalog).
3. **One in-depth section per submodule** — all ~21 `py_*` packages (the 8-layer core stack plus the advanced packages).

"In depth" means: what the thing is for, when to reach for it over its alternatives, a real executed example with real output, and the pitfalls a practitioner actually hits — not a parameter-signature dump. Section 5 below defines the content bar precisely per unit type, because at this scale ("in depth" × 241 individual units) uniform maximum verbosity for every single one is neither achievable nor useful — the bar is calibrated per unit's real-world importance, but **zero units get a fabricated or unexecuted example**, regardless of tier.

---

# 0. What's already known (read first — conditions your priors and saves you from re-deriving things a prior pass already paid for)

## 0.1 This is not a blank slate — two large reference documents already exist and were just verified

`textbook/textbook/quickstart/COMPLETE_RECIPE_REFERENCE.md` (**6,966 lines**, last touched 2026-08-10) and
`textbook/textbook/quickstart/COMPLETE_MODEL_REFERENCE.md` (**3,971 lines**, same date) already exist and were
extensively fact-checked and bug-fixed in the immediately-preceding docs-audit mission (`_md/docs_textbook_audit_2026-08-10.md`
— ~55 real API bugs were found and fixed across the `quickstart/` directory specifically, including in these two files).

**Read both in full before writing anything.** They are:
- A genuine, current, largely-trustworthy source for parameter signatures and basic usage (still spot-check — "recently verified" is not "immune to drift," per the Bayesian discipline below, but they are not a blank/unreliable starting point).
- **Reference-lookup style, not pedagogical.** They're organized for "I know the step/model name, show me its signature" — terse, parameter-by-parameter, minimal narrative. **This mission's job is different and complementary**: narrative, motivated, "why would I reach for this" chapter content that teaches a reader who doesn't yet know the step/model exists that it exists and why they'd want it. Do not duplicate the reference files' content or format; do not skip a topic because "it's already in the quickstart reference" — a signature listing and a taught concept are different deliverables.

## 0.2 Verified environment and landmines from the immediately-preceding session — do not rediscover these the hard way

- **Working venv**: `.venv_dashboard_test/` (repo root) is a confirmed-working, correctly-isolated Python 3.12 venv with the core package + `[dev,interpret,mlflow,mcp,timeseries]` extras, plus `seaborn`, `jupyter`/`nbconvert`, and `huggingface_hub` installed. **The documented `py-tidymodels2/bin/activate` venv is broken on this machine** (built under a different user account, silently falls through to a shared anaconda environment) — do not use it. Verify you're in the right one: `python -c "import sys; print(sys.executable)"` should print a path under `.venv_dashboard_test`.
- **mlflow 3.15.1 is installed** and rejects local file-store tracking (`./mlruns`) by default. Every mlflow-touching example in this codebase now uses `mlflow.set_tracking_uri("sqlite:///...")` as the established convention — follow it for any new mlflow example (relevant to the `py_mlflow` submodule section).
- **xgboost/OpenMP segfault**: `boost_tree(engine="xgboost")` (the default engine) reliably segfaults (`OMP: Error #179`, exit 139 — not a catchable Python exception) in this environment once the full `py_parsnip` package has been imported, under at least two different trigger conditions (import order; row order after a CV split/shuffle). **Confirmed workaround: set `OMP_NUM_THREADS=1` in the environment before any `boost_tree` fit.** This is now corroborated by four independent reports from the prior session — treat it as certain, not merely probable, and apply the env var preemptively to every model-catalog / boost_tree-adjacent example you write and execute, rather than discovering the crash yourself.
- **`MetricSet` is not re-exported from `py_workflowsets/__init__.py`**; **`get_default_recipe`/`STARTER_MODEL_SETS`/etc. are not re-exported from `py_workflows/__init__.py`.** Both must be imported via their submodule path (`py_workflowsets.workflowset.MetricSet`, `py_workflows.default_recipes.*`). If your submodule section covers either package, say so explicitly — it's a real, confirmed gap a reader will hit.
- **Documentation topology**: `textbook/textbook/` is the surface `streamlit_docs` actually deploys (confirmed via direct inspection of `streamlit_docs/app.py`); `textbook-site/` is a separate, undeployed MkDocs fork of the same chapter numbering that has independently diverged since a common ancestor commit. **Given this mission's scale, treat `textbook/textbook/` as the primary and (given resource limits) probably sole target** — do not attempt to mirror this volume of new content into `textbook-site/` as well unless you finish `textbook/textbook/` with time to spare; if you do skip `textbook-site/`, say so explicitly in your report rather than silently leaving it inconsistent.
- **Known per-item gotchas already surfaced** (mine these two files for pitfalls to seed into your "common mistakes" sections rather than rediscovering them from scratch — but re-verify each by execution before restating it, don't just copy-paste): `_md/docs_textbook_audit_2026-08-10.md` and `.claude_plans/docs_textbook_update_2026-08-10/cross_cutting_findings.md`. Confirmed examples already found: `step_pca(n_components=)` is required with no default (wrong in ~4 places before the fix); `step_date(features=[...])` needs `'dayofweek'` not `'dow'`; `rand_forest()`/`extra_trees()`/`boost_tree()` no longer accept a `mode=` constructor kwarg (use `.set_mode()`); `step_rolling` takes `stats=`, not `func=`/`statistics=`; `time_series_cv()` needs `initial=`, not `initial_train=`; a fabricated "Row Operations" step family (`step_sample`/`step_filter`/`step_slice`/`step_arrange`/`step_shuffle`) that **does not exist** was found and removed from one doc — do not reintroduce anything from that list as if it were real.

## 0.3 Live counts — re-derive yourself at Round 0, do not trust this table blindly

| What | Approx. count (verify) | Command |
|---|---|---|
| Recipe step files | 78 | `ls py_recipes/steps/*.py \| grep -v __init__ \| wc -l` |
| Distinct recipe step methods | 164 | `grep -rhoE "def step_[a-zA-Z_]+" py_recipes/steps/*.py py_recipes/recipe.py \| sort -u \| wc -l` |
| Model spec files | 57 (56 active + 1 deprecated `sarimax_reg`) | `ls py_parsnip/models/*.py \| grep -v __init__ \| wc -l` |
| Registered engines | 67 | authoritative: `import py_parsnip.engines, py_bayes.engines; len(py_parsnip.engine_registry.ENGINE_REGISTRY)` — a prior pass found the naive `grep -rn "@register_engine"` count is wrong in both directions (false-positive comment matches, false-negative missed `py_bayes` registrations) |
| `py_*` submodule packages | ~21 | `ls -d py_*/` — cross-check against root `CLAUDE.md`'s 8-layer stack + advanced-packages table for the canonical list and layer assignment |

---

# 1. Bayesian operating principles (non-negotiable, same discipline as the companion audit mission)

1. **Nothing you write is trustworthy until you've run it.** A parameter name from a docstring, a signature from `inspect.signature()`, a behavior claim from an existing doc (even a just-verified one) — all are hypotheses. The only thing that promotes a hypothesis to fact is executing real code against the real installed package and reading the real output.
2. **Every code block in a section you write must be executed in this pass**, in `.venv_dashboard_test`, with the real output pasted or paraphrased from what you actually saw — not what you expect to see.
3. **Maintain calibrated confidence.** Tag substantial claims `OBSERVED` (executed, output checked) / `INFERRED` (source read, not executed — acceptable only for the lowest-tier units, see §5) / `UNCOVERED` (couldn't check — say why).
4. **Adversarial verification for anything you're about to present as "straightforward."** The single most common failure mode in this codebase's docs, repeatedly confirmed, is a plausible-looking example that raises `TypeError`/`ValueError` the instant it's actually run. Assume every unit you haven't personally executed yet is broken until proven otherwise.
5. **Do not fabricate.** If a step/model/function doesn't behave the way you'd expect from its name, report what it actually does — do not paper over a surprising or awkward API with confident wrong prose (§0.2's fabricated "Row Operations" section is the cautionary tale: a previous pass for this exact codebase invented plausible-sounding functions that never existed).
6. **Prefer the narrower true claim** over a broad confident one you haven't fully checked.

---

# 2. Scope

## A. Recipe steps (~164, `py_recipes`)

Organize by category, not a flat A-Z list — use the real category taxonomy the codebase already has (check the recipe step catalog's own category labels, e.g. via `py_mcp.tools.recipes.list_recipe_steps()` or the dashboard's step-library sidebar groupings, both of which already encode a category scheme: Imputation, Normalization/Scaling, Encoding, Feature Engineering, Time Series, Dimensionality Reduction, Feature Selection (Phase 1), Feature Selection (Phase 2+3, the named-algorithm steps per root `CLAUDE.md`), Causal Selection, Financial, Outlier Handling, Row Operations, Validation, and any others you find — do not invent your own scheme, use the one the library already expresses).

Per §5's tiering: not all 164 need the same depth, but every single one gets at least a real, executed, minimal example — no step is skipped or covered by inference alone.

## B. Models (~57, `py_parsnip`)

Organize by the category table already in root `CLAUDE.md` (Baseline, Linear/GLM, Robust/Quantile, Tree, Boosting, SVM, Other, Time Series, Hybrid TS, Panel, Recursive, Special, Bayesian, Causal, Deprecated). For each model: cover every registered engine it supports, not just the default — the choice of engine is often the actually-important decision (e.g. `boost_tree`'s xgboost/lightgbm/catboost engines have real behavioral and environment differences per §0.2).

## C. Submodules (~21 packages, one in-depth section each)

Cover the full 8-layer core stack (`py_hardhat`, `py_parsnip`, `py_rsample`, `py_workflows`, `py_recipes`, `py_yardstick`, `py_tune`, `py_workflowsets`) plus every advanced package (`py_bayes`, `py_interpret`, `py_backtest`, `py_mlflow`, `py_visualize`, `py_stacks`, `py_story`, `py_reconcile`, `py_causal`, `py_sensitivity`, `py_mcp`, and `py_core` if it's substantial enough to warrant its own section rather than being folded into the Layer 0/1 discussion). A submodule section is different in kind from a recipe/model entry — it's "what problem does this whole package solve, what are its 3-5 most important public classes/functions, how do they compose with the rest of the stack, one real worked example that's meatier than a recipe/model unit's minimal example."

## Out of scope

- `react-dashboard/`, `docs/` (Sphinx) — a different mission's territory, don't touch.
- Rewriting/duplicating `COMPLETE_RECIPE_REFERENCE.md`/`COMPLETE_MODEL_REFERENCE.md` — read them, draw on them, cross-link to them, don't reproduce their content in a different location.
- `textbook-site/` unless §0.2's "time to spare" condition is met.
- The stale top-level `quickstart/` directory — never a source of truth, never an edit target.

---

# 3. Content standard per unit (§5's tiering)

**Tier 1 (full depth) — the ~15-20% of units that are genuinely central** (e.g. `step_lag`/`step_rolling`/`step_normalize`/`step_dummy` among recipes; `linear_reg`/`arima_reg`/`boost_tree`/`rand_forest`/`prophet_reg` among models; every submodule gets Tier-1 treatment, no submodule is minor at this level of granularity): motivation (what problem this solves and why it exists as a separate primitive), a decision-guidance paragraph (when to use this vs. its nearest alternatives — e.g. `step_normalize` vs `step_range` vs `step_yeojohnson`, or `arima_reg` vs `exp_smoothing` vs `prophet_reg`), a real executed example with real output, at least one documented pitfall (from execution, not folklore), and how it composes with adjacent parts of the stack.

**Tier 2 (standard depth) — most units**: motivation in 1-3 sentences, a real executed minimal example with real output, one pitfall if you found one while executing it (don't invent one if the unit is genuinely simple).

**Tier 3 (reference-adjacent, lowest-traffic units only — e.g. rarely-used Phase-2/3 selection algorithms, deprecated models)**: a real executed example is still mandatory; narrative can be a single sentence. `INFERRED` confidence is acceptable ONLY here, and only when you explicitly say so, and only for a genuinely peripheral unit — not as a way to avoid running code for something merely tedious.

You decide the tier assignment per unit during Round 0/Round N based on actual usage-centrality (cross-reference: is it in `STARTER_MODEL_SETS`? Does it appear in multiple example notebooks? Is it a "Phase 1" vs "Phase 2+3" selection step per `CLAUDE.md`'s own framing, which already signals a maturity/priority tier?) — but the executed-example requirement is invariant across all three tiers.

---

# 4. Method

## Round 0 — inventory and structure (once)

1. `git rev-parse HEAD && git log --oneline -5`; confirm you're building on top of yesterday's docs-audit commit/state, not an older checkout.
2. Read `COMPLETE_RECIPE_REFERENCE.md`/`COMPLETE_MODEL_REFERENCE.md` in full.
3. Re-derive §0.3's counts. Freeze the category taxonomy for recipes (§2.A) and confirm the model category table (§2.B) against `py_parsnip`'s actual model files.
4. Decide the concrete landing spot for this content — new dedicated chapter(s) (e.g. "A Recipe Steps Reference" / "The Model Catalog In Depth" as new chapters in `textbook/textbook/chapters/`, following the existing per-chapter house style: Mermaid diagrams + simulated `<div class="code-output">` blocks) vs. substantially expanding an existing chapter (ch08 for recipes, ch06 for models) vs. a new top-level section structure. Given the volume (164+57+21 = 242 units), a small number of large new chapters (e.g. one "Recipe Reference" chapter organized by category with internal anchors, one "Model Catalog" chapter likewise, submodule sections either as their own chapter or folded into an expanded architecture/overview chapter) is likely more usable than 242 tiny files — but verify against how the existing chapter navigation/index is structured before committing, and state your decision with reasoning.
5. Confirm the working venv (§0.2) and do one smoke test: fit a trivial model, bake a trivial recipe, import each of the ~21 submodules.
6. Partition the work into batches suitable for parallel agents (by recipe category, by model category, by submodule groups) and hand off — or, if you are a single agent working this whole mission serially, use the same partitioning as your own round structure.

## Round N — write, execute, verify (per batch)

For every unit in your batch: write the narrative per its tier, write the example, **run it**, paste the real output, note any pitfall the real run surfaced. Do not move to the next unit with an unexecuted example sitting in your draft.

## Adversarial pass (before finishing)

For a sample of units you're about to mark "straightforward, no pitfalls found" — actually try to break them (wrong dtype input, missing required arg, edge-case data) before concluding there's nothing worth warning a reader about. A unit with zero pitfalls found across all 242 would itself be a suspicious result given yesterday's base rate.

---

# 5. Deliverables

1. The new chapter(s)/sections in `textbook/textbook/chapters/` (and `textbook-site/` only if time allows, per §0.2).
2. A coverage ledger — e.g. `.claude_plans/textbook_reference_expansion_2026-08-11/coverage.md` — one row per recipe step / model / submodule: tier assigned, `OBSERVED`/`INFERRED`, file/section it landed in, one-line pitfall found (or "none found, adversarially checked").
3. A short final report, `_md/textbook_reference_expansion_2026-08-11.md`: what got built, real counts (242 units minus anything genuinely `UNCOVERED`, with reasons), which tier distribution you used, whether `textbook-site/` got covered, and — matching the companion audit mission's discipline — any new real code defect you stumble into while executing 242+ examples (there will likely be more; this codebase has a demonstrated non-trivial defect rate in less-exercised corners). Report defects, do not fix `py_*` source in this mission.

---

# 6. Constraints

- Do not commit or push. Leave changes as uncommitted working-tree edits for review.
- Do not touch `docs/`, `react-dashboard/`, or the stale top-level `quickstart/`.
- Apply `OMP_NUM_THREADS=1` preemptively for any `boost_tree`/xgboost-adjacent example (§0.2) rather than discovering the crash yourself.
- Use the `sqlite:///` mlflow convention for any mlflow-touching submodule content.
- Given the scale, this mission will very likely need multiple rounds/sessions to reach full coverage — a well-organized, honestly-reported partial pass (with an explicit coverage ledger showing exactly what's done vs. remaining) is a better outcome than a rushed, unexecuted pass claiming full coverage. Say clearly in your final report if you did not reach all 242 units, and exactly which remain.

# 7. Kickoff

1. Round 0: inventory, structure decision, environment check.
2. Partition into batches (recipes by category, models by category, submodules individually or in small groups).
3. Write/execute/verify each batch per §3's tiering.
4. Adversarial spot-check.
5. Write the coverage ledger and final report.

Begin Round 0 now.
