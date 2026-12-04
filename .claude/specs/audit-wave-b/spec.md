# Spec: QS-Omega audit Wave B

Created: 2026-11-16
Status: APPROVED 2026-11-16 by Helwyr55. No implementation in this pull request.
Baseline: m-deane/py-tidymodels2 `91d2a323ec27e34142897c949857ae32819ed846` (origin/main, 2026-11-16).
Audit: QS-Omega × py-tidymodels2 adoption audit, run `20261031-131100`. Canvas: https://cursor.com/canvas/store-b08c1f83-70d1-4139-ba6a-f3e5d725a9f1/5b934593-d0ba-4fa4-904a-29faa8995fc0
Audit pins: py-tidymodels2 `52f98fc` (31 Oct 2026, #341, v1.1.0) and qs-omega `7350089cd82f9da3490eb61881c696f9ee5112c6` (main, 24 Oct 2026). Read-only. qs-omega has no runtime dependency on this repo.

## Problem

The 31 Oct 2026 audit left a Wave B of medium and documentation items. Wave A (the library blockers) has since landed: `step_cs_rank` (#344), combinatorial purged CV and `walk_forward_cv` (#342), rank-IC, and the strategy metrics Sharpe / Sortino / Calmar / deflated Sharpe / PBO. Main has also taken the parity sprint, the `py_optimize` sprints, Sprint M, and the textbook reference refresh (#571, #574, #576, #577).

Wave B was never started as its own change. Several of its targets now exist as APIs or as separate chapters. This spec audits each item against `91d2a323` and writes a check that fails until the missing teaching artifact exists.

A status of **covered** means the artifact named in the Wave B line exists. An API, a passing unit test, or a nearby chapter is **partial** when that artifact is still absent. Do not add an acceptance check for a covered item. A check that already passes on this baseline is not an acceptance criterion.

## Scope (in)

Documentation, notebooks, and quickstarts. Canonical textbook files and their `textbook-site/docs/` mirrors. The checks in this directory. Two API additions, both on Agent B: `Recipe.step_lead(..., group_by=)` forwarded to `StepLead`, and a new point-in-time step `step_detect_regime_causal`. Tests for the boost_tree fill comparison, the per-group lead, and the causal regime step.

## Scope (out)

- G13 portfolio and costs. G18 dashboard migration. Anything under `react-dashboard/`.
- Ask Omega. Any edit in the qs-omega repository.
- PyPI publish. Version tags.
- Enabling a new MCP tool, prompt, or resource. B11 is a design note over tools that already exist.
- Wave A items. They are not re-opened here.
- Implementation in this pull request. The checks below are red on purpose.

## How the checks run

```bash
python .claude/specs/audit-wave-b/ac_checks/run_all.py
```

Each script exits 1 and prints the missing artifact. The log from this baseline is `ac_falsification.txt` and is copied at the end of this file. Eleven of eleven scripts exited non-zero.

`tests/test_textbook/test_site_chapter_parity.py` requires every canonical chapter to be byte-identical to `textbook-site/docs/chapters/`. Every chapter edit below includes that copy. `tests/test_textbook/test_page_presence.py` requires every markdown file under `textbook-site/docs/` to appear once in `textbook-site/mkdocs.yml`, or to be excluded with a reason. Both textbook navs are explicit, and `mkdocs build --strict` warns on a page that is not in the nav. The two new quickstarts (`BOOST_TREE_FILL_SIDE_BY_SIDE.md` and `AUDIT_RESAMPLES.md`) are the only new pages, and both are listed in both navs. Agent C owns both nav files.

`textbook/scripts/run_doc_snippets.py` executes each ` ```python ` fence in a changed markdown file as its own process, with the repo root as the working directory and a 120 second timeout. Fences do not see each other. Notebooks are not executed by that script, so a claim that must run lives in the chapter or the quickstart, not only in an `.ipynb`.

`tests/test_textbook/test_chapter_signatures.py` binds `recipe.step_*` calls, and bare names imported from a `py_*` module, against the live signature. The B2 chapter fence calls `.step_lead(..., group_by=)`. That bind fails until `Recipe.step_lead` accepts `group_by`, which is the approved API change. Do not hide the call inside a `try` block. The signature test skips those.

## Coverage

### B1 G1 — optional recipe path versus pytimetk — partial — 3 checks

Already present:

- `step_oscillators`, `step_volatility`, `step_trend` and `step_risk` are recipe methods. `Recipe.step_oscillators` is `py_recipes/front_door/financial.py`. The step calls `pytimetk.finance.augment_rsi`, `augment_macd` and `augment_stochastic_oscillator` (`py_recipes/steps/financial_oscillators.py`).
- `pytimetk>=2.0.0` is a core dependency in `pyproject.toml`, so a fence may import it.
- Chapter 31, around the oscillator section (the paragraph that starts "The recipe steps for indicators"), says those steps use the window ending at the current row. It shows `.step_oscillators("date", "close", ...)`.
- Chapter 35, financial category (the paragraph that starts "The `financial` category has exactly five steps"), calls them thin wrappers over pytimetk and points back at chapter 31. It also records that chapter 31's column-name comments (`rsi_14`) disagree with the live names (`close_rsi_14`).
- ADR-004 in `docs/architecture/arc42-architecture.md` ("Leverage pytimetk Instead of Rebuilding") is the architecture decision to wrap pytimetk rather than rebuild it.
- `tests/test_recipes/test_gap_untested_steps.py::test_step_oscillators_adds_columns` checks that columns appear. It does not compare values to pytimetk.

Missing: a sentence that the recipe path is optional and that there is no forced swap, and a numeric parity notebook.

Proposed change, docs only:

- Add `## Optional pytimetk path` to `textbook/textbook/chapters/31-financial-time-series-analysis.md` and byte-copy the chapter to `textbook-site/docs/chapters/31-financial-time-series-analysis.md`.
- The section names `step_oscillators`, `step_volatility`, `step_trend`, `step_lag` and `pytimetk`, and contains the phrase `no forced swap`. It says a caller may keep calling pytimetk directly. The recipe steps are a second path for the same indicators inside a recipe, not a replacement.
- One ` ```python ` fence in that section calls `recipe().step_oscillators(...)` and `pytimetk.finance.augment_rsi` with the same `date_column`, `close_column`, `periods` and `reduce_memory=False` the step uses, and `np.allclose` on the finite overlap of the RSI column the step adds. Discover the column from the bake. Do not hard-code `rsi_14`.
- Add `textbook/textbook/notebooks/31-step-oscillators-pytimetk-parity.ipynb` with the same three strings: `step_oscillators`, `pytimetk`, `allclose`. The notebook is the longer walkthrough. The chapter fence is what the snippet runner executes.

Checks (`ac_checks/ac_b1_pytimetk.py`):

1. The heading exists and the section contains `no forced swap` plus the five names above.
2. One python fence in the section contains `step_oscillators`, `pytimetk` and `allclose`.
3. The notebook exists and contains those three strings. The site chapter matches the canonical file byte for byte.

Falsify by deleting the heading, or by dropping `allclose` from the fence.

### B2 G3 — panel forward target — partial — 3 checks

Already present:

- `StepLead` (`py_recipes/steps/timeseries_extended.py`) takes `group_by` and shifts inside the group. Its docstring warns that a lead uses future values.
- `Recipe.step_lead` (`py_recipes/front_door/timeseries.py`) accepts `columns`, `leads`, `prefix`, and the deprecated aliases `lags` and `periods`. It constructs `StepLead` without `group_by`. `rec.step_lead(..., group_by="store")` raises `TypeError`.
- Chapter 35, `step_lead()` Tier 2, quotes the leakage warning, says the step exists to build a target, and records the `TypeError`. It then says to build lead targets manually per group before stacking. That is a pitfall note. It is not a worked panel pattern.

Decision, approved: teach the panel pattern **and** forward `group_by` on `Recipe.step_lead`.

API:

- Add `group_by: Optional[Union[str, List[str]]] = None` to `Recipe.step_lead`, the same type `StepLead.group_by` already has.
- Pass it through: `StepLead(columns=columns, leads=resolved, prefix=prefix, group_by=group_by)`.
- Do not change `StepLead` unless `test_lead_does_not_cross_groups` shows the grouped shift is wrong. That file is Agent B's if a fix is required. No other agent edits it.

Docs:

- Add `## Panel forward target` to chapter 35 and byte-copy the site chapter.
- The section says the lead column is the outcome, that it is not a predictor, and that the trailing missing rows are dropped with `step_naomit` before the fit.
- One python fence constructs `StepLead(..., leads=..., group_by=...)`.
- Another python fence, or the same one, calls `.step_lead(..., group_by=...)` on a recipe. That call is what `test_chapter_signatures.py` binds. Keep it outside any `try`.
- The fence builds two groups and shows that the last row of each group is missing, and that the first row of the second group does not receive the next value from the first group.

Test `tests/test_recipes/test_step_lead_group_by.py`, function `test_lead_does_not_cross_groups`. It calls `recipe().step_lead(..., group_by=)` (the public method, not only the dataclass), leads by 1, and asserts the boundary above. On this baseline the call raises `TypeError`, so the test is red until the parameter is forwarded.

Checks (`ac_checks/ac_b2_panel_lead.py`):

1. The source of `Recipe.step_lead` has a `group_by` parameter and passes `group_by` into the `StepLead(...)` call.
2. `tests/test_recipes/test_step_lead_group_by.py` defines `test_lead_does_not_cross_groups` and mentions `step_lead`, `group_by` and `assert`.
3. The heading exists. The section names `StepLead`, `group_by`, `leads`, `outcome`, `step_naomit` and `predictor`. One fence contains `StepLead`, `group_by` and `leads`. One fence contains `.step_lead(` and `group_by`. The site chapter matches byte for byte.

Falsify by dropping `group_by` from the `StepLead(...)` call, or by deleting the per-group test.

### B3 G4 — boost_tree plus recipe fill, side by side — missing — 3 checks

Already present: `boost_tree` (`py_parsnip/models/boost_tree.py`) maps `trees` to `n_estimators`, `tree_depth` to `max_depth` and `learn_rate` to `learning_rate`. `Recipe.step_impute_median` is `py_recipes/front_door/imputation.py`. There is no `examples/` directory at the repo root. Example surfaces are `docs/examples/`, textbook notebooks and textbook quickstarts. No side-by-side of a recipe fill against `XGBRegressor` exists. Strategy Lab fills with `fillna(0)` before `XGBRegressor`. This item does not copy that fill. It puts an explicit recipe imputation outside the booster and compares the booster to `XGBRegressor` fit on the same baked matrix.

Proposed files:

- `tests/test_parsnip/test_boost_tree_recipe_fill.py`
- `textbook/textbook/quickstart/BOOST_TREE_FILL_SIDE_BY_SIDE.md`
- `textbook-site/docs/quickstart/BOOST_TREE_FILL_SIDE_BY_SIDE.md` (byte copy)
- One nav line in `textbook/mkdocs.yml` and the same line in `textbook-site/mkdocs.yml`: `quickstart/BOOST_TREE_FILL_SIDE_BY_SIDE.md`

The test builds a small frame with a numeric predictor that contains missing values. One path bakes `step_impute_median` and fits `xgboost.XGBRegressor`. The other fits `boost_tree(engine="xgboost")` through a workflow with the same recipe. The hyperparameters match (`trees` / `tree_depth` / `learn_rate`). Predictions on the baked rows satisfy `np.allclose` (or `pytest.approx`). The quickstart starts with the heading `# boost_tree fill side by side`, names `boost_tree`, `XGBRegressor`, `step_impute_median` and `fillna(0)`, and points at the test as the executed comparison. Do not fit a heavy grid inside a markdown fence. The pytest is the comparison.

Checks (`ac_checks/ac_b3_boost_fill.py`):

1. The test file exists and mentions `boost_tree`, `XGBRegressor`, `step_impute_median` and `allclose`.
2. The quickstart exists, starts with that heading, and mentions the three names plus `fillna(0)`. The site quickstart matches byte for byte.
3. Both `mkdocs.yml` files contain `quickstart/BOOST_TREE_FILL_SIDE_BY_SIDE.md`.

Falsify by deleting the test, or by removing `XGBRegressor` from the quickstart.

### B4 G8 — Gram-Schmidt or PCA-only — partial — 1 check

Already present: `step_pca`, plus `step_scaled_pca`, PLS, ICA and kernel PCA. Chapter 16 opens by saying `step_pca()` reduces correlated features to orthogonal components. There is no Gram-Schmidt or orthogonalizer step, and no sentence that says so.

Decision, approved: **docs only**. PCA writes orthogonal components. A Gram-Schmidt step would residualize the original columns in a chosen order, which is what QS-Omega's `Orthogonalizer` does. Nothing in this repo calls that API. The check stays the docs-only check. Do not add a step in this wave.

Proposed change under the recommendation:

- Add `## Gram-Schmidt` to `textbook/textbook/chapters/16-dimensionality-reduction.md` and byte-copy the site chapter.
- The section contains the sentence `Gram-Schmidt is not a recipe step` and names `step_pca` and `orthogonal`. It says PCA is the coverage for orthogonal features, and that column-order residualization is not provided.

Check (`ac_checks/ac_b4_gram_schmidt.py`): the heading exists, the sentence is present, and `step_pca` and `orthogonal` appear. The site chapter matches byte for byte.

Falsify by deleting the sentence `Gram-Schmidt is not a recipe step`.

### B5 G9 — regime labels and fit_nested — missing — 3 checks

Already present: `step_detect_regime` (`py_recipes/steps/step_regime.py`, front door `py_recipes/front_door/timeseries_transform.py`). `prep` drops missing values and fits ruptures `Binseg` (when `n_bkps` is set) or `Pelt` (otherwise) on the whole series passed in. Labels for early rows depend on later rows. Chapter 35, `step_detect_regime()` Tier 2, shows a level shift injected before `prep` and says "No pitfall found for this step specifically". There is no future-shock test and no `fit_nested` per-regime write-up. `Workflow.fit_nested` defaults `per_group_prep=True` and `min_group_size=30` (`py_workflows/nested_fit.py`). `StepDetectRegime` is exported from `py_recipes/steps/__init__.py`. The step is not in `_SUPERVISED_STEP_TYPE_NAMES`. Leave it out of that set. It does not use an outcome.

Decision, approved: **add a causal step**. Leave `step_detect_regime` as the full-sample detector. Do not make the full-sample step causal, and do not add an MCP tool for the new step.

Name and module:

| Piece | Location |
|---|---|
| Class | `StepDetectRegimeCausal` in `py_recipes/steps/step_regime_causal.py` |
| Public method | `Recipe.step_detect_regime_causal` on `RecipeStepsTimeseriesTransform` in `py_recipes/front_door/timeseries_transform.py` |
| Export | import and `__all__` entry in `py_recipes/steps/__init__.py`, next to `StepDetectRegime` |
| Test | `tests/test_recipes/test_step_regime_causal.py` |

The method takes the same arguments as `step_detect_regime`: `columns`, `model`, `n_bkps`, `penalty`, `min_size`, `prefix`, `date_column`. It constructs `StepDetectRegimeCausal` with those arguments. Output column names stay `f"{prefix}{column}"`, default prefix `regime_`. A recipe that runs both steps must pass a different `prefix` on one of them, or the columns collide.

Contract. Row order is the frame order. The step does not sort. The label at row `t` is computed from that column's values at positions `<= t` only.

Algorithm. Expanding window, one ruptures fit per row, not one fit on the whole series:

- Walk `t` from `min_size - 1` to the last row.
- Fit ruptures on `values[: t + 1]` only. Use `Binseg` when `n_bkps` is set, otherwise `Pelt` with `penalty`. Drop the terminal breakpoint ruptures always appends, the same way `StepDetectRegime.prep` does.
- The label written at `t` is the segment of the last point of that fit (`regime_1` when the window has no breakpoint, then `regime_2`, ...).
- Rows before the first window are labeled from that first window only. They still do not use any row after `t`.
- `prep` stores one label per training row. `bake` writes those labels. Rows past the training length extrapolate the last stored label.

That is O(n) ruptures fits. Tests stay at or under 80 rows. Do not substitute a full-sample fit plus a cache. Two separate `prep` calls must each be causal.

No-lookahead test, `test_appended_future_does_not_change_prefix_labels`. Build a prefix of 30 constant rows, then a second frame that appends 30 rows shifted up by a large constant. Call `step_detect_regime_causal(..., n_bkps=1, min_size=5, model="l2")` on each frame. Assert the baked labels on the prefix rows are equal. Assert at least one label after the prefix differs from the last prefix label, so a constant label does not pass. On this baseline the test cannot pass, because the method does not exist. `step_detect_regime` fails the prefix assertion. That is why it is the wrong step here.

Docs, `## Per-regime fit_nested` in chapter 35, byte-copied to the site. The section says:

- `step_detect_regime` is full-sample. A later level shift can relabel earlier rows. It is not the step to use before splitting.
- `step_detect_regime_causal` is point-in-time. Bake it on each series to attach the label. Then `fit_nested` on that label column with `per_group_prep=True`, so each regime's recipe sees only that regime's rows.
- Do not prep the causal step on a stacked panel and then split. `per_group_prep` does not repair labels that were computed on other groups' rows.
- Groups under `min_group_size` (default 30) are skipped.
- The section contains `fit_nested`, `per_group_prep`, `step_detect_regime_causal`, the full-sample name `step_detect_regime` as its own word, `min_group_size`, `point-in-time` and `full-sample`. It does not contain `not point-in-time`.

Checks (`ac_checks/ac_b5_regime.py`):

1. `py_recipes/steps/step_regime_causal.py` defines `class StepDetectRegimeCausal`. `Recipe.step_detect_regime_causal` constructs that class. `py_recipes/steps/__init__.py` exports it from `step_regime_causal`.
2. The test file defines `test_appended_future_does_not_change_prefix_labels` and mentions `step_detect_regime_causal`, `n_bkps` and `assert`.
3. The heading exists and the section contains the phrases above, including the full-sample step as its own word. The site chapter matches byte for byte.

Falsify by pointing the front door at `StepDetectRegime`, or by writing `not point-in-time` in the per-regime section.

### B6 G10 — selection cookbook — partial — 2 checks

Already present, as separate sections:

- `step_mrmr` is taught in chapter 35 (`step_mrmr()`: Minimum Redundancy Maximum Relevance). Signature: `outcome`, `n_features`, and optional relevance, redundancy, scheme and `ts_mode` (`py_recipes/front_door/selection_advanced.py`).
- `step_boruta` is the real name (`py_recipes/front_door/selection_importance.py`). `step_select_boruta` is not a method. Chapter 47's ladder names `step_boruta` and `step_select_fold_aware_importance`.
- `step_select_fold_aware_importance` takes `outcome`, `method` (`permutation`, `shap`, `f_regression`) and `guard` (`inner_cv` or `holdout`).
- `step_select_purged_background_shap` is a row in the chapter 47 table. The parameter is `embargo_rows`, not `embargo_periods`. `step_select_shap` is a different step.

Missing: one cookbook that chains the four real names.

Proposed change:

- Add `## Selection cookbook` to `textbook/textbook/chapters/47-feature-selection-playbook.md` and byte-copy the site chapter.
- One python fence constructs a recipe and calls all four methods. It does not call `prep` or `bake`, so Boruta and SHAP do not run. Use `embargo_rows`. Do not write `step_select_boruta` or `embargo_periods`.
- A fence that passes the signature test looks like this. Values may change. The four names and `embargo_rows` may not:

```python
import pandas as pd
from py_recipes import recipe

df = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x1": [0.1, 0.2, 0.3, 0.4], "x2": [1.0, 0.0, 1.0, 0.0]})
rec = (
    recipe(df, "y ~ .")
    .step_mrmr(outcome="y", n_features=1)
    .step_boruta(outcome="y", max_iter=1)
    .step_select_fold_aware_importance(outcome="y", method="permutation", guard="holdout")
    .step_select_purged_background_shap(outcome="y", embargo_rows=1, n_background=8)
)
```

- Add `textbook/textbook/notebooks/47-selection-cookbook.ipynb` containing the same four names. The notebook may fit. The chapter fence must not.

Checks (`ac_checks/ac_b6_cookbook.py`):

1. The heading exists, one python fence contains all four names, and the section does not contain `step_select_boruta` or `embargo_periods`.
2. The notebook exists and names all four. The site chapter matches byte for byte.

Falsify by dropping `step_mrmr` from the fence, or by writing `step_select_boruta`.

### B7 G11 — ensemble cookbook pointer — partial — 1 check

Already present: chapter 20 imports `WorkflowSet`, teaches `SimpleEnsemble`, and mentions `BlendedStack`. It names Chapter 70 in plain sentences ("Chapter 70 needs them", "Chapter 70 builds a stack from them"). Those are not markdown links. Chapter 70 teaches out-of-fold stacking. Chapter 11 teaches comparing models with resampling.

Proposed change: add `## Ensemble cookbook` to `textbook/textbook/chapters/20-ensembles-of-models.md` and byte-copy the site chapter. The section contains the path strings `70-stacking-out-of-fold.md` and `11-comparing-models-with-resampling.md` (relative links from the chapter file) and the names `BlendedStack`, `SimpleEnsemble` and `WorkflowSet`. One paragraph: compare candidates with a `WorkflowSet` and resampling (chapter 11), then stack the out-of-fold predictions with `BlendedStack` (chapter 70) or average them with `SimpleEnsemble`.

Check (`ac_checks/ac_b7_ensemble.py`): the heading exists and the section contains those five strings. The site chapter matches byte for byte.

Falsify by removing the chapter 70 link or the name `BlendedStack`.

### B8 G15 — TuneResults count as a trials ledger — missing — 1 check

Already present: `TuneResults.grid` is the parameter grid (`py_tune/tune.py`). Grid builders write a `.config` column (`config_001`, ...). `deflated_sharpe_from_returns(returns, n_trials)` is taught in chapter 92 for a count of strategies the caller tried. Nothing maps `len(results.grid)` or `results.grid[".config"].nunique()` onto `n_trials`. This repo does not write a trials-ledger file. The note is that mapping. It is not a port of qs-omega `trials_ledger.py`.

Proposed change: add `## TuneResults and the trials ledger` to `textbook/textbook/chapters/92-ranking-signals-and-scoring-strategies.md` and byte-copy the site chapter. The section contains `len(results.grid)`, `.config`, `nunique`, `n_trials`, `deflated_sharpe_from_returns`, and the sentence fragment `does not write a trials ledger`. State that `results.grid[".config"].nunique()` is the trial count to pass as `n_trials`, and that it equals `len(results.grid)` when each row is one config. A python fence is optional. If one is added, it must run alone and must not fit a model. `TuneResults` is a dataclass and accepts `grid=`.

Check (`ac_checks/ac_b8_trials.py`): the heading exists and the section contains those strings. The site chapter matches byte for byte.

Falsify by deleting `len(results.grid)` from the section.

### B9 G16 — audit_resamples cookbook — partial — 3 checks

Chapter 91 is already the long cookbook. `textbook/textbook/chapters/91-purged-and-combinatorial-cv.md` and its site byte copy build `combinatorial_purged_cv` and `walk_forward_cv` (`rebalance="monthly"`, `embargo`, `min_train`, `retrain_every`), run `audit_resamples(..., date_column="date", target_horizon=5)`, and show `insufficient_gap` when the purge or the embargo is shorter than the label horizon. Both mkdocs navs already list the chapter. A check that looked only for the chapter would pass on `91d2a323`, so this check does not look for it. Do not edit chapter 91. Sphinx `docs/user_guide/resampling.rst` stays as it is.

Decision, approved: add a quickstart twin. Agent C owns it, together with the nav files that B3 already owns.

Files:

- `textbook/textbook/quickstart/AUDIT_RESAMPLES.md`
- `textbook-site/docs/quickstart/AUDIT_RESAMPLES.md` (byte copy)
- One nav line in `textbook/mkdocs.yml` and the same line in `textbook-site/mkdocs.yml`: `quickstart/AUDIT_RESAMPLES.md`

The quickstart starts with `# audit_resamples cookbook`. It points at chapter 91 with the path `91-purged-and-combinatorial-cv.md` (from this file, `../chapters/91-purged-and-combinatorial-cv.md`). It names `audit_resamples`, `walk_forward_cv`, `combinatorial_purged_cv`, `target_horizon` and `insufficient_gap`. One self-contained python fence calls both splitters and `audit_resamples` on a tiny synthetic panel (an int `rebalance` keeps the panel short), with `embargo=0` and `target_horizon=5`, and asserts that a finding's `.code` is `insufficient_gap`. The fence does not fit a model. `run_doc_snippets.py` executes it. Adjust the panel length until that assertion holds. Keep the five names.

Checks (`ac_checks/ac_b9_audit_quickstart.py`):

1. The quickstart exists, starts with that heading, names the six strings above, and has one python fence containing `audit_resamples`, `walk_forward_cv`, `combinatorial_purged_cv` and `target_horizon`.
2. The site quickstart matches byte for byte.
3. Both `mkdocs.yml` files contain `quickstart/AUDIT_RESAMPLES.md`.

Falsify by removing `insufficient_gap` from the quickstart, or by dropping the nav line from `textbook-site/mkdocs.yml`.

### B10 G17 — cross-links — partial — 1 check

Already present: both indexes (`textbook/textbook/index.md` and `textbook-site/docs/index.md`) are tables of contents with relative links of the form `chapters/<file>.md`. The two indexes are not byte-identical, and the chapter parity test does not cover them. Individual chapters link forward in places (chapter 12 toward chapter 13, chapter 14 toward chapter 48, later chapters more densely). There is no single arc a reader can follow from recipes through resampling, tuning, workflow sets, ensembles, stacking and purged CV.

Proposed change: add `## Modelling arcs` to **both** index files. The section in each file contains these relative links:

- `chapters/08-feature-engineering-with-recipes.md`
- `chapters/10-resampling-for-evaluating-performance.md`
- `chapters/11-comparing-models-with-resampling.md`
- `chapters/12-model-tuning-and-overfitting.md`
- `chapters/20-ensembles-of-models.md`
- `chapters/70-stacking-out-of-fold.md`
- `chapters/91-purged-and-combinatorial-cv.md`

One short paragraph per link is enough. The hub is in the indexes so this item does not edit chapters owned by the other two agents.

Check (`ac_checks/ac_b10_arcs.py`): both indexes have the heading, and each section contains all seven links.

Falsify by removing the chapter 91 link from either index.

### B11 G14 — agentic stages 4 to 6 — partial — 1 check

Already present: chapter 48 is the map of agentic pieces. It records 112 tools across 20 modules and points at `plan_resamples`. Chapter 44 is the tool reference. `py_mcp/server.py` `_TOOL_MODULES` lists 20 modules: `metadata`, `data`, `modeling`, `recipes`, `tuning`, `evaluation`, `visualization`, `interpretation`, `advanced`, `governance`, `composition`, `workflowsets`, `sensitivity`, `search`, `optimize`, `planning`, `causal`, `lineage`, `signals`, `readers`. QS-Omega stages 4, 5 and 6 are the prompt files `4_plan`, `5_develop` and `6_test` under that repo's `main/agentic-workflow/prompts/`. Stage 5 is the develop / code-generation stage. No design note maps those three stages onto the tools this server already has, and nothing says the note itself registers no tool.

This item is docs only. It does not enable an agent, register a tool, or change qs-omega.

Proposed change: add `## Agentic stages 4 to 6` to `textbook/textbook/chapters/48-agentic-workflows.md` and byte-copy the site chapter. The section names `4_plan`, `5_develop`, `6_test`, `plan_resamples`, and the modules `py_mcp.tools.modeling`, `py_mcp.tools.recipes`, `py_mcp.tools.tuning`, `py_mcp.tools.evaluation` and `py_mcp.tools.planning`. It contains the sentences `does not register a new MCP tool` and `tools stay disabled`. Map stage 4 to `plan_resamples` and the planning tools, stage 5 to the modeling, recipes and tuning tools a developer would call by hand, and stage 6 to the evaluation tools. Do not add an `@mcp.tool`. Do not make the check depend on a live decorator count. The documented 112 and a checkout grep can disagree by one, and the count is not the artifact.

Check (`ac_checks/ac_b11_stages.py`): the heading exists and the section contains each of those strings. The site chapter matches byte for byte.

Falsify by deleting `does not register a new MCP tool`.

## Decisions

Helwyr55 approved these on 2026-11-16. The checks encode them. There is no remaining open decision.

| Item | Approved choice |
|---|---|
| B4 | Docs only. Chapter 16 says Gram-Schmidt is not a recipe step. No new step. |
| B5 | Add `step_detect_regime_causal`. `step_detect_regime` stays full-sample. |
| B2 | Teach the panel pattern, and forward `group_by` on `Recipe.step_lead`. |
| B9 | Keep chapter 91, and add the `AUDIT_RESAMPLES.md` quickstart twin. |

## Implementation waves

Three agents, disjoint files. Do not edit a file owned by another agent. Site chapter copies travel with the canonical chapter. The two new quickstarts and both nav files belong to Agent C.

### Agent A — B1, B4, B7

- `textbook/textbook/chapters/31-financial-time-series-analysis.md`
- `textbook-site/docs/chapters/31-financial-time-series-analysis.md`
- `textbook/textbook/notebooks/31-step-oscillators-pytimetk-parity.ipynb`
- `textbook/textbook/chapters/16-dimensionality-reduction.md`
- `textbook-site/docs/chapters/16-dimensionality-reduction.md`
- `textbook/textbook/chapters/20-ensembles-of-models.md`
- `textbook-site/docs/chapters/20-ensembles-of-models.md`

### Agent B — B2, B5, B6

- `py_recipes/front_door/timeseries.py`
- `tests/test_recipes/test_step_lead_group_by.py`
- `py_recipes/steps/step_regime_causal.py`
- `py_recipes/front_door/timeseries_transform.py`
- `py_recipes/steps/__init__.py`
- `tests/test_recipes/test_step_regime_causal.py`
- `textbook/textbook/chapters/35-recipe-steps-in-depth.md`
- `textbook-site/docs/chapters/35-recipe-steps-in-depth.md`
- `textbook/textbook/chapters/47-feature-selection-playbook.md`
- `textbook-site/docs/chapters/47-feature-selection-playbook.md`
- `textbook/textbook/notebooks/47-selection-cookbook.ipynb`

Chapter 35 is one file. B2 and B5 land in the same agent so the two new headings do not collide. `py_recipes/steps/timeseries_extended.py` stays untouched unless `test_lead_does_not_cross_groups` fails for a reason other than the missing parameter. If it needs a fix, only Agent B edits it. Do not add `StepDetectRegimeCausal` to `_SUPERVISED_STEP_TYPE_NAMES`.

### Agent C — B3, B8, B9, B10, B11

- `tests/test_parsnip/test_boost_tree_recipe_fill.py`
- `textbook/textbook/quickstart/BOOST_TREE_FILL_SIDE_BY_SIDE.md`
- `textbook-site/docs/quickstart/BOOST_TREE_FILL_SIDE_BY_SIDE.md`
- `textbook/textbook/quickstart/AUDIT_RESAMPLES.md`
- `textbook-site/docs/quickstart/AUDIT_RESAMPLES.md`
- `textbook/mkdocs.yml`
- `textbook-site/mkdocs.yml`
- `textbook/textbook/chapters/92-ranking-signals-and-scoring-strategies.md`
- `textbook-site/docs/chapters/92-ranking-signals-and-scoring-strategies.md`
- `textbook/textbook/index.md`
- `textbook-site/docs/index.md`
- `textbook/textbook/chapters/48-agentic-workflows.md`
- `textbook-site/docs/chapters/48-agentic-workflows.md`

Agents A and B do not touch either `mkdocs.yml`. Their chapters and the notebooks are already published or are not nav pages.

## TDD

This pull request is the red commit. `run_all.py` exits 1 on `91d2a323`, and the log is below.

Implementation commits keep these scripts unchanged. A script goes green because the artifact appeared, not because the script was weakened.

Order inside an implementation pull request:

1. The new pytest, where there is one. B2's per-group test is red until `Recipe.step_lead` forwards `group_by` (`TypeError` on this baseline). B5's no-lookahead test is red until `step_detect_regime_causal` exists. B3's test passes when the recipe-filled `boost_tree` agrees with `XGBRegressor` on the baked matrix, and fails when they disagree. Commit the test before the prose that cites it.
2. The chapter, quickstart, notebook and nav line.
3. Re-run `run_all.py`. The scripts for the items in that pull request exit 0. Scripts for items owned by another agent stay red until that agent lands.

Do not put the docs and the newly-green check in a history that never showed the check failing. This spec's log is that record.

## Verification for the implementation

Run this on the implementation branches. This spec pull request does not run it.

1. `python textbook/scripts/run_doc_snippets.py --changed origin/main` on every new or changed markdown fence. Empty change set exits 0. A fence that fails, times out, or does not parse fails the run.
2. `pytest tests/test_textbook/test_chapter_signatures.py tests/test_textbook/test_site_chapter_parity.py tests/test_textbook/test_page_presence.py`
3. `mkdocs build --strict` from `textbook/` and from `textbook-site/`, with zero warnings.
4. On Python 3.12 and on Python 3.10, the CLAUDE.md gate:
   - `black==26.10.1`, line length 100, on every `py_*` except `py_signals` (that package stays at line length 88) and on `tests/`.
   - `flake8 py_hardhat py_parsnip py_recipes py_workflows py_rsample py_yardstick py_tune py_workflowsets --select=E9,F63,F7,F82`
   - `mypy` on `py_hardhat` and `py_parsnip`. The baseline is 62 errors on 3.12 and 60 errors on 3.10. Do not re-measure the baseline. A new error fails the gate.
   - Full `pytest`, with no failure that does not already fail on `91d2a323`. Compare against a run of this baseline. A failure that already fails there is not a new failure.

The new B2, B3 and B5 tests are part of that pytest run. Agent B also runs flake8 on `py_recipes`, because that agent edits it. The mypy baseline stays 62/60 unless `py_hardhat` or `py_parsnip` changes. Docs-only agents still run the snippet, signature, parity, page-presence and mkdocs gates on the files they change.

## Falsification log

Recorded from `python .claude/specs/audit-wave-b/ac_checks/run_all.py` on `91d2a323` before any Wave B teaching file existed. The same text is `ac_falsification.txt`.

```
== .claude/specs/audit-wave-b/ac_checks/ac_b1_pytimetk.py exit 1 (FAIL)
chapter 31 has no '## Optional pytimetk path' section
missing textbook/textbook/notebooks/31-step-oscillators-pytimetk-parity.ipynb

== .claude/specs/audit-wave-b/ac_checks/ac_b2_panel_lead.py exit 1 (FAIL)
Recipe.step_lead does not accept group_by and forward it to StepLead
missing tests/test_recipes/test_step_lead_group_by.py
chapter 35 has no '## Panel forward target' section

== .claude/specs/audit-wave-b/ac_checks/ac_b3_boost_fill.py exit 1 (FAIL)
missing tests/test_parsnip/test_boost_tree_recipe_fill.py
missing textbook/textbook/quickstart/BOOST_TREE_FILL_SIDE_BY_SIDE.md
textbook/mkdocs.yml does not list the side-by-side quickstart
textbook-site/mkdocs.yml does not list the side-by-side quickstart

== .claude/specs/audit-wave-b/ac_checks/ac_b4_gram_schmidt.py exit 1 (FAIL)
chapter 16 has no '## Gram-Schmidt' section

== .claude/specs/audit-wave-b/ac_checks/ac_b5_regime.py exit 1 (FAIL)
missing class StepDetectRegimeCausal in py_recipes/steps/step_regime_causal.py
Recipe.step_detect_regime_causal does not construct StepDetectRegimeCausal
py_recipes/steps/__init__.py does not export StepDetectRegimeCausal
missing tests/test_recipes/test_step_regime_causal.py
chapter 35 has no '## Per-regime fit_nested' section

== .claude/specs/audit-wave-b/ac_checks/ac_b6_cookbook.py exit 1 (FAIL)
chapter 47 has no '## Selection cookbook' section
missing textbook/textbook/notebooks/47-selection-cookbook.ipynb

== .claude/specs/audit-wave-b/ac_checks/ac_b7_ensemble.py exit 1 (FAIL)
chapter 20 has no '## Ensemble cookbook' section

== .claude/specs/audit-wave-b/ac_checks/ac_b8_trials.py exit 1 (FAIL)
chapter 92 has no '## TuneResults and the trials ledger' section

== .claude/specs/audit-wave-b/ac_checks/ac_b9_audit_quickstart.py exit 1 (FAIL)
missing textbook/textbook/quickstart/AUDIT_RESAMPLES.md
missing textbook-site/docs/quickstart/AUDIT_RESAMPLES.md
textbook/mkdocs.yml does not list the audit quickstart
textbook-site/mkdocs.yml does not list the audit quickstart

== .claude/specs/audit-wave-b/ac_checks/ac_b10_arcs.py exit 1 (FAIL)
textbook/textbook/index.md has no '## Modelling arcs' section
textbook-site/docs/index.md has no '## Modelling arcs' section

== .claude/specs/audit-wave-b/ac_checks/ac_b11_stages.py exit 1 (FAIL)
chapter 48 has no '## Agentic stages 4 to 6' section

11 of 11 scripts exited non-zero.
```

## Open decisions

None. B4, B5, B2 and B9 were approved on 2026-11-16. The choices are in Decisions above.
