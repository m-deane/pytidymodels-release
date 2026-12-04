# evo-notes-2026-11-w3 run ledger

Session base branch: `evo/evo-notes-2026-11-w3/base`, started at 075b7f3 (the wave-2 head, merged to `main` as #564).

Method note. This wave did not run the full method. Triage, the failing acceptance checks and the two proposals came from the workflow. The user then asked for single agents to lower token cost, so the workflow was stopped before plan evolution. Each cluster got one implementing agent and no competing plans, no judges and no independent refutation pass. Verification is the acceptance checks plus the test suites, run by the orchestrating session. §2 and §3 are short for that reason.

## §0 Status

| cluster | item | status |
|---|---|---|
| optimize | O1 | DONE |
| optimize | O2 | DONE |
| textbook | B1 | DONE |
| textbook | B2 | DONE |
| textbook | B3 | DONE |
| textbook | B4 | PROPOSED |
| studio | ST1 | PROPOSED |

Totals: 5 DONE, 2 PROPOSED.

## §1 Prior update summary

Wave-3 evidence only. A move is bounded by the strongest grade: STRONG any, MODERATE 0.30, WEAK 0.10. Priors start from their original values, as in the earlier waves.

| P<n> | prior | posterior | grade + evidence | disconfirming |
|---|---|---|---|---|
| P1 (components assume an ungrouped single-model payload) | 0.25 | 0.27 | WEAK, by analogy outside the dashboard: `OptimizeResult.augment()` assumed a finite top-line `predicted` and raised `All-NaN slice encountered` on every stacked nested and shared-budget result. | Only `py_optimize` was searched. None of K4, M4, M5, M6, R1, K8 was examined in this wave. |
| P2 (FC1 belongs in the backend) | 0.20 | 0.20 | No evidence in this wave. | None gathered. |
| P3 (shared layout primitives) | 0.35 | 0.35 | No evidence in this wave. | None gathered. |
| P4 (T1 hard-coded light template) | 0.30 | 0.30 | No evidence in this wave. | None gathered. |
| P5 (removals have dependents) | 0.40 | 0.43 | WEAK: tab ids are a typed union plus `DASHBOARD_TABS` in `navigationStore.ts`, repeated in `Sidebar.tsx`, so adding or removing a tab touches coupled places. | None of W1, K5, K6, M7, L2 was examined. `navigationStore.ts` has no persisted key. |
| P6 (F1 is a real defect) | 0.45 | 0.45 | No evidence in this wave. | None gathered. |
| P7 (removing the F3 cap causes hangs) | 0.40 | 0.40 | No evidence in this wave. | None gathered. |
| P8 (at least 3 items already fixed) | 0.17 | 0.20 | STRONG for partials only: O2's grammar existed (commit 017d00b), B1 had two earlier voice passes (77 of 105 chapters lint clean), and the py_sensitivity and py_optimize half of B2 was done by #489. | No item was wholly fixed: all six acceptance files failed on the unchanged tree (52 reframes, 13 chapters without a figure, 2 untaught exports, the `augment()` crash, the missing verbs). |

### New hypotheses (not folded into the priors above)

| cluster | hypothesis | prior |
|---|---|---|
| optimize | Dashboard and MCP optimise surfaces never call `augment()` on nested results, which is why the crash went unnoticed. | 0.25 |
| optimize | `BacktestResultsGrouped.tidy/glance` have similar untested grouped paths. | 0.15 |
| textbook | Most remaining textbook defects sit in chapters 95 to 105, written after the last voice and figure pass. Supported by the counts: 11 of 13 chapters without a figure and 26 of 52 reframes were there. | 0.25 |
| textbook | No test registers a new chapter on every surface. Chapter 105 was missing from `streamlit_docs/app.py` and `textbook/mkdocs.yml`; now added, still unguarded. | 0.25 |
| studio | `ModelDetailsTab.tsx` and `ModelComparisonTabNew.tsx` hold so many nested views that promoting two or three to tabs serves the note better than new features. | 0.20 |
| studio | The `/api/mlflow` router has no frontend caller. | 0.25 |

## §2 Surviving change sets - ranked by fitness

No fitness scores exist for this wave: there was one change set per cluster and no judging. Listed in the order built.

### optimize (O1, O2)

- df9d8c6: `augment()` marks one `.best` row per group on a stacked nested result and one on a shared-budget result.
- 01bca9f: `add_decision(name, bounds)` and `set_args(**kwargs)` on `OptSpec`; the spec copies the caller's dicts; number and constraint checks move to the verb call; a shared constraint with a desirability objective is refused where it was dropped.
- Checked: `tests/test_optimize/` 277 passed, 1 failed (`test_solver_cma.py::test_import_does_not_load_cma_and_the_registry_names_it`, in the baseline).
- Choices the checks did not dictate: `augment()` falls back to the nearest history row when none matches exactly; `set_args` refuses names owned by another verb; `set_engine` now rejects a bool `seed` and non-integer `max_evals` / `n_starts`, which tightens existing behaviour.
- Left open: a shared constraint combined with `new_data=` still routes to `optimize_shared` and ignores `new_data`. The Sphinx docs were not built.

### textbook (B1, B2, B3)

- a791823: 52 reframe sentences rewritten, 13 em dashes removed, 3 openers reworded, across 33 chapters.
- 2d3cb9c: chapter 76 names `SignalResultSet` and teaches `vintaged_forecast_from_backtest`.
- e457fe1: 15 figures for chapters 42, 49 and 95 to 105 (three in 99), from `textbook/scripts/generate_ch42_ch49_ch95_ch105_figures.py`, which runs each chapter's own code blocks. Chapter 105 registered in `streamlit_docs/app.py` and `textbook/mkdocs.yml`.
- Checked: `tests/test_textbook/` 140 passed.
- Left open: `mkdocs build --strict` not run (mkdocs is not installed). Chapter 97's figure plots the chapter's own arithmetic. Chapter 103's figure leaves out the PyMC model and chapter 104's leaves out MLflow, because neither package is installed. Chapter 105's figure shows values at HEAD while the printed block is from a pinned commit; the caption says so. A table cell in chapter 97 changed from a dash to "n/a" without confirming what the dash stood for. `CHAPTER_ASSETS.md`, `visual-atlas.md`, `index.md` and the quickstart guides were not voice-reviewed.
- Finding: a `VintagedForecast` built by `vintaged_forecast_from_backtest` has horizons M+1 to M+`assess` and no M+0 row, so `signal_ic` returns NaN with n=0. Chapter 76 shows this. Library code unchanged.

## §3 Culled candidates

None. Two optimize plans were started by the workflow and stopped before they returned; nothing was judged.

## §4 Calibration statement

No prior moved by more than 0.03 and five had no evidence, so this wave says little about calibration. P8 again failed to find a whole item already fixed, as in wave 2, although three items were partly done. The least-tested shipped change is the `set_args` routing in `py_optimize/grammar.py`: one agent wrote it against one set of checks, and no independent reviewer tried to break it.

## Open questions

- O2: one `set_args` verb, or separate verbs such as `set_group`, `set_fixed`, `set_horizon`?
- O2: should `opt_spec(baseline=..., new_data=...)` on the path route raise, as the desirability route does? It would break callers that pass both.
- O2: should a second `set_engine()` call keep the earlier seed, `max_evals` and `n_starts`?
- O1: should `tests/test_optimize/test_grammar.py` stop depending on scripts under `planning/20261110-py-optimize-ml/ac_checks`?
- B1: should the voice pass also cover `visual-atlas.md`, `index.md`, `CHAPTER_ASSETS.md` and the quickstart guides?
- B1: is every sentence-final ", not Y." a tell, including technical contrasts in notes and table cells, or only those the linter flags?
- B2: is one figure per chapter the floor? Does chapter 42, a retired-API page, need one?
- B3: which py_signals chapters did the note mean?
- B4: which artefact is "the py-tidymodels whiteboard", and what is wrong with it?
- ST1: which candidate tabs are wanted (Backtest, Ensembles, Explain, Optimise, Experiments, Causal), and should promoted panels leave their current home?

## Proposal paths

- `/home/user/py-tidymodels2/.claude_plans/evo-notes-2026-11-w3/proposals/studio.md` (ST1)
- `/home/user/py-tidymodels2/.claude_plans/evo-notes-2026-11-w3/proposals/textbook.md` (B4)
