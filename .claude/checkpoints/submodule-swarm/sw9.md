# SW9 ledger: small safe consolidation refactors

Workstream SW9. Branch `submodule-swarm/sw9-consolidation-refactors`. Base is `origin/main` at `d6aab9cb0`. SW8 report commit is `0e27b2386` (#620). Wave A package PRs #613, #615, #616, #617, #618 are ancestors. Interpret (#621) and skills (#622) landed after the report.

Credences, evidence grades, fitness and generations live only in this file. The applied note, the textbook-impact note, the PR body and the tests do not use them.

Numbers are a working heuristic, not calibrated probabilities. The word next to a credence is confidence in plain language (low / medium / high).

Switch values: local validation only; a human merges; evidence is graded for and against each prior; each library commit stays under about 300 lines; no package merge; no public name removed.

## §0 Status

Phase 0 was written to this file before any `py_*` source was opened. Phases 1 and 2 were committed in `d6d95aa46` before the library edit `1c0a29b8f`. Phase 4 ran after that edit. One consolidation landed: `clean_numeric_frame`. The other SW8 items are written up as left in place.

Ownership list, written before the first edit. These are the only paths this PR may touch:

- `py_core/numeric_clean.py` (new shared home for the one copied cleaner)
- `py_core/__init__.py` (docstring only; the helper is not added to `__all__`)
- `py_interpret/shap_engine.py` (private wrapper)
- `py_story/analysis/relationships.py` (private wrapper)
- `tests/test_architecture/test_consolidation_characterisation.py` (extend; do not loosen)
- `docs/reviews/2026-12-submodule-consolidation-report.md` (JSON fence only; the pin compares it to a fresh script run)
- `docs/reviews/2026-12-submodule-consolidation-applied.md` (new)
- `docs/reviews/2026-12-submodule-swarm/sw9-textbook-impact.md` (new)
- `.claude/checkpoints/submodule-swarm/sw9.md` (this file)

`py_core` is the home because both callers may import Layer 0, and an import of `py_core` is invisible to the nine-package edge list in `scripts/analysis/submodule_overlap.py` (`NINE` does not include it). Putting the body in `py_interpret` or `py_story` would add a package edge. `py_story -> py_interpret` would close `py_interpret -> py_sensitivity -> py_visualize -> py_story`. `py_parsnip.utils` is also outside that list, and importing any name from that package runs `py_parsnip/utils/__init__.py`.

## §1 Prior update summary

| # | Prior | Prior credence | Posterior | Evidence | Disconfirming observation |
|---|---|---|---|---|---|
| P1 | Redirecting `py_backtest`'s `apply_theme` import to `py_visualize.themes` is safe if SW2 has not already done it | 0.60 (medium) | **0.22** | **Moderate.** `py_backtest/visualizations/backtest_plots.py` `_apply_plot_theme` already imports `py_visualize.themes.apply_theme` and returns it. A search for `def apply_theme` under `py_backtest` found none. #618 is an ancestor of this base. | The function was not executed in this phase (pandas was not installed yet), so "safe" is unread as a runtime result. The action itself is already done, which is why the posterior is on "a further redirect is still needed," not on the hex colors. |
| P2 | Breaking the package-level import cycle (`py_story` <-> `py_visualize`) needs only a lazy import or a moved helper | 0.50 (medium) | **0.36** | **Strong** on the cycle shape. An AST walk of the nine packages found one import-time cycle: `py_story -> py_visualize -> py_story`. The visualize side is the two `py_story` imports at module level in `model_comparison_cb.py` (lines 16 and 17, inside `try`). `HAS_STORY` / `ModelStory` / `plot_single_relationship` occur 10 times in that file. | `test_import_time_cycle_is_still_at_module_level` asserts those two modules stay on the module body. A lazy import would fail that test. The test is not to be loosened. A helper would still delete the module-level imports the pin names. |
| P3 | Anything beyond the five top items costs more review effort than it saves | 0.65 (medium) | **0.78** | **Strong.** Same-name functions of at least 12 lines, cross-package, best `difflib` ratio: still only `clean_value` (1.0, nested) and `_clean_numeric_data` (0.9987, 61 and 61). The other SW8 pairs are disagreements the characterisation tests pin. | The callback file has three more `clean_value` defs (lines 3785, 4065, 5152) at ratios 0.602, 0.492 and 0.506 against the nested original. They are real copies and they are not the same function, so "only one pair" is slightly too clean. |
| P4 | The shared-protocol idea (typing only) is worth documenting and not worth implementing | 0.60 (medium) | **0.72** | **Moderate.** `OptimizeResult` defines `tidy`, `glance`, `augment`, `path_table`, `to_dict`. `SensitivityResult` defines `to_frames` and `plot`. `BacktestResults` defines `tidy` and `glance`. `ModelStory` defines `plot_importance` and `plot_relationships`. No `to_frame` on those four. | Searched those methods only. Did not instantiate the objects. A protocol with one shared method name does not exist to implement. |
| P5 | A compatibility re-export has to keep object identity, because the characterisation tests treat `is` as the contract | 0.25 (low) | **0.55** | **Moderate.** `test_apply_theme_import_paths_and_colors` asserts `story_apply_theme is theme_apply_theme` and the dash function `is not` that object, plus `__module__` for both. The cleaner test asserts `__module__` of each method. The fact-sheet test asserts `__module__` too. | The tests were read and not run in this phase. Identity is required for `apply_theme` and for `__module__` of the cleaners. Equivalence of frames is a separate assert (`assert_frame_equal`), so a wrapper may be a different object if the module string stays. |
| P6 | A shared helper that both `py_story` and `py_interpret` call has to live in a layer both are already allowed to import, or the architecture tests fail | 0.20 (low) | **0.70** | **Strong** on the cycle graph (the AST walk above). **Moderate** on the architecture rules: `test_core_has_no_cross_package_dependencies` forbids `py_core` from importing any other `py_*`, and the layer-order test does not list `py_story` or `py_interpret`, so either may import `py_core`. | `py_parsnip` is also outside the nine-package edge list, so it is a second legal home. It loses because `py_parsnip/utils/__init__.py` imports the time-series helpers on any import from that package. |

Moves:

- P1: 0.60 -> 0.22. Moderate. The redirect is already the body of `_apply_plot_theme`. Not executed.
- P2: 0.50 -> 0.36. Strong cycle, moderate on "a helper would be enough," blocked by the pin.
- P3: 0.65 -> 0.78. Strong pair table. The callback copies are the disconfirm, and they are not safe to fold in.
- P4: 0.60 -> 0.72. Moderate method lists. Report text was weak and was not the mover.
- P5: 0.25 -> 0.55. Moderate reading of the asserts. Capped until the tests run.
- P6: 0.20 -> 0.70. Strong graph, moderate rule reading. Parsnip is the alternative that was rejected.

Not a confirming pass. P1 and P2 fell. The brief's "redirect backtest" and "break the cycle" were the two actions that do not survive contact with the tree and the pins.

Line counts versus the SW8 fence (Python lines, this tree): `py_backtest` 7298 -> 7506, `py_interpret` 4286 -> 4496, `py_skills_ai` 465 -> 869, `py_story` 16648 -> 16874, `py_visualize` 33789 -> 33808, `model_comparison_cb.py` 7038 -> 7005. `git diff --stat 0e27b2386..HEAD` touches `py_interpret` and `py_skills_ai` only. The other deltas were already in the report commit's tree, so the fence was stale at merge. The cleaner bodies themselves are unchanged since `0e27b2386` (extracted with `ast` and compared).

The only textual difference between the two `_clean_numeric_data` methods is the first line: interpret has no `self` (it is a `staticmethod` one line above the `def`), story has `self`. `unified_diff` of the method source is that one line. Nested `clean_value` is byte-equal.

## §2 Surviving change set — ranked by fitness

`fitness = 1.2*F1 + 1.2*F2 + 1.0*F3 + 0.8*F4 - 2*blast - 1*gap + 1.5*realised`

Axes 0 to 5. Blast, gap and realised risk 0 to 5.

### Gen 0 seeds

Eighteen seeds. Claim, primary axis, seed family.

1. C01 Do the backtest `apply_theme` redirect. F3. Prior.
2. C02 Lazy-import the two story names in the dash callback. F2. Prior.
3. C03 Add a shared result `Protocol`. F3. Prior.
4. C04 One body for `_clean_numeric_data`, private wrappers left in place. F3. Contract.
5. C05 Point story's XGBoost rename at `sanitize_feature_names`. F1. Lineage (#621 already did this on the interpret path).
6. C06 One vintage predicate. F2. Prior.
7. C07 Move both vintage functions into one module and re-export them. F3. Lineage (SW8's "later shared module").
8. C08 Point dash `apply_theme` at `py_visualize.themes.apply_theme`. F3. Prior.
9. C09 Add the other PDP grid as a keyword on the interpret helper. F1. Contract.
10. C10 Merge the two fact-sheet modules. F3. Absence.
11. C11 Leave the two dashboards apart. F3. Prior, deliberate omission.
12. C12 Send the three callback `clean_value` copies through the shared cleaner. F3. Absence.
13. C13 Delete the dead `try/except ImportError` in `themes.apply_theme`. F2. Lineage (SW8 called it out and set it aside).
14. C14 Extend `test_no_circular_imports` to the nine packages. F2. Contract.
15. C15 Fold `py_signals/visualization` into `py_visualize`. F3. Prior.
16. C16 Route signals `TreeExplainer` through `build_tree_explainer`. F1. Lineage.
17. C17 Regenerate the report fence so the pin matches this tree. F1. Contract (the fence is already stale).
18. C18 Leave the two SHAP explainers apart. F3. Absence, deliberate omission.

Gen 0 fitness:

| id | F1 | F2 | F3 | F4 | blast | gap | realised | fitness |
|---|---|---|---|---|---|---|---|---|
| C15 | 1 | 1 | 2 | 0 | 5 | 1 | 0 | 1.2+1.2+2+0 -10 -1 = **-6.6** |
| C03 | 1 | 1 | 2 | 1 | 4 | 1 | 0 | 1.2+1.2+2+0.8 -8 -1 = **-3.8** |
| C10 | 1 | 1 | 2 | 0 | 4 | 1 | 2 | 1.2+1.2+2+0 -8 -1 +3 = **-1.6** |
| C12 | 2 | 2 | 3 | 1 | 4 | 1 | 1 | 2.4+2.4+3+0.8 -8 -1 +1.5 = **1.1** |
| C16 | 2 | 2 | 2 | 1 | 3 | 2 | 1 | 2.4+2.4+2+0.8 -6 -2 +1.5 = **1.1** |
| C07 | 3 | 2 | 2 | 1 | 4 | 1 | 1 | 3.6+2.4+2+0.8 -8 -1 +1.5 = **1.3** |
| C13 | 3 | 2 | 1 | 0 | 3 | 1 | 1 | 3.6+2.4+1+0 -6 -1 +1.5 = **1.5** |
| C06 | 1 | 1 | 3 | 1 | 5 | 1 | 5 | 1.2+1.2+3+0.8 -10 -1 +7.5 = **2.7** |
| C08 | 1 | 1 | 3 | 1 | 5 | 1 | 5 | 1.2+1.2+3+0.8 -10 -1 +7.5 = **2.7** |
| C14 | 2 | 4 | 1 | 1 | 4 | 1 | 3 | 2.4+4.8+1+0.8 -8 -1 +4.5 = **4.5** |
| C09 | 2 | 2 | 2 | 1 | 4 | 1 | 4 | 2.4+2.4+2+0.8 -8 -1 +6 = **4.6** |
| C02 | 3 | 4 | 2 | 1 | 5 | 1 | 3 | 3.6+4.8+2+0.8 -10 -1 +4.5 = **4.7** |
| C05 | 2 | 2 | 3 | 2 | 4 | 1 | 3 | 2.4+2.4+3+1.6 -8 -1 +4.5 = **4.9** |
| C01 | 4 | 2 | 1 | 0 | 1 | 1 | 0 | 4.8+2.4+1+0 -2 -1 = **5.2** |
| C18 | 3 | 2 | 3 | 0 | 1 | 2 | 1 | 3.6+2.4+3+0 -2 -2 +1.5 = **6.5** |
| C11 | 3 | 2 | 4 | 0 | 1 | 1 | 1 | 3.6+2.4+4+0 -2 -1 +1.5 = **8.5** |
| C04 | 4 | 3 | 5 | 1 | 2 | 1 | 2 | 4.8+3.6+5+0.8 -4 -1 +3 = **12.2** |
| C17 | 5 | 3 | 2 | 1 | 1 | 1 | 4 | 6+3.6+2+0.8 -2 -1 +6 = **15.4** |

Median of 18 is the average of the 9th and 10th when sorted, (2.7+4.5)/2 = **3.6**. Cull strictly below 3.6. Best F1 is C17 (kept). Best F2 is C02 (kept). Best F3 is C04 (kept). Best F4 is C05 (kept). C11 stays as an F3 omission above the median. C18 stays above the median and is the second omission.

Culled at gen 0: C15, C03, C10, C12, C16, C07, C13, C06, C08.

### Gen 1 mutations

| id | mutation | F1 | F2 | F3 | F4 | blast | gap | realised | fitness |
|---|---|---|---|---|---|---|---|---|---|
| C01a | No edit. Record that `_apply_plot_theme` is already the redirect | 5 | 2 | 2 | 0 | 1 | 1 | 0 | 6+2.4+2+0 -2 -1 = **7.4** |
| C18a | No edit. Explainers stay split; shap was not run | 4 | 2 | 3 | 0 | 1 | 2 | 1 | 4.8+2.4+3+0 -2 -2 +1.5 = **7.7** |
| C11a | No edit. Dashboards stay split. Line counts remeasured | 4 | 2 | 4 | 0 | 1 | 1 | 1 | 4.8+2.4+4+0 -2 -1 +1.5 = **9.7** |
| C14a | Do not edit `test_dependencies.py`. The pin names `py_workflowsets` as the last entry | 4 | 3 | 1 | 0 | 1 | 0 | 2 | 4.8+3.6+1+0 -2 +3 = **10.4** |
| C02a | Do not move the imports. The pin requires them at module level | 5 | 3 | 2 | 0 | 1 | 0 | 3 | 6+3.6+2+0 -2 +4.5 = **14.1** |
| C04a | Body in `py_core.numeric_clean.clean_numeric_frame`. Both private methods warn and delegate. Call sites inside the two classes call the shared function so a normal fit does not warn. `__module__` stays | 5 | 4 | 5 | 1 | 2 | 1 | 2 | 6+4.8+5+0.8 -4 -1 +3 = **14.6** |
| C05a | Do not port the rename. The pin requires `grp_T.mid age_` and `grp_T_mid_age_` | 5 | 3 | 2 | 0 | 1 | 1 | 4 | 6+3.6+2+0 -2 -1 +6 = **14.6** |
| C09a | Do not touch either PDP helper. `py_sensitivity` is outside this PR. The grids stay pinned | 5 | 4 | 1 | 0 | 1 | 1 | 4 | 6+4.8+1+0 -2 -1 +6 = **14.8** |
| C17a | Regenerate the fence after the cleaner edit, so loc drift and the new wrapper sources are one quote | 5 | 3 | 3 | 1 | 1 | 1 | 4 | 6+3.6+3+0.8 -2 -1 +6 = **16.4** |

Sorted: 7.4, 7.7, 9.7, 10.4, 14.1, 14.6, 14.6, 14.8, 16.4. Median of 9 is the 5th, **14.1**.

Cull below 14.1: C01a, C18a, C11a, C14a. Rescue C11a (deliberate F3 omission). C02a is the other omission and it is on the line, so it stays.

Previous best was 15.4. C17a at 16.4 beats it, so gen 2 runs.

### Gen 2 crossover

C04a and C17a are one root: moving the cleaner changes the source the script measures, and the fence has to quote that run. The pre-existing loc drift is fixed by the same regeneration, not by a second edit to the prose of the SW8 report.

### C-clean: one numeric cleaner, fence regenerated with it

Fitness: 16.1 (F1=5 -> 6; F2=4 -> 4.8; F3=5 -> 5; F4=1 -> 0.8; blast 2 -> -4; gap 1 -> -1; realised 3 -> +4.5). Sum 6+4.8+5+0.8-4-1+4.5 = 16.1.

Realised is 3, not 2: the two copies exist, and the fence is already wrong against this tree. Gap stays 1 until `clean_numeric_frame` is executed against the characterisation frame.

Change: add `py_core/numeric_clean.py`. Both private methods become wrappers that warn with `DeprecationWarning` and call `clean_numeric_frame`. The two in-class call sites call `clean_numeric_frame` directly. Replace the JSON fence with the script's stdout after that edit. Do not rewrite the SW8 recommendation prose.

Owns: the paths in §0.

Depends on: nothing else in this swarm. `py_sensitivity` and `py_optimize` are not edited.

### Omissions that stay above the cut

- C02a (14.1): do not break the cycle. The pin owns the two imports.
- C05a (14.6): do not change the story rename.
- C09a (14.8): do not touch the PDP grids.
- C11a (9.7, rescued): do not merge the dashboards.

Nothing in gen 2 beats the decision to implement only C-clean. Stop.

## §3 Culled candidates

- C15 Fold signals visualization into `py_visualize`. Fitness -6.6. No same-name body at ratio >= 0.8. Size is not a copy.
- C03 Shared result `Protocol`. Fitness -3.8. The four objects do not share a method set. Document the lists in the applied note. Do not add a `Protocol`.
- C10 Merge fact sheets. Fitness -1.6. Different keys, and the pin checks `__module__`.
- C12 Fold the three callback `clean_value` bodies into the shared cleaner. Fitness 1.1. Ratios 0.602, 0.492, 0.506. They drop list handling and the numpy scalar branch. Routing them through the shared function would change the dashboard.
- C16 `build_tree_explainer` on the signals path. Fitness 1.1. Gap 2. Shap was not run. `py_signals` is not in the ownership list for an explainer rewrite.
- C07 One module, two vintage functions, bodies moved. Fitness 1.3. They are not copies. `validate_vintage_data` is public. The pin requires the three frames to keep disagreeing, which a move could preserve, and the blast is still the wrong trade.
- C13 Delete the dead `try/except ImportError` in `apply_theme`. Fitness 1.5. SW8 set it outside this consolidation. It is not a second copy of anything.
- C06 One vintage predicate. Fitness 2.7. The inequalities point at different columns. One function would fail `test_vintage_predicates_disagree`.
- C08 Merge the two `apply_theme` functions. Fitness 2.7. Corporate paper would change, and `dash_apply_theme is not theme_apply_theme` would fail.
- C14 / C14a Edit `test_dependencies.py`. Fitness 4.5 then 10.4. Culled at gen 1. The characterisation test pins the current module list. SW8 said not to edit that file.
- C01 / C01a Redo the backtest redirect. Fitness 5.2 then 7.4. Status quo. `_apply_plot_theme` already delegates. Dropped as a code change.
- C18 / C18a Merge or route the SHAP explainers. Fitness 6.5 then 7.7. Below the gen-1 median. No shared numeric output was produced.

## §4 Calibration statement

Phase 4 ran after `1c0a29b8f`. Falsifiers:

| Claim | Falsified if |
|---|---|
| The two cleaner bodies match apart from `self` | `clean_numeric_frame` and either wrapper disagree on the characterisation frame (`[1.5210751E2]`, `[0.25]`, `keep`) |
| Wrappers keep the pin | `__module__` is no longer `py_interpret.shap_engine` or `py_story.analysis.relationships`, or `assert_frame_equal` fails |
| A normal call inside the class does not warn | `explain` / relationship prep emits `DeprecationWarning` from the wrapper |
| The private names do warn | `pytest.warns(DeprecationWarning)` does not fire on a direct call |
| Import graph of the nine is unchanged | `cycles_import_time` gains or loses the story/visualize cycle |
| Backtest redirect is already done | `_apply_plot_theme` stops returning `py_visualize.themes.apply_theme` when executed |
| Fence matches the script | `test_report_fence_matches_a_fresh_script_run` fails after the JSON replacement |
| Architecture rules hold | `pytest tests/test_architecture -q` fails on `test_dependencies.py` or `test_signals_layer.py` |

Results, each one run:

- Cleaner frame. `clean_numeric_frame` on the characterisation frame printed `boxed` `152.10751`, `arr` `0.25`, `text` `keep`. `test_clean_numeric_frame_is_the_shared_body` passed, including both `DeprecationWarning`s. Before the module existed that test failed: `ModuleNotFoundError: No module named 'py_core.numeric_clean'`.
- Pandas 3 surprise. The first green run of the old pin failed: `boxed` stayed `'[1.5210751E2]'` because pandas 3.1.2 stores that column as `StringDtype`, and `dtype == "object"` skipped it. The shared function now also accepts a string dtype. The old pin then passed.
- `__module__` pins and `assert_frame_equal` passed inside `test_cleaner_matches_and_rename_differs`. The direct calls warn. The in-class call sites use `clean_numeric_frame` and do not go through the wrapper.
- Import-time cycle. `test_import_time_cycle_is_still_at_module_level` passed. The story/visualize cycle is still the only import-time cycle.
- Backtest redirect, executed. `_apply_plot_theme(fig, "corporate")` set paper `#f8f9fa` and plot `#ffffff`, the same colors as `py_visualize.themes.apply_theme`. P1 stays at 0.22: the redirect was already there.
- Fence. `test_report_fence_matches_a_fresh_script_run` passed after the JSON was regenerated against the final sources (`py_interpret` 4447 lines, `py_story` 16825).
- Architecture. `pytest tests/test_architecture -q` ended `308 passed, 4 skipped, 217 warnings in 31.24s`. `test_dependencies.py` and `test_signals_layer.py` are in that run. The first attempt failed 5 conformal tests on missing `mapie` and 6 boost_tree tests on missing `xgboost`. Those packages were installed locally and the rerun passed. They are not a code failure.
- Black. `black --check py_core py_interpret py_story` left 51 files unchanged.
- Ruff. `ruff check py_core/numeric_clean.py` passed. `ruff check py_core` still reports pre-existing findings in `catalog.py` and `immutable.py`. There is no project ruff config. CI lints with black and flake8.
- Mypy. `mypy py_core/numeric_clean.py` reports `import-untyped` for pandas. Stubs are not installed, and the override list does not name pandas. Not fixed here. `pyproject.toml` was not edited.
- MkDocs. `mkdocs build --strict --config-file textbook/mkdocs.yml` completed in 25.78 seconds after `mkdocs-minify-plugin` was installed. The generated `textbook/_site` changes were restored and not committed.
- P5 moved again after the tests ran: 0.55 -> 0.85. Strong. The identity and `__module__` asserts passed on the wrappers.

Least confident item: C11a, the dashboard omission. The line counts were recomputed (dash 27,232). Neither app was launched.

Could not run a fitted XGBoost story path, so the rename pin stays a string comparison. Shap numeric agreement between signals and interpret was not run.

Priors: two fell before the edit (P1, P2), four rose. The surprise is that the backtest redirect and the cycle break, which the brief led with, are not available. One is already done. The other is pinned in place. The copied cleaner was the item that was still real, and pandas 3 showed that copying the `dtype == "object"` check was not enough to keep the pin.
