# Session 2026-11-08/09: consolidation report

Written on 2026-11-09 between 14:20Z and 14:40Z and updated after the PRs opened, on branch `docs/session-consolidation-2026-11-09`. Every number here comes from a command run during this consolidation: GitHub API reads, `git`, the Vercel build log, a local `mkdocs` build and the Hugging Face Hub. Where something couldn't be checked, the report says so.

## The short version

- 6 pull requests from this session merged into `main` between 2026-11-08 20:39Z and 2026-11-09 12:23Z. Five are textbook PRs and one fixes `tune_bayes`.
- Together they added 107 figures. All 107 build into the textbook site, and all 107 are on the Hugging Face textbook Space.
- Since 2026-11-01, every Actions job I checked on this repo was refused before it started, because of a billing problem on the account. So none of these PRs has a CI result.
- This consolidation adds one PR in each repo: py-tidymodels2 #507 and py-tidysignal #10. Both are open and unmerged. Another session's py-tidysignal #9 had already ported the `group=` code, so #10 now holds the tests and the `calibration_report` checks.
- No branch was deleted. The session's permission check refused the first `git push --delete`, so the 215 deletions are held for the user.

## Pull requests from this session

I matched PRs to this session by the session link at the end of each PR body. The merge times are `merged_at` from `gh api repos/m-deane/py-tidymodels2/pulls/<n>`, and the GitHub MCP `pull_request_read` call returned the same values.

| PR | Branch | Merged at (UTC) | What it did | Files | PNGs added |
|---|---|---|---|---|---|
| #489 | `docs/textbook-catchup-voice-visuals` | 2026-11-08T20:39:30Z | Voice fixes in chapters 50, 79 and 81-89; new chapters 90-93; at least 3 figures for every py_optimize and py_sensitivity chapter | 113 | 49 |
| #490 | `docs/textbook-plots-84-87-89` | 2026-11-08T20:41:27Z | Plots for table output in chapters 66-69, 84 and 87-89, each drawn by re-running the chapter's code | 40 | 23 |
| #492 | `docs/textbook-followups` | 2026-11-08T22:30:57Z | Survival permutation-importance plot in chapter 34; new nav and listing titles for chapters 84 and 87; a plan file for the chapter gap audit | 9 | 1 |
| #497 | `docs/textbook-addenda` | 2026-11-09T09:31:39Z | Addenda to chapter 35 (column selectors), chapter 82 (the other nested tuners, `pct_loss`, `extract_procedure`) and chapter 85 (`influence_diagnostics`) | 11 | 4 |
| #498 | `docs/textbook-voice-and-content` | 2026-11-09T10:51:04Z | Voice pass on chapters 1-49; 7 more models in chapter 36; new chapter 94; a plotting section in chapter 63 | 139 | 30 |
| #501 | `fix/bayes-ucb-minimise-and-textbook-accuracy` | 2026-11-09T12:23:49Z | `tune_bayes` with `ucb` moved toward the worst predicted value when minimising, and the minimise branch now returns `kappa * sigma - mu`; real output in chapters 01, 06, 13, 15, 27, 36, 37, 46 and 94 | 22 | 0 (1 redrawn) |

"Files" counts `git diff --name-only <merge>^ <merge>`. "PNGs added" is the same diff with `--diff-filter=A`, kept to `.png` files. All 107 sit under `textbook/textbook/images/`, and #501 redrew `ch94_bayes_ei_vs_ucb.png`.

Two PR bodies give other figure counts: #489 says 24 and #498 says 38. Git counts 49 and 30, and the new CHANGELOG entry uses the git numbers.

I re-ran the tests in `tests/test_tune/test_tune_bayes.py` matching `-k "ucb or upper_confidence or kappa"`, which include the 3 that #501 added and the 2 it corrected: 7 passed.

The other PRs merged in the same window came from other sessions, going by the same session link. #499, #503 and #505 came from one, #500 and #504 from a second, and #502 from a third. This report doesn't cover them. #478 and #480 carry this session's link too, but they merged on the morning of 2026-11-08, before this round of work, and #480 already has its own CHANGELOG entry.

## This change set

The user asked for one PR per repo: py-tidymodels2 #507 (https://github.com/m-deane/py-tidymodels2/pull/507) and py-tidysignal #10 (https://github.com/m-deane/py-tidysignal/pull/10). Both were opened ready for review and neither is merged.

### py-tidymodels2, branch `docs/session-consolidation-2026-11-09`

The branch started from `main` at `dab999d6` and was rebased onto `6ce1dc14` before the first commit (`fce44feb`). On the way `main` gained #504 and #505, both from other sessions. #504's `CHANGELOG.md` section conflicted with this branch's at the top of `[Unreleased]`. The resolution keeps both sections, with this branch's first.

- **Acquisition names.** Chapter 14 (both copies), chapter 94 line 86 (both copies) and `docs/examples/hyperparameter_tuning.rst` now name only acquisitions the library accepts. `control_bayes(acquisition="lcb")` raises `ValueError: acquisition must be one of ['ei', 'pi', 'ucb']`, and `tune_bayes` has no `acquisition` or `iter` argument. Chapter 14 had 3 `lcb` lines in each copy and now has 0. Chapter 94 lines 67 and 81 still pass `lcb` on purpose, to show the refusal. No printed output changed.
- **Data files.** `_md/__data/european_gas_demand_weather_data.csv` and `_md/__data/all_commodities_futures_collection.csv` are back, restored from commit `850791a2` and staged with `git add -f` (the `.gitignore` rule `**/__data/*.csv` covers them). Their blob ids, `3e17ef87` and `2c52df58`, match the copies in history. A "wip: snapshot" commit, `10065ec0` on 2026-10-05, had deleted them.
- **CHANGELOG.** `[Unreleased]` gets two entries: the `ucb` fix, and "Textbook: chapters 90-94, voice pass and addenda" with the git figure counts. The acquisition-name fixes and the restored data are in there too.
- **This report.**
- **CLAUDE.md count lines.** Done; see the section below.

Checks on this branch:

| Check | Before | After |
|---|---|---|
| `pytest tests/test_textbook -q` | n/a | 104 passed (re-run while writing this) |
| Gas test modules plus `tests/test_yardstick` | 560 passed, 16 skipped | 576 passed, 0 skipped |
| Commodities test modules | 1 failed, 47 passed, 8 skipped | 2 failed, 53 passed, 1 skipped |
| `tests/test_comprehensive_combinations` | 168 passed, 3 skipped | 168 passed, 3 skipped |

Both commodities failures are `ModuleNotFoundError: No module named 'statsforecast'`. That package is a declared dependency (`pyproject.toml` line 68) and isn't installed here. One of the two tests was a skip before the data came back.

`tests/test_comprehensive_combinations` falls back to synthetic gas data when the CSV is missing, so its counts stay put.

I also ran the first data-loading block of each chapter that reads the files:

| Chapter | Result |
|---|---|
| 03, 04, 05, 06, 08 | Output matches the chapter |
| 31, 32, 49 | Output matches the chapter, for example "WTI minimum close: -37.63 on 2020-04-20" in 31 and "train 3645 test 365" in 49 |
| 02 | Runs, and the shape `(96432, 5)` matches; pandas 3.0.5 prints the dtypes as `datetime64[us]` and `str` where the chapter shows `datetime64[ns]` and `object` |
| 07 | Runs; the block prints nothing and the chapter shows no output |
| 21 | Fails at the ARIMA(1,1,1) score call, in `py_parsnip/engines/statsmodels_arima.py` line 403: `ValueError: No supported index is available.` |
| 24 | No code block reads either file; its prose says each country has thousands of daily rows, and the file has 24 countries of 4018 rows each |

Only first blocks were run. The rest of each chapter hasn't been re-run against the restored files.

### py-tidysignal, branch `fix/port-select-group-from-py-signals`

The branch started from py-tidysignal `main` at `06a6cdb` and was rebased onto `4e06925` (which includes #9) before its commit, `8f0ea03`. After the rebase the two module ports dropped out of the diff, because #9 had already made them, so PR #10 changes 3 files with 34 lines in `bayesian.py` and `test_review_regressions.py` plus the new test file. Re-run on the rebased branch: full suite 1554 passed, 10 skipped; `ruff check py_tidysignals/` clean; py-tidymodels2's sync test 37 passed.

- `assessment/signal_assessor.py` and `core/divergence_panel.py` are now the canonical `py_signals` text with the package renamed. That brings in `assess_signal(..., group=)`. A stacked panel with more than one group and no `group` now raises `ConfigurationError`.
- `analysis/bayesian.py`: `calibration_report` raises `ConfigurationError` for NaN or infinite probabilities, where it used to return a NaN Brier score and ECE. It also raises it for a non-integer `n_bins` such as 2.5, which used to give a bare `TypeError`.
- Tests: the 6 canonical group tests go in a new `tests/assessment/test_assess_signal_group.py`, and 2 calibration tests are appended to `tests/analysis/test_review_regressions.py`. Against the old code, 7 of the 8 fail.

The full py-tidysignal suite gave 1554 passed, 10 skipped. In py-tidymodels2, `tests/test_signals/test_standalone_sync.py` went from 2 failed, 35 passed to 37 passed, and it gave 37 passed again when I re-ran it for this report.

**Overlap with py-tidysignal #9.** Another session merged py-tidysignal #9 at 2026-11-09T14:15:57Z, after this port was written. It carries the same two module ports and a CHANGELOG entry for the `group` change, and py-tidysignal `main` is now `4e06925`. Our copies of `signal_assessor.py` and `divergence_panel.py` are byte-identical to that `main`: `git diff origin/main` prints nothing for either.

So against today's `main`, this PR adds the two `calibration_report` checks and the 8 tests, and its body says so. #9 also reformatted `test_review_regressions.py` near lines 40 and 254, while this branch appends at the end of that file. I don't expect a conflict, but I haven't run a merge.

## What the user decided

In the interview at the start of the consolidation, the user chose:

- **Branch cleanup:** delete only remote branches whose PR merged and whose tip equals that PR's head, re-checking each one and listing them first.
- **py-tidysignal:** port the drift measured against `py_signals` and open a PR there, with no merge.
- **Release steps:** commit, push a feature branch and open PRs; redeploy the textbook Space only after a merge; fix the CLAUDE.md count line.
- **Gas data:** search the repos for it before calling it lost. The search found both files in git history.
- **PR shape:** one PR in py-tidymodels2 and a separate one in py-tidysignal.
- **Limits:** no merge, no push to `main`, no force-push and no other deletions.

## CI: GitHub won't start the jobs

Since 2026-11-01, the Actions jobs I checked on this repo all fail before a runner picks them up. Each failed job carries this annotation:

> The job was not started because recent account payments have failed or your spending limit needs to be increased. Please check the 'Billing & plans' section in your settings

I read it on the Tests runs of #489 (job 128854916333) and #501 (job 129135801782). I read it again on the newest Tests run, 42633004011, on `main` at `6ce1dc14` at 14:16Z: 13 of its 20 jobs failed and none of the 20 ran a step.

What that means for this session:

- #489, #498 and #501 each have one Tests run, and each failed this way. #490, #492 and #497 have no Tests run at all, because their files fall outside the `paths:` filter in `.github/workflows/test.yml`.
- So no PR in this session has a CI pass or a CI failure, and the two new PRs won't either until the billing is sorted.
- The Tests workflow has 1153 runs, and asking for `status=success` returns a total of 0.
- No edit to `test.yml` can start a job. The account owner has to clear the failed payment or raise the Actions spending limit, under Settings, then Billing & plans.
- Once jobs start, rerun before touching `test.yml`. The last run that executed steps, #844 on 2026-11-01, failed on real steps: `Type check with mypy`, `Run tests` in 7 matrix cells, `Run dashboard tests` and `Run mlflow tests`. It ran an older `test.yml`.

## Render check

The textbook's production deployment on Vercel is `dpl_EtML4ywDsfAuucUAZGEYGZZ88LCD`. It's READY and was built from `main` at `eb654ac8` at 13:39Z, so it includes all 6 PRs above. I checked it four ways.

1. **Live URLs without signing in.** All 118 URLs in the tables below (107 images and 11 chapter pages, on `https://py-tidymodels-textbook-60s4cpdf0-m-deanes-projects.vercel.app`) answered 302, a redirect to Vercel's sign-in. The project has SSO protection on all deployments, production included, and `https://py-tidymodels-textbook.vercel.app/` redirects the same way. Anyone outside the Vercel team can't read the textbook there.
2. **The signed-in view wasn't checked.** The Vercel tools that get past the sign-in (`web_fetch_vercel_url` and `get_access_to_vercel_url`) work by creating a share link that lets anyone holding it view the deployment for 23 hours. This run was limited to read-only calls, so I didn't create one.
3. **The Vercel build log.** The `mkdocs build` part of the log has 12 warnings, all in `index.md`, `subject-matter-gaps.md`, `quickstart/` and `style-preview/`. None is in `chapters/`. All 107 figures are markdown image links at `eb654ac8`, and `mkdocs` checks those, so a missing figure would have shown up as a warning.
4. **A local rebuild of the same commit.** I exported `eb654ac8` with `git archive` and ran `mkdocs build` on `textbook/mkdocs.yml`, with the `minify` plugin taken out of a scratch copy of the config because its `csscompressor` dependency isn't installed here (minifying changes no file names). The build exited 0 with the same 12 warnings. All 107 PNGs landed in `site/images/` with the same bytes as git, each one appears on at least one built chapter page, and the 11 chapter pages have no missing image.

### Spaces on Hugging Face

- The `hf` CLI here isn't logged in, and the Hub MCP's `hub_repo_details` returned "Not found or authentication required" for both Spaces. The Hub MCP's file listing works, signed in as `helwyr55`: both are private Docker Spaces, last updated at 12:25:44Z (`py-tidymodels-textbook`) and 12:25:53Z (`py-tidymodels-dashboard`).
- The Hub runtime endpoint (`/api/spaces/<id>/runtime`), read through this session's proxy, reports both as `RUNNING` on `cpu-basic` with their domain `READY`. The textbook Space is at commit `d22f83ce` and the dashboard Space at `1d978fde`.
- The textbook Space holds 527 PNGs, including all 107 of this session's, each at its git file size. Its chapter 94 (21,850 bytes) and `ch94_bayes_ei_vs_ucb.png` (75,840 bytes) have the sizes of #501's versions; before #501 they were 21,706 and 84,108 bytes. So the Space carries #501's chapter text.
- The dashboard's app URL returned 200 with the app's HTML. The textbook's app URL returned Hugging Face's 404 page to this session, so I haven't seen the Streamlit app render.

### Results per URL

| Chapter page | Live URL without sign-in | Local build | Images on the page |
|---|---|---|---|
| `/chapters/34-sensitivity-analysis/` | 302 to Vercel sign-in | page built | 5 images, 0 missing |
| `/chapters/35-recipe-steps-in-depth/` | 302 to Vercel sign-in | page built | 6 images, 0 missing |
| `/chapters/36-the-model-catalog-in-depth/` | 302 to Vercel sign-in | page built | 9 images, 0 missing |
| `/chapters/37-submodule-deep-dives/` | 302 to Vercel sign-in | page built | 4 images, 0 missing |
| `/chapters/82-nested-cross-validation/` | 302 to Vercel sign-in | page built | 5 images, 0 missing |
| `/chapters/85-diagnostic-plots-and-residual-tests/` | 302 to Vercel sign-in | page built | 6 images, 0 missing |
| `/chapters/90-pytidymodels-skills-standalone/` | 302 to Vercel sign-in | page built | 2 images, 0 missing |
| `/chapters/91-purged-and-combinatorial-cv/` | 302 to Vercel sign-in | page built | 4 images, 0 missing |
| `/chapters/92-ranking-signals-and-scoring-strategies/` | 302 to Vercel sign-in | page built | 4 images, 0 missing |
| `/chapters/93-point-in-time-backtests/` | 302 to Vercel sign-in | page built | 3 images, 0 missing |
| `/chapters/94-tuning-controls-and-selection-steps/` | 302 to Vercel sign-in | page built | 4 images, 0 missing |

| Image | PR | Live URL without sign-in | Local build, same bytes as git | Shown on chapter |
|---|---|---|---|---|
| `ch34_fit_quality_coefficients.png` | #489 | 302 to Vercel sign-in | yes | 34 |
| `ch34_pfi_in_dollars.png` | #489 | 302 to Vercel sign-in | yes | 34 |
| `ch34_pfi_linear_vs_boosted.png` | #489 | 302 to Vercel sign-in | yes | 34 |
| `ch34_temp_demand_collinear.png` | #489 | 302 to Vercel sign-in | yes | 34 |
| `ch50_desirability_tradeoff.png` | #489 | 302 to Vercel sign-in | yes | 50 |
| `ch50_shared_budget_split.png` | #489 | 302 to Vercel sign-in | yes | 50 |
| `ch50_slope_range_effects.png` | #489 | 302 to Vercel sign-in | yes | 50 |
| `ch56_baseline_projection.png` | #489 | 302 to Vercel sign-in | yes | 56 |
| `ch57_constraint_cost.png` | #489 | 302 to Vercel sign-in | yes | 57 |
| `ch57_infeasible_violation.png` | #489 | 302 to Vercel sign-in | yes | 57 |
| `ch58_budget_settings.png` | #489 | 302 to Vercel sign-in | yes | 58 |
| `ch58_evaluation_cost.png` | #489 | 302 to Vercel sign-in | yes | 58 |
| `ch59_omitted_variable_bridge.png` | #489 | 302 to Vercel sign-in | yes | 59 |
| `ch59_sign_check_moves.png` | #489 | 302 to Vercel sign-in | yes | 59 |
| `ch60_shared_cap_site_cost.png` | #489 | 302 to Vercel sign-in | yes | 60 |
| `ch60_site_baselines_gain.png` | #489 | 302 to Vercel sign-in | yes | 60 |
| `ch60_site_margin_gain.png` | #489 | 302 to Vercel sign-in | yes | 60 |
| `ch61_geometric_vs_arithmetic.png` | #489 | 302 to Vercel sign-in | yes | 61 |
| `ch61_weight_vs_heavy_share.png` | #489 | 302 to Vercel sign-in | yes | 61 |
| `ch62_heavy_bands_confounding.png` | #489 | 302 to Vercel sign-in | yes | 62 |
| `ch62_promised_vs_true_gain.png` | #489 | 302 to Vercel sign-in | yes | 62 |
| `ch62_range_and_corner.png` | #489 | 302 to Vercel sign-in | yes | 62 |
| `ch63_ice_span_vs_truth.png` | #489 | 302 to Vercel sign-in | yes | 63 |
| `ch63_pdp_linear_vs_boosted.png` | #489 | 302 to Vercel sign-in | yes | 63 |
| `ch64_elasticity_shock_size.png` | #489 | 302 to Vercel sign-in | yes | 64 |
| `ch64_elasticity_two_fits.png` | #489 | 302 to Vercel sign-in | yes | 64 |
| `ch64_stocks_wide_sweep.png` | #489 | 302 to Vercel sign-in | yes | 64 |
| `ch64_winter_tornado.png` | #489 | 302 to Vercel sign-in | yes | 64 |
| `ch65_morris_design_coverage.png` | #489 | 302 to Vercel sign-in | yes | 65 |
| `ch65_morris_inner_bounds.png` | #489 | 302 to Vercel sign-in | yes | 65 |
| `ch65_morris_levels.png` | #489 | 302 to Vercel sign-in | yes | 65 |
| `ch65_morris_winter_box.png` | #489 | 302 to Vercel sign-in | yes | 65 |
| `ch66_ale2d_bin_count.png` | #489 | 302 to Vercel sign-in | yes | 66 |
| `ch69_arima_eight_methods.png` | #489 | 302 to Vercel sign-in | yes | 69 |
| `ch69_pdp_raw_vs_baked.png` | #489 | 302 to Vercel sign-in | yes | 69 |
| `ch75_lag_evidence_by_name.png` | #489 | 302 to Vercel sign-in | yes | 75 |
| `ch90_inventory_symbols.png` | #489 | 302 to Vercel sign-in | yes | 90 |
| `ch90_repo_layout.png` | #489 | 302 to Vercel sign-in | yes | 90 |
| `ch91_cpcv_split_map.png` | #489 | 302 to Vercel sign-in | yes | 91 |
| `ch91_path_map.png` | #489 | 302 to Vercel sign-in | yes | 91 |
| `ch91_path_rank_ic.png` | #489 | 302 to Vercel sign-in | yes | 91 |
| `ch91_walk_forward_folds.png` | #489 | 302 to Vercel sign-in | yes | 91 |
| `ch92_cs_rank_and_ic.png` | #489 | 302 to Vercel sign-in | yes | 92 |
| `ch92_dsr_vs_trials.png` | #489 | 302 to Vercel sign-in | yes | 92 |
| `ch92_equity_drawdown.png` | #489 | 302 to Vercel sign-in | yes | 92 |
| `ch92_pbo_distribution.png` | #489 | 302 to Vercel sign-in | yes | 92 |
| `ch93_panel_group_fills.png` | #489 | 302 to Vercel sign-in | yes | 93 |
| `ch93_rmse_by_policy.png` | #489 | 302 to Vercel sign-in | yes | 93 |
| `ch93_testing_predictor_policies.png` | #489 | 302 to Vercel sign-in | yes | 93 |
| `ch66_hand_check_corners.png` | #490 | 302 to Vercel sign-in | yes | 66 |
| `ch66_null_pair_floor.png` | #490 | 302 to Vercel sign-in | yes | 66 |
| `ch66_pdp_pair_scan.png` | #490 | 302 to Vercel sign-in | yes | 66 |
| `ch67_pfi_by_hub.png` | #490 | 302 to Vercel sign-in | yes | 67 |
| `ch67_pfi_vs_lofo_windows.png` | #490 | 302 to Vercel sign-in | yes | 67 |
| `ch67_seed_repeat_spread.png` | #490 | 302 to Vercel sign-in | yes | 67 |
| `ch67_shap_contributions.png` | #490 | 302 to Vercel sign-in | yes | 67 |
| `ch67_weather_group.png` | #490 | 302 to Vercel sign-in | yes | 67 |
| `ch68_aggregate_rules.png` | #490 | 302 to Vercel sign-in | yes | 68 |
| `ch68_elasticity_per_hub.png` | #490 | 302 to Vercel sign-in | yes | 68 |
| `ch68_elasticity_two_fits.png` | #490 | 302 to Vercel sign-in | yes | 68 |
| `ch69_pfi_baked_vs_raw.png` | #490 | 302 to Vercel sign-in | yes | 69 |
| `ch69_recipe_tornado.png` | #490 | 302 to Vercel sign-in | yes | 69 |
| `ch84_forecast_interval.png` | #490 | 302 to Vercel sign-in | yes | 84 |
| `ch84_target_splits.png` | #490 | 302 to Vercel sign-in | yes | 84 |
| `ch87_outage_vs_none.png` | #490 | 302 to Vercel sign-in | yes | 87 |
| `ch87_search_vs_hand.png` | #490 | 302 to Vercel sign-in | yes | 87 |
| `ch87_sum_vs_last.png` | #490 | 302 to Vercel sign-in | yes | 87 |
| `ch87_volume_budget.png` | #490 | 302 to Vercel sign-in | yes | 87 |
| `ch88_search_vs_slsqp.png` | #490 | 302 to Vercel sign-in | yes | 88 |
| `ch88_shared_split.png` | #490 | 302 to Vercel sign-in | yes | 88 |
| `ch89_end_target_rate_limit.png` | #490 | 302 to Vercel sign-in | yes | 89 |
| `ch89_same_total_two_inventories.png` | #490 | 302 to Vercel sign-in | yes | 89 |
| `ch34_survival_pfi_cindex.png` | #492 | 302 to Vercel sign-in | yes | 34 |
| `ch82_pct_loss_picks.png` | #497 | 302 to Vercel sign-in | yes | 82 |
| `ch82_tuner_outer_scores.png` | #497 | 302 to Vercel sign-in | yes | 82 |
| `ch85_influence_leverage.png` | #497 | 302 to Vercel sign-in | yes | 85 |
| `ch85_influence_refit.png` | #497 | 302 to Vercel sign-in | yes | 85 |
| `ch09_loss_differential.png` | #498 | 302 to Vercel sign-in | yes | 09 |
| `ch09_resample_spread.png` | #498 | 302 to Vercel sign-in | yes | 09 |
| `ch20_scorecard.png` | #498 | 302 to Vercel sign-in | yes | 20 |
| `ch20_tight_week_residuals.png` | #498 | 302 to Vercel sign-in | yes | 20 |
| `ch27_train_vs_test_fit.png` | #498 | 302 to Vercel sign-in | yes | 27 |
| `ch35_detrend.png` | #498 | 302 to Vercel sign-in | yes | 35 |
| `ch35_rolling_ewm_expanding.png` | #498 | 302 to Vercel sign-in | yes | 35 |
| `ch35_stationary_diff.png` | #498 | 302 to Vercel sign-in | yes | 35 |
| `ch36_dynamic_factor_forecast.png` | #498 | 302 to Vercel sign-in | yes | 36 |
| `ch36_nnetar_scaling.png` | #498 | 302 to Vercel sign-in | yes | 36 |
| `ch36_proportional_hazards_ratios.png` | #498 | 302 to Vercel sign-in | yes | 36 |
| `ch36_temporal_hierarchy_levels.png` | #498 | 302 to Vercel sign-in | yes | 36 |
| `ch36_vecm_cointegration.png` | #498 | 302 to Vercel sign-in | yes | 36 |
| `ch36_zero_inflated_counts.png` | #498 | 302 to Vercel sign-in | yes | 36 |
| `ch37_blended_stack_weights.png` | #498 | 302 to Vercel sign-in | yes | 37 |
| `ch37_expanding_window_folds.png` | #498 | 302 to Vercel sign-in | yes | 37 |
| `ch38_pareto_desirability.png` | #498 | 302 to Vercel sign-in | yes | 38 |
| `ch39_hampel_locf_signrun.png` | #498 | 302 to Vercel sign-in | yes | 39 |
| `ch46_decision_surfaces.png` | #498 | 302 to Vercel sign-in | yes | 46 |
| `ch47_filter_scores.png` | #498 | 302 to Vercel sign-in | yes | 47 |
| `ch47_selection_stability.png` | #498 | 302 to Vercel sign-in | yes | 47 |
| `ch63_heatmap_stocks_temp.png` | #498 | 302 to Vercel sign-in | yes | 63 |
| `ch63_plot_sensitivity_dispatch.png` | #498 | 302 to Vercel sign-in | yes | 63 |
| `ch71_rmse_by_quarter.png` | #498 | 302 to Vercel sign-in | yes | 71 |
| `ch80_variance_model_choice.png` | #498 | 302 to Vercel sign-in | yes | 80 |
| `ch82_nested_design.png` | #498 | 302 to Vercel sign-in | yes | 82 |
| `ch94_bayes_ei_vs_ucb.png` | #498 | 302 to Vercel sign-in | yes | 94 |
| `ch94_ges_entry_order.png` | #498 | 302 to Vercel sign-in | yes | 94 |
| `ch94_iv_estimates_and_selection.png` | #498 | 302 to Vercel sign-in | yes | 94 |
| `ch94_race_vs_anova_filter.png` | #498 | 302 to Vercel sign-in | yes | 94 |

## CLAUDE.md count lines

The user allowed this edit. It is in commit `fce44feb`, which changes exactly lines 7, 73 and 128, and the values were re-measured on the rebased tree just before the edit (same five numbers as below). I measured on `main` at `6ce1dc14`, the tree this branch merges into, with `git archive` and these commands:

| Count | Command | Value |
|---|---|---|
| Model spec files | `ls py_parsnip/models/*.py \| grep -v __init__ \| wc -l` | 78 |
| Registered engines | `len(ENGINE_REGISTRY)` after `import py_parsnip` | 99 |
| Recipe step methods | callable `step_*` attributes of `Recipe` | 183 |
| Step files | `grep -l '^class Step' py_recipes/steps/*.py \| wc -l` | 90 |
| Test files | `find tests react-dashboard/tests -name 'test_*.py' \| wc -l` | 1045 |

The edits, three lines and nothing else:

```text
line 7, before:   77 model spec files (76 active + 1 deprecated `sarimax_reg`), 97 registered engines on the default import (...), 181 recipe step methods across 88 files, 934 test files (...)
line 7, now:      78 model spec files (77 active + 1 deprecated `sarimax_reg`), 99 registered engines on the default import (...), 183 recipe step methods across 90 files, 1045 test files (...)
line 73, before:  - `py_parsnip/models/` — 76 active + 1 deprecated model spec files
line 73, now:     - `py_parsnip/models/` — 77 active + 1 deprecated model spec files
line 128, before: 181 steps across 88 step files. Steps are **methods** on the Recipe object ...
line 128, now:     183 steps across 90 step files. Steps are **methods** on the Recipe object ...
```

The test-file count was 1044 at `dab999d6` and 1045 at `6ce1dc14`.

## Branch deletion: held

The user allowed deleting remote branches whose PR merged and whose tip equals that PR's head. An earlier check in this session (snapshot at 13:40:42Z: 258 remote heads, all 504 PRs read) found 217 such branches. For every one of them the content is already in `main`: 11 tips are in `main`'s history, 185 match their squash commit file for file, and 21 reproduce their squash commit through a clean `git merge-tree`.

Nothing has been deleted yet. When I re-read the remote heads for this report, all 217 still existed and 216 were still at their recorded tip.

The 217th, `claude/lucid-faraday-0vy1o9`, has moved from `0358140e` to `5e79f4a6`. That commit isn't the head of any of the branch's 6 PRs (the latest, #505, merged with head `1bb0fca3`), and the repo has no open PRs. A live session is pushing to it, so it's out of the plan.

`claude/trusting-ride-8cyhy0` is also held back, because a live session is reusing that name. The final list is 215 names, rebuilt from `git ls-remote` just before the attempt: every one still exists at its recorded tip, and the only open PR, #506, uses `claude/lucid-faraday-0vy1o9`.

Nothing was deleted. The first leased delete (`git push --porcelain origin --force-with-lease=refs/heads/<branch>:<tip> :refs/heads/<branch>`) was refused by this session's permission check before it reached GitHub, and I didn't try another route. The remote has 259 heads: the 258 from before plus the branch pushed for #507 (the #10 branch is in py-tidysignal). To run the deletion, the user can allow it for a session or run the loop below; each delete is leased on the recorded tip, so a branch that moved is refused, and each PR's commits stay reachable on GitHub through `refs/pull/<n>/head`.

```bash
while IFS=$'\t' read -r b sha pr; do
  git push --porcelain origin --force-with-lease="refs/heads/$b:$sha" ":refs/heads/$b"
done < .claude_plans/session-2026-11-08-09-branches-to-delete.tsv   # branch, full tip SHA, PR
```

## Open items

1. **CI is blocked by billing.** Only the account owner can fix it, under Settings, then Billing & plans. After that, rerun Tests before editing `test.yml`, because the last executed run failed on real steps.
2. **The deployed textbook hasn't been viewed signed in.** The 118 URLs need a browser signed in to the Vercel team, or the owner's OK to create a 23-hour share link.
3. **The textbook Space app wasn't seen.** Its URL gave this session a 404 page, while the runtime endpoint reports `RUNNING`.
4. **Textbook Space redeploy.** The user allowed one after a merge. The chapter 14 and 94 wording reaches the Space only once #507 merges and the Space is redeployed.
5. **Chapter 21 fails at the ARIMA step** (`statsmodels_arima.py` line 403, "No supported index is available") even with the data back. The engine's root cause hasn't been read yet, and an engine fix would put library code into a docs-and-data PR, which the one-PR-per-repo choice argues against.
6. **Chapter 02's printed dtypes** differ under pandas 3.0.5. The pandas version the chapter was run with isn't recorded, so the text stays as it is.
7. **Only first blocks were re-run** in chapters 02-08, 21, 31, 32 and 49.
8. **`statsforecast` isn't installed here**, so 2 commodities tests fail with `ModuleNotFoundError`. It's a declared dependency.
9. **`docs/examples/hyperparameter_tuning.rst` calls `results.show_notes()`**, and `TuneResults` has no such method. It sits outside the acquisition-name fix, so it stayed.
10. **Voice findings left in the textbook:** chapter 36 line 3689 (an em dash in a heading), chapter 52 line 305 and chapter 53 line 320 (two figure captions the linter marks FATAL), and the chapter 37 title `Submodule Deep Dives`. They're small and were left out of this change set. The chapter 37 title also lives in the generated notebook `notebooks/gdist/final/37-submodule-deep-dives.ipynb`, so renaming it means regenerating that notebook as well.
11. **`chronos_reg` is missing from the CLAUDE.md model-category table** (`grep -c -i chronos CLAUDE.md` gives 0). The user's permission covers the count line only.
12. **Three notebooks deleted by `10065ec0` stay deleted:** `_md/library/23_gas_demand_genetic_ensemble.ipynb`, `_md/library/27_gas_demand_workflowset_nsga2.ipynb` and `examples/23a_european_gas_conformal.ipynb`. Whether they still run against today's library is unchecked.
13. **The standalone sync test exempts `analysis/bayesian.py`**, which is how the `calibration_report` drift went unnoticed. Tightening that shared test was left out, since two CLAUDE.md files describe it.
14. **No test pins the CLAUDE.md counts.** The test-file count changes with most merges, so such a test would fail on most PRs.
15. **py-tidysignal follow-ups.** The `calibration_report` change has no py-tidysignal CHANGELOG entry, and `docs/api/assessment.md` and `README.md` there weren't checked for the `group` argument.
16. **CHANGELOG merge risk.** The #504 conflict was resolved in the rebase. Other sessions keep adding to the top of `[Unreleased]`, so #507 may need another rebase before it merges.
17. **Figures in chapters 27 and 46** may predate #501's number corrections. #501's PR body says they weren't regenerated.
18. **Outside this session:** #502 (`panel_reg` random effects, from another session) has no CHANGELOG entry.

## Appendix: branches held for deletion

215 names: the 217 from the 13:40:42Z check, minus `claude/lucid-faraday-0vy1o9` (moved; head of open #506) and `claude/trusting-ride-8cyhy0` (name reused by a live session).

```text
chore/gdist-regenerate-final
chore/ignore-vercel-mkdocs-pkgs
chore/retire-old-skill-names
chore/sync-claude-template-2026-11-03
chore/textbook-housekeeping
claude/agent-team-ultrareview-prompt-2qQ2J
claude/fit-resamples-classification
claude/fix-bayes-convergence-test
claude/fix-encoding-read-text
claude/followups-batch
claude/model-engines-tidymodels-review-640o4r
claude/multi-predict
claude/multi-predict-penalty
claude/nestedtune-followups
claude/nestedtune-gap-review
claude/nestedtune-nested-cv
claude/new-session-g2clm2
claude/pfi-survival
claude/textbook-session-items
claude/verify-nestedtune-followups
claude/verify-probes
cursor/c3-finalize-tunable-weights-1b0e
cursor/catalog-sync-gaps-9fe9
cursor/changelog-prerelease-dfb5
cursor/chronos-augment-insample-e7c7
cursor/chronos-catalog-exclusion-b026
cursor/chronos2-brulee-extra-b026
cursor/ci-autofix-automation-1cd1
cursor/ci-autofix-automation-4a02
cursor/ci-autofix-automation-6db1
cursor/ci-resample-label-dtypes-2b42
cursor/classification-gaps-9fe9
cursor/cpcv-walk-forward-0fc5
cursor/dashboard-design-fixes-919d
cursor/dashboard-enhancement-closure-6e05
cursor/dashboard-forest-oracle-39c7
cursor/dashboard-parallel-gaps-ac5e
cursor/ddods-style-a-detail-anti-overlap-eab6
cursor/docs-dark-inline-code-5e7c
cursor/docs-ddods-theme-5e7c
cursor/docs-r31-use-case-coverage-3854
cursor/e2e-production-path-dfb5
cursor/feat-ddods-native-figure-api-9b63
cursor/feat-opt-w1-c-horizon-score-d2cd
cursor/feat-r14-select-auto-cfba
cursor/feat-r17-sql-export-cfba
cursor/fix-catalogue-flat-layout-2599
cursor/fix-dashboard-pytest-gate-66e1
cursor/fix-f821-undefined-names-3854
cursor/fix-forecast-objective-wrap-eb31
cursor/fix-pyproject-tomllib-py39-baf8
cursor/forecast-table-timeseries-01-5c34
cursor/gam-optional-extra-e385
cursor/gdist-outcome-alias-3601
cursor/gdist-textbook-notebooks-2706
cursor/glance-augment-8ec0
cursor/green-main-gates-f399
cursor/hub-data-driven-3d-5584
cursor/implement-notebook-roadmap-68cb
cursor/internal-calibration-split-ef88
cursor/ipad-apple-redesign-docs-4c22
cursor/ipad-apple-shell-76ac
cursor/ipad-dashboard-tabs-spec-e0ed
cursor/ipad-shell-design-system-2fce
cursor/ipad-slice4-workflow-9d06
cursor/ipad-slice5-dashboard-3ae4
cursor/ipad-slice6-shared-1fc2
cursor/ipad-workflow-exploration-fs-4a8f
cursor/lib-god-wf-slice1-de5b
cursor/linear-fs-workflow-prompt-b14d
cursor/metrics-postprocessing-05-wis-66f3
cursor/missing-test-coverage-1ad3
cursor/missing-test-coverage-4dd2
cursor/missing-test-coverage-661e
cursor/missing-test-coverage-8a2a
cursor/models-recipes-gap-review-efe8
cursor/new-models-gaps-9fe9
cursor/notebook-ultrareview-roadmap-prompt-68cb
cursor/numpy2-qs-omega-install-09c9
cursor/opt-w1-a-path-space-4a30
cursor/opt-w1-b-path-constraints-832d
cursor/opt-w1-d-horizon-objectives-632a
cursor/opt-w2-a-optimize-path-70a1
cursor/opt-w2-b-roll-forward-90a3
cursor/opt-w2-c-optimisation-docs-abb6
cursor/opt-w3-a-forecast-score-31ad
cursor/opt-w3-b-optimize-shared-71b1
cursor/opt-w3-c-mcp-optimize-path-f9ad
cursor/opt-w3-d-desirability-horizon-c40a
cursor/quickstart-twins-slate-5e7c
cursor/r11-sign-warnings-63ca
cursor/r12-fold-stability-e2e-63ca
cursor/r13-feature-selection-catalogue-63ca
cursor/r14-select-auto-e2e-63ca
cursor/r15-workflowset-templates-63ca
cursor/r16-postprocessor-controls-63ca
cursor/r17-sql-export-e2e-63ca
cursor/r23-forecast-args-63ca
cursor/r32-variable-report-e2e-63ca
cursor/r8-partial-residuals-acf2
cursor/recipe-tune-tidy-gaps-9fe9
cursor/regenerate-dashboard-catalog-34e5
cursor/selection-boost-parallel-8cfa
cursor/skforecast-gaps-9fe9
cursor/sliding-resamples-2324
cursor/stacks-fit-members-e95c
cursor/step-arrange-corr-3995
cursor/step-cs-rank-4db2
cursor/survival-censored-gaps-9fe9
cursor/textbook-209-catalog-5e7c
cursor/textbook-fs-agentic-figures-5e7c
cursor/tidymodels-reader-nav-11c0
cursor/use-case-coverage-refresh-ebdc
cursor/validation-manual-rset-5b69
cursor/vercel-mkdocs-textbook-e013
cursor/w4d-gate-followups-4212
cursor/wave-e-textbook-nav-bced
cursor/windows-source-read-utf8-2e6c
cursor/yardstick-strategy-metrics-03fd
docs/claude-md-recipe-step-count
docs/gdist-textbook-api-sync
docs/ipad-hub-audit
docs/refresh-counts
docs/textbook-addenda
docs/textbook-downloads
docs/textbook-followups
docs/textbook-plots-84-87-89
docs/textbook-refresh
docs/textbook-visuals
docs/textbook-visuals-3
docs/textbook-visuals-5
docs/textbook-voice-and-content
feat/backtest-date-col-sensitivity-ts
feat/backtest-future-predictor-fill
feat/backtest-signals-adapter
feat/ch-curves
feat/dash-theme-presets
feat/ddods-sleek-style-a-textbook
feat/ddods-style-a-canon
feat/ddods-style-fidelity-v2
feat/design-optimize
feat/design-sensitivity
feat/design-stacks-story
feat/gap-ledger-leftovers
feat/gap-review-batch1
feat/gdist-e2e-06-relationship-eda
feat/gdist-e2e-notebooks
feat/gdist-notebooks-finalise
feat/group-aware-signal-metrics
feat/ipad-hub-builder-run2
feat/ledger-unported-items
feat/metric-direction-delegation
feat/parity-diagnostics
feat/parity-filters
feat/parity-plots
feat/parity-rules
feat/py-signals
feat/py-signals-unlinked
feat/r-gap-implementation-v2
feat/signals-gaps
feat/textbook-optimisation-part
feat/textbook-sensitivity-part
feat/textbook-signals-extension
feat/textbook-stacks-story-part
feat/unified-metric-direction
fix/best-normalize-timeseries
fix/bugbot-followups
fix/builder-open-items
fix/builder-remaining
fix/builder-run-gating-main
fix/builder-whats-left
fix/ch59-shared-budget
fix/ci-latent-gates
fix/compare-profiler-casing
fix/dash-oos-reconcile
fix/dash-predict-type
fix/fold-context-global
fix/gdist-library-bugs
fix/gepa-elite-pool-dedupe
fix/hub-build-panel-render-loop
fix/mcp-tool-count
fix/optimize-objective-and-horizon
fix/optimize-shared-converged
fix/optimize-textbook-gaps
fix/plans-hygiene
fix/recipes-filter-gaps
fix/remaining-gdist-dashboard
fix/report-09-findings
fix/review-steps-10-13-14
fix/review-steps-4-5-8-nested-ts
fix/rule-fit-max-rules
fix/selector-fallback-and-docs
fix/sensitivity-textbook-gaps
fix/site-parity-85-86
fix/story-stacks-textbook-gaps
fix/supervised-missing-outcome
fix/t4-tap-budget
fix/target-autopick
fix/vitest-chart-paper-baseline
inplace/w1-item1-tbats-seasonal-period
inplace/w1-item2-asof-signal-flat-layout
inplace/w1-item3-vintage-backtest-safety
inplace/w2-item4-ci-honesty-publish
inplace/w3-item6-executor-split
inplace/w4-item10-py310-numpy2
inplace/w4-item8a-workflow-split
inplace/w4-item8b-model-spec-split
inplace/w4-item8c-recipe-front-door
perf/dashboard-large-runtime-clean
refactor/unify-date-group-args
release/prepare-1.1.0
review/py-signals-2026-10-26
review/r-pkg-gap-review-2026-11-03
security/work-readiness-2026-11
sync-claude-template-skills
```

## 2026-11-09: branch deletion still pending the user

A read-only verification pass re-checked every branch in `session-2026-11-08-09-branches-to-delete.tsv`: 215 branches verified safe to delete, 0 rejected (no rejection reasons). The verified list, one per line as `branch<TAB>sha<TAB>#pr`, is in `.claude_plans/session-2026-11-09-verified-branch-deletions.tsv` (same 215 names as the candidate list). No branch was deleted: the session classifier blocks branch deletion, so the user has to run the deletion themselves (or approve it). Before deleting, confirm each remote head still matches the recorded sha.
