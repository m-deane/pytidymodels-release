# SW7 ledger: py_skills_ai

Workstream: SW7. Branch: `submodule-swarm/sw7-skills-ai`. Base: `origin/main` at `3ae628157` (fetched 3 Dec 2026; local `HEAD` matched). Package under review: `py_skills_ai`. Ownership: `py_skills_ai/**`, `tests/test_skills_ai/**`, this file, `docs/reviews/2026-12-submodule-swarm/sw7-textbook-impact.md`.

Numbers below are a working heuristic, not calibrated probabilities. Words next to each number are the confidence in plain language (low / medium / high).

## Status

Phase 0 committed in `5359dd26d` before any file under `py_skills_ai/` was opened. Phases 1 and 2 committed in `aefa1ce23` before the first fix (`286b9d76c`). Implemented S1 (`pit_leak`), S2 (`host_guard`), S3 (skills, name grep, wording), S4 (`prep_leak`). Phase 4 falsifiers have been run.

The decision-table probes below were run before the fixes. The eval runner was run after pandas and the package dependencies were installed: `8 passed, 0 failed` on the original 8 cases, then `20 passed, 0 failed` after the new cases.

History read: `6b0035e1e` added the package (#542, 2026-11-12). `a08ef845a` shipped `SKILL.md` as package data and made `recipe_tune` apply each grid config (#572, 2026-11-15). `CHANGELOG.md` records those two fixes and nothing half-done after them.

File count on disk before any edit: 13 files under `py_skills_ai/` (734 lines including tests: package Python 465 lines across the modules the brief named, plus two `SKILL.md` files and `README.md`). Inventory: 2 skills, 2 workflows, 2 hooks, 8 `CASES`.

## Phase 0: priors (before reading the submodule)

Recorded from the brief, plus two of my own (P6, P7), before opening `py_skills_ai` source, its tests, or its README body.

| # | Prior | Credence | Confidence |
|---|---|---|---|
| P1 | The hooks have false negatives that the 8 eval cases do not exercise | 0.50 | medium |
| P2 | `pit_leak` checks a narrower definition of leakage than `py_backtest` and `py_signals` enforce | 0.50 | medium |
| P3 | The package covers only a small part of what a modeller would want skills for (no skills for backtest, story, interpret, optimisation, sensitivity) | 0.80 | medium |
| P4 | The skills' wording is the cause of at least one eval failure or ambiguity | 0.30 | low |
| P5 | Importing `py_skills_ai` has no side effects beyond module load (no network, no file writes) | 0.75 | medium. Capped: this is a "this is fine" prior. |
| P6 | The two workflows raise opaque errors on empty frames and missing columns, and nothing in the package tests those paths | 0.40 | low |
| P7 | Eval checks are loose enough that a skill can name a function that does not exist and still pass | 0.35 | low |

## Prior updates

Evidence grades: Strong = ran it. Moderate = direct reading of code. Weak = name, size, or plausibility. A Moderate move is at most 0.3. A Weak move is at most 0.1.

| # | Claim | Prior | Posterior | Evidence | Disconfirming observation |
|---|---|---|---|---|---|
| P1 | Hook false negatives outside the 8 cases | 0.50 | **0.90** medium | **Strong.** Executed `host_guard.check` by loading `py_skills_ai/hooks/host_guard.py`. Allowed: `password`, `api-key`, `handler` set to a lambda, `type: "lambda"`, note `AskOmega`, key `api_key ` (trailing space), note `api_key=sk-live`. Refused, so not blind: nested `api_key`, `callback` lambda, `type: "code"`, `Ask Omega` with a space, `Token`. Executed the `pit_leak.check` body (same statements as `hooks/pit_leak.py` lines 8 to 26; scipy was missing so the module import was not used). Allowed: `role: "Predictor"`, `split: "Random"`, `split: "vfold"` with `dated: True`, `dated: "true"`, `dated: 1`. Raised `TypeError` on a tz-aware revision against a naive as-of. Raised `DateParseError` (a `ValueError`) on `revision_date: "not-a-date"`. The 8 cases only send `role: "predictor"`, exact `split: "random"` with `dated is True`, and `api_key` plus `type: "callable"`. | The committed deny cases do fire: future `role: "predictor"` is refused, and `split: "random"` with `dated is True` is refused. Nested `api_key` is refused. The hooks are not empty. |
| P2 | `pit_leak` is narrower than `py_backtest` and `py_signals` | 0.50 | **0.85** medium | **Strong** for the blank. Loaded `py_backtest/vintage_utils.py` via importlib (its only local import is `py_rsample.period_parser`, which needs pandas). `create_vintage_data` on the eval's 40-row frame, `n_revisions=2`, `seed=1`, `noise_cols=["y"]`, cutoff `date.iloc[20]` (2020-01-21): 59 of 80 rows have `as_of_date` after the cutoff, and all 59 still have non-null `x` after the hook's one-column blank of `y`. **Moderate** for the other rules: `pit_leak.check` has no branch for `known_in_advance`, `data_vintage`, or `future_predictors`. Probe events for those three returned `allow: True` with the reason "the revision is visible at the as-of date". `py_backtest.vintage_split.validate_known_in_advance` refuses the outcome, the date, and the as-of column. `VintageCV` defaults `future_predictors="unavailable"` and treats `"first_release"` as not point-in-time. `py_signals.utils.validation._validate_vintage_integrity` requires vintage <= observation date. `py_signals.core.alignment.align` raises `VintageIntegrityError` on that violation. | A predictor whose `revision_date` is after `as_of`, with `role` exactly `predictor` and both timestamps naive (or both aware), is refused. Both-aware `2020-06-01 UTC` vs `2020-01-01 UTC` was refused. The hook is a subset of the library rules, not a contradiction of the one rule it implements. |
| P3 | Coverage is a small slice of modeller skills | 0.80 | **0.90** medium | **Strong.** `list` of `py_skills_ai/skills/` is `vintage_pit_safety` and `mcp_host_usage` only. No skill directory mentions story, interpret, optimise, or sensitivity. `vintage_pit_safety` names `py_backtest.create_vintage_data` and does not name `VintageCV` or `future_predictors`. | One backtest-adjacent skill already exists, so "no backtest skill" was too flat. The posterior stays under 1 because of that file. |
| P4 | Wording causes an eval failure or an ambiguity | 0.30 | **0.20** low on failure, ambiguity separated | **Moderate.** `evals/cases.py` never calls `load_skill`. A wording change cannot fail the 8 cases. The runner has not been executed yet (missing scipy); this row is the reading, and Phase 4 runs the runner. | The failure half is down. The ambiguity is H1, not this row. |
| P5 | Import has no network and no file writes | 0.75 | **0.80** medium | **Moderate.** Search of `py_skills_ai/` for `socket`, `requests`, `urlopen`, `http`, `open(`, `write_text`, `to_csv`, `to_pickle` found no matches. `load_skill` only `read_text`s a `SKILL.md`. | Not yet run under a blocked socket, and not yet run with bytecode and a temp home directory. Dependencies imported by `cases.py` (`py_workflows`, `py_backtest`) were not executed in that probe. Held at 0.80 until that run. |
| P6 | Workflow errors are opaque, and the bad-input paths are untested | 0.40 | **0.20** low on "opaque" | **Moderate.** `fit_forecast.run` raises `ValueError` for horizon, missing columns, a frame no longer than the horizon, and no numeric predictor (`workflows/fit_forecast.py` lines 12 to 29). `recipe_tune.run` raises `ValueError` for the grid shape, unknown keys, folds, `prep`, a missing outcome, no predictor, and an empty training slice (`workflows/recipe_tune.py` lines 23 to 56). Tests cover horizon, prep `full`, grid length, unknown key `trees`, and an empty config. They do not cover an empty frame or a missing column. | The messages name the constraint. "Opaque" does not hold. The untested paths are real and are not a defect if the raise already happens. Dropped as a change. Phase 4 still runs one empty frame and one missing column. |
| P7 | A skill can name a missing function and still pass | 0.35 | **0.65** medium | **Moderate.** `test_load_skill_returns_frontmatter_and_body` checks that the frontmatter contains `name:` and that the body contains `py_signals`. `test_every_listed_skill_path_exists_and_loads` checks the file exists and the body is non-empty. Nothing greps a named function against a package. Move capped at +0.3. | `test_packaging.py` does fail if a `SKILL.md` is missing from package data. That is a file check, not a name check. |

New hypotheses, started at 0.25:

| # | Hypothesis | Start | Posterior | Evidence |
|---|---|---|---|---|
| H1 | The sentence "the workflow does not fit" in `vintage_pit_safety` does not describe `fit_forecast` | 0.25 | **0.55** low | **Moderate.** `fit_forecast.run` calls `pit_check` only when `split == "random"`. It never calls `blank_after_as_of`. The skill text says a future revision is blanked before a fit and that the workflow does not fit. |
| H2 | `host_guard` refuses the string value `code` on any key, which `py_mcp.tools.readers._reject_tree` refuses only when the key is `type` or `kind` | 0.25 | **0.90** high | **Strong.** `host_check({"tool": "list_models", "note": "code"})` returned `allow: False`. Readers source (`py_mcp/tools/readers.py` lines 43 to 58) checks the value only for keys `type` and `kind`. |

Surprise check: P4 and P6 moved down. P3 moved up by less than the inventory slogan, because a backtest-adjacent skill was already there. H2 was not in the priors. The review did not only confirm.

`python -m py_skills_ai.evals` output is filled in during Phase 4, before any fix if the install finishes in time. If the 8 cases pass, P4's failure half goes to 0.05.

## Surviving change set ranked by fitness

`fitness = sum(axis score x weight) - 2 x blast_radius - 1 x evidence_gap + 1.5 x realised_risk`

Weights: F1 x1.2, F2 x1.2, F3 x1.0, F4 x0.8. Each axis and each penalty is 0 to 5.

### Gen 0 seeds (16)

One line: claim, primary axis, seed.

| ID | Claim | Axis | Seed | F1 | F2 | F3 | F4 | blast | gap | realised | fitness |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G0-1 | `blank_after_as_of` blanks only `y`, so later vintages still carry `x` | F2 | prior | 4 | 5 | 2 | 2 | 2 | 1 | 5 | 16.9 |
| G0-2 | Fail closed: role case, shuffled split names, mixed time zones, bad dates, and an allow reason that is true | F1 | prior | 5 | 4 | 2 | 2 | 3 | 1 | 4 | 13.4 |
| G0-3 | Refuse a live callable, secret-key aliases (`password`, `api-key`, trailing space), and `AskOmega` | F2 | prior | 4 | 5 | 1 | 1 | 3 | 0 | 4 | 12.6 |
| G0-4 | Rewrite the two skill bodies from the ambiguous sentences | F1 | prior | 4 | 2 | 3 | 1 | 1 | 1 | 3 | 12.5 |
| G0-5 | Add skills for vintage backtest, story headline safety, and the SHAP raw-path guard | F4 | absence | 3 | 3 | 2 | 5 | 2 | 2 | 3 | 11.7 |
| G0-6 | Grep every dotted name in a skill against the package, and pin `list_items()` | F1 | contract | 4 | 2 | 2 | 1 | 1 | 1 | 2 | 10.0 |
| G0-7 | Teach `pit_leak` the `known_in_advance` outcome ban and `data_vintage > observation_date` | F2 | prior | 3 | 4 | 2 | 3 | 3 | 1 | 2 | 8.8 |
| G0-8 | A `prep_leak` hook for the failures in `tests/test_architecture/test_leakage_guards.py`: prep rows past the training slice, and a non-positive lag | F2 | absence | 3 | 4 | 1 | 3 | 2 | 2 | 1 | 7.3 |
| G0-9 | Subprocess eval with sockets blocked before import | F2 | contract | 1 | 3 | 1 | 1 | 1 | 3 | 0 | 1.6 |
| G0-10 | Always refuse `future_predictors="first_release"` | F2 | prior | 2 | 3 | 1 | 2 | 3 | 2 | 0 | 0.6 |
| G0-11 | Stop refusing the value `code` unless the key is `type` or `kind`, to match the reader tools | F3 | lineage | 1 | 1 | 3 | 0 | 2 | 1 | 0 | 0.4 |
| G0-12 | Scan free-text values for `api_key=` | F2 | prior | 2 | 3 | 0 | 1 | 3 | 2 | 1 | 0.3 |
| G0-13 | Reword workflow errors; the paths are already explicit | F1 | contract | 2 | 1 | 1 | 2 | 2 | 2 | 0 | 0.2 |
| G0-14 | Make `fit_forecast` call `blank_after_as_of` | F2 | prior | 2 | 3 | 1 | 2 | 4 | 2 | 1 | 0.1 |
| G0-15 | Register the hooks in `.claude/settings` | F4 | absence | 1 | 1 | 1 | 2 | 4 | 3 | 0 | -6.0 |
| G0-16 | Skills for optimisation and sensitivity | F4 | absence | n/a | n/a | n/a | n/a | n/a | n/a | n/a | omission |

Arithmetic for the four that matter at the median boundary:

- G0-1: 4*1.2 + 5*1.2 + 2*1 + 2*0.8 = 4.8+6+2+1.6 = 14.4; minus 2*2 minus 1 plus 1.5*5 = 14.4 - 4 - 1 + 7.5 = 16.9
- G0-8: 3*1.2 + 4*1.2 + 1 + 3*0.8 = 3.6+4.8+1+2.4 = 11.8; minus 4 minus 2 plus 1.5 = 7.3
- G0-9: 1*1.2 + 3*1.2 + 1 + 1*0.8 = 6.6; minus 2 minus 3 plus 0 = 1.6
- G0-15: 1*1.2 + 1*1.2 + 1 + 2*0.8 = 5.0; minus 8 minus 3 = -6.0

Median of the 15 scored seeds is the 8th value, 7.3. Cull below 7.3. G0-8 stays.

Best on each axis, all already at or above the median: F1 is G0-2 (5), F2 is G0-1 and G0-3 (5), F3 is G0-4 (3), F4 is G0-5 (5). No culled seed is the unique best on an axis. G0-11 ties F3 at 3 with G0-4 and stays culled.

### Gen 1 mutations

| ID | Mutation | Why it lost or won |
|---|---|---|
| G1-1 | Blank only columns named in a new `columns` argument | The measured bug is the default, which blanks `y` and leaves `x`. A new argument would leave the default wrong. Loses to G0-1. |
| G1-2 | Only casefold `split == "random"`, ignore `vfold` | `vfold` with `dated: True` was allowed. The host hook is the place that can refuse it before a fit. The workflow ignores every split except `random` and still holds out the last horizon, so this is not a second leak inside `fit_forecast`. The hook still needs the wider set. Loses to G0-2. |
| G1-3 | Refuse live callables only, leave `password` allowed | The password allow was observed. Loses to G0-3. |
| G1-4 | Delete "the workflow does not fit" and add nothing | The skill would still not say who blanks predictors. The eval contract (written at implementation, not before this commit) requires `create_vintage_data`, `blank_after_as_of`, and `pit_leak`. A deletion-only edit fails that contract. |
| G1-5 | Ship only the backtest skill | The brief asks for story and interpret as well. F4 drops from 5 to 3. Loses to G0-5. |
| G1-6 | `known_in_advance` only, skip `data_vintage` | Drops the signals rule that was the other half of P2. Loses to G0-7. |

No Gen 1 mutation beat its parent.

### Gen 2 crossovers (the survivors)

Same root cause merged. Re-scored as one change, not as a sum of parent fitnesses.

| Rank | ID | Change | Fitness |
|---|---|---|---|
| 1 | S1 | One `pit_leak` change: blank every column except the observation date and `as_of_date` on later vintages; fail closed on role case, shuffled splits, mixed zones, and bad dates; refuse a `known_in_advance` name that is the outcome, the date, or the as-of column; refuse `data_vintage` after `observation_date`; allow reason states what was checked | **17.9** |
| 2 | S3 | Three new skills, dotted-name grep test, pinned `list_items()`, and a bounded wording search over the two existing skills | **14.9** |
| 3 | S2 | `host_guard` refuses a live callable, the secret-key aliases measured above, and `AskOmega` with no separator | **12.6** |
| 4 | S4 | `prep_leak` hook plus one allow eval and one near-miss deny eval | **7.3** |

S1 arithmetic: F1=5, F2=5, F3=3, F4=3. Sum = 6 + 6 + 3 + 2.4 = 17.4. blast 3 (public `run_hook` results change; the random-fold reason string stays, because chapter 105 prints it). gap 1. realised 5. 17.4 - 6 - 1 + 7.5 = 17.9.

S3 arithmetic: F1=4, F2=3, F3=3, F4=5. Sum = 4.8 + 3.6 + 3 + 4 = 15.4. blast 2 (new files; `load_skill("vintage_pit_safety")` still works). gap 1. realised 3. 15.4 - 4 - 1 + 4.5 = 14.9.

S2 is G0-3 unchanged: 12.6. Different root cause from S1 (host payload, not vintage dates).

S4 is G0-8 unchanged: 7.3. Different root cause (recipe prep scope). `step_lag` does not reject a non-positive lag (`PreparedStepLag.bake` calls `Series.shift`). `test_leakage_guards.py` asserts a positive lag is NaN at the start and that normalization stats come from the training rows. The hook refuses `prep="full"`, `prep_rows > train_rows`, a non-positive lag, and scaling a column list that contains the outcome. It does not fit.

Deliberate omissions kept (not implemented):

- O1. No skill for optimisation or sensitivity. SW10 may change those APIs. Proposed titles go in the textbook-impact note.
- O2. Do not teach `fit_forecast` to blank vintages. It is a temporal holdout of the last horizon. The skill text will say who blanks and who refuses. Do not refuse `future_predictors="first_release"` inside the hook: `VintageCV` accepts it and warns. Say that in the backtest skill. Do not scan free-text notes for secrets. Do not stop refusing the value `code`. Do not edit `.claude/settings` or any textbook file.

GEPA trace: not run in this commit. Budget when S3 is implemented: at most 3 rounds, 3 candidates each, scored by how many wording evals pass, incumbent kept, stop when a round does not raise the pass count. The trace is appended under Calibration after the run. The `SKILL.md` files will not contain the trace.

Stopped at Gen 2. S1 at 17.9 is the best. A further generation would restate S1.

## Culled candidates

| ID | Fitness | Why it stays out |
|---|---|---|
| G0-9 | 1.6 | Run as a Phase 4 falsifier for P5. If it passes on unchanged code, it is a status-quo check, not a change. The existing socket monkeypatch in `test_run_evals_passes_eight_cases_and_does_not_open_a_socket` stays. |
| G0-10 | 0.6 | `"first_release"` is a legal `VintageCV` setting. Refusing it would be stricter than the library. The skill states that it is not point-in-time. |
| G0-11 | 0.4 | Loosening the `code` value check would allow a payload the hook docstring says to refuse. H2 is recorded and left. |
| G0-12 | 0.3 | A note that mentions `api_key` is not a secret field. The measured allows that are keys (`password`, `api-key`) are in S2. |
| G0-13 | 0.2 | The `ValueError` text already names the constraint. A test that only restates it would pass before the change. |
| G0-14 | 0.1 | High blast: `fit_forecast` would start returning a vintage frame instead of a holdout fit. O2. |
| G0-15 | -6.0 | `.claude/settings` is outside this workstream. Chapter 105 already says these hooks are not Claude Code hooks. |
| G0-16 | omission | O1. Titles only, in the impact note. |
| G1-1 through G1-6 | below their parents | Narrower than a measured bug, or they drop a skill the brief asked for. |

Also dropped as status quo, not as a scored seed: `recipe_tune` applying each grid config (fixed in #572, covered by `tests/test_skills_ai/test_recipe_tune_grid.py`). `split` values other than `"random"` on `fit_forecast` are ignored and the function still holds out the last horizon. That is surprising and it is not leakage. Left alone.

## Wording search trace

Scored on two checks. Vintage body must contain `create_vintage_data`, `blank_after_as_of`, and `pit_leak`, and must not contain `the workflow does not fit`. MCP body must contain `host_guard`, `limit`, and `tool`, and must not contain `registered model id`. Pass count is 0, 1, or 2. The incumbent is kept on a tie.

| Candidate | Pass | Vintage | MCP |
|---|---|---|---|
| Incumbent (files before the edit) | 0 | fail (the bad sentence is present; `blank_after_as_of` and `pit_leak` are absent) | fail (`registered model id` is present; `limit` is absent) |
| R1-A vintage text only | 1 | pass | fail |
| R1-B mcp text only | 1 | fail | pass |
| R1-C both | 2 | pass | pass |
| R2-A relabel "Positive case" to "Pass" | 2 | pass | pass |
| R2-B "plain JSON values" | 2 | pass | pass |
| R2-C one extra vintage sentence | 2 | pass | pass |

Round 1 best is 2. Round 2 gain is 0. Stop. Kept R1-C. That text is what landed in the two `SKILL.md` files. The files do not mention the search.

## Calibration statement

- Seen directly: the host_guard allow/refuse table; the pit_leak allow/raise table; 59 later rows of `x` left non-null before the blank change, and 0 after it; `python -m py_skills_ai.evals` printed `8 passed, 0 failed` before any fix and `20 passed, 0 failed` after; a subprocess that replaced `socket.socket` before import printed `20 passed 0 failed` and created no file in a temp cwd; empty-frame and missing-column workflow calls raised the `ValueError` texts already in the source (`the frame must be longer than the horizon`, `frame must contain the date column and the outcome`, `the training slice is empty`, `frame must contain the outcome`); `VintageCV` with `known_in_advance=["y"]` and `outcome_col="y"` raised `known_in_advance must list predictor columns only; got 'y' (outcome column)`; `ModelStory.relationships_to_dataframe` on an object with `_relationships is None` raised `RuntimeError: Call analyze_relationships() before relationships_to_dataframe()`; `linear_reg` `explain` with shap missing raised `ImportError: SHAP package not installed. Install with: pip install shap>=0.43.0`; `pytest tests/test_skills_ai` 46 passed; `pytest tests/test_architecture` 298 passed, 4 skipped; `mypy py_skills_ai` no issues after the callable and method-assign annotations; `mkdocs build --strict --config-file textbook/mkdocs.yml` exit 0.
- Inferred: the three new skills stay true only as long as those symbols keep the signatures read on this `main`. SW2 can change `VintageCV`. SW11 re-checks the skills. The shap install line in the `ImportError` (`shap>=0.43.0`) is behind `pyproject.toml` (`shap>=0.49.1`). That file is `py_interpret`, which this workstream does not own.
- Could not verify: a raw-path `arima_reg` fit raising `NotImplementedError` from `explain`. The guard text was read in `py_interpret/shap_engine.py` and `explain_plot` calls `self.explain`. No arima fit was run. `host_guard` still allows a secret written inside a free-text note (`note: api_key=sk-live`). That candidate was culled.
- Least-confident finding: H1, now resolved in the file but still the softest reading. The old sentence can be read as "a caller who stops on the hook does not fit", which was already true. The new sentence names `blank_after_as_of` and `pit_leak` so that reading is not required. Posterior on the failure half of P4: 0.30 -> 0.05 (Strong: the 8 cases passed before any wording edit, and no case loaded a skill).
- P5: 0.80 -> 0.95 (Strong: socket blocked before import, evals passed, cwd empty). P6 stays 0.20. The messages were specific when run. P7: 0.65 -> 0.90 for the old suite (Strong: the dotted-name test is what fails a missing function; the old tests did not). Priors P1 and P2 were supported. P3 moved 0.80 -> 0.90, not to 1, because `vintage_pit_safety` was already a backtest-adjacent note. P4's failure half and P6's "opaque" half were not supported.
