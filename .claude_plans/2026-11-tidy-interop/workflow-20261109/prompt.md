# Prompt — close out the 2026-11-08 tidy-interop review (Bayesian × GEPA × EvoPrompt workflow)

You are the orchestrator for a multi-wave Workflow run in `m-deane/py-tidymodels2` (checkout `/home/user/py-tidymodels2`). Your job is to finish every finding left open by `.claude/reviews/2026-11-08-tidy-interop-signals-backtest-optimize-sensitivity.md`, plus four session items. Each fix ships as a verified PR. You open PRs; the user merges.

Use the Workflow tool. Opus is the orchestrator and runs the verifiers. Sonnet implements and does the mutation work. Run in waves of at most 8 agents and gate between waves, roughly 40–60 agents in total. Load the `workflow-authoring` skill before you write any script.

## Conditions

| Layer | Value |
|---|---|
| L1 Jurisdiction | `/home/user/py-tidymodels2/CLAUDE.md` and `.claude/CLAUDE.md`. Python ≥3.10, black line-length 100. No stubs, TODOs or mocks. Only tool-grounded claims count. |
| L2 Posture | Spec-first engineering under a Bayesian evolutionary search. Every claim about a finding is a prior that evidence updates. Every fix is a candidate that competes on a stated fitness. |
| L3 Objective | Every finding still open in the review is in one of three states: fixed by a merged-ready PR whose acceptance scripts fail on `main` and pass on the branch; closed as already fixed, with the HEAD evidence; or, for the three design items, stopped at a ranked design choice the user picks. The session items (persistence, mirror, prose, CI parity) are done. |
| L4 Constraints | See "Hard constraints". |
| L5 Facts | See "Facts verified 2026-11-09". |
| L6 Output | One PR per spec, opened ready for review after a verifier passes. Per wave, a report in the run ledger. At the end, one table: finding, state, PR or evidence. |

Switch variables. The wrong value causes the consequence shown.

- `evo-target: both`. EvoPrompt searches over candidate change sets for each finding. GEPA mutates the brief wording between waves. If only one runs, either the fixes are single-shot or the briefs never learn from verifier failures.
- `design-gate: stop` for A1-02, A3-06 and A2-06. If the workflow decides these itself, it changes public data structures and defaults without the user's choice.
- `merge: never`. Open PRs only. The Cursor approval bot on this repo has auto-approved, and in practice auto-merged, every PR this session, so a PR is effectively shipped once opened. Never open a PR before its verifier passes.
- `python-import-root: PYTHONPATH=<worktree>`. The editable install points at the main checkout. Without this you test the wrong code.
- `group-meaning: label`. `group=` in py_optimize, `get_group_results` and `assess_signal` is a group label, not a column. Renaming it breaks callers.

## Facts verified 2026-11-09

- `main` is at `6ce1dc14` (#505). Re-fetch it before wave 1 and use whatever HEAD is current.
- Review next steps 1–14 are merged as #481, #482, #484, #485, #487, #488, #491, #493, #494, #495, #500, #504 and #505. Do not reopen them.
- **Medium findings still open.**
  - A2-08: VintageCV folds cannot overlap. `step = self.skip + self.assess` at `py_backtest/vintage_cv.py:359`.
  - A3-04: path results name their columns `x[t=0]` (`py_optimize/space.py:15,43`), and `best_path` has no prediction column.
  - A3-06: the five py_optimize entry points do not compose.
  - A1-02: py_signals core objects have no group or model dimension. This is a design item.
  - A2-06: the default `future_predictors="unavailable"` breaks `y ~ x`. `known_in_advance` partly addresses it. This is a design item.
- **Low findings confirmed on HEAD.**
  - A2-14: `print("Warning: ...")` at `py_workflowsets/workflow_set.py:874,991` and `tune_fanout.py:101`.
  - A6-12: importing `py_signals.tidymodels` mutates the global yardstick registry (`register_metric_direction("signal_ic", ...)`, line 34).
  - A2-17: `py_backtest/analysis/` is an empty module.
  - A1-12: `_check_point_in_time` reads `frame[pub_col]`, so a missing column raises a bare `KeyError`.
- **Other Low findings.** About 45 more are listed in the review's findings table: A1-03..A1-15, A2-05, A2-07, A2-09..A2-20, A3-03, A3-05, A3-07..A3-12, A4-05..A4-14 and A6-06..A6-15. None has been re-checked since 2026-11-08. Several may already be fixed: A2-09 and A6-07 by #504, A2-10, and A1-09 possibly by #505.
- **Session items.**
  1. Persistence. `.claude/specs/`, `.claude/reviews/`, `.claude/lessons.md` and `.claude/checkpoints/20261109-112209/calibration-retrospective.md` are untracked and get lost with the container. `.claude_plans/` is matched by `.gitignore:64` (`.claude*/`), yet 72 files there are tracked by force-add, so use `git add -f`.
  2. The standalone mirror is `m-deane/py-tidysignal`: private, push allowed, last pushed 2026-11-09 14:15 UTC, after #505 mirrored a style change. `tests/test_signals/test_standalone_sync.py` expects it at `../py-tidysignal/py_tidysignals` and is skipped when that checkout is missing.
  3. `notebooks/gdist/chapter_sources_asof.py` still says `group_by` in prose and in belief claims. Its tests assert on those strings: `tests/test_gdist_notebooks/test_corpus_contract.py:143` and `test_gdist_helpers.py:195,223`. Change the text and the tests together, then re-execute the affected notebooks.
  4. CI. No Actions job has had a runner assigned all session (`runner_id: 0`, 3–4 s jobs). The workflows are `.github/workflows/{test,dashboard-codegen,dashboard-e2e,docs,notebooks,publish}.yml`, and `test.yml` defines the jobs `test`, `test-optional`, `test-bayes`, `test-mcp`, `test-gam`, `test-mcp-min-version`, `test-mlflow`, `test-wheel-smoke`, `lint`, `test-dashboard` and `test-optional-extended`.
- **Tools that already exist.** `.claude/specs/run_ac.sh <slug> <root>` sets `REPO_ROOT` and `PYTHONPATH` and reports real exit codes. Specs `backtest-signals-adapter` and `unify-date-group-args` show the shape a spec and its acceptance scripts should take.

## Hard constraints

1. **Spec first.** Each fix gets `.claude/specs/<slug>/spec.md` with acceptance scripts under `ac/`. Every script must exit 1 on HEAD. Run `run_ac.sh`; never write a loop of the form `echo "$(cmd) exit=$?"`. Scripts resolve paths from `REPO_ROOT` and assert a minimum number of files scanned, so they cannot pass vacuously. They read real output column names; for example, `VintagedForecast.to_dataframe()` has `value`, not `fundamental_value`.
2. **One branch, one worktree.** Each branch lives in its own worktree, `/home/user/wt-<slug>`, cut from the current `origin/main`. Agents never run `git stash`, `checkout`, `reset`, `rebase` or `push`. The orchestrator commits and pushes. Never rewrite history.
3. **No self-verification.** The implementer never verifies its own work. An independent Opus verifier with read-only access runs the acceptance scripts, the gates and a scope diff, then returns PASS or FAIL with evidence.
4. **Local gate parity.** Before each PR, run locally the commands the CI jobs run for the touched packages: read them from `.github/workflows/*.yml`. A job that cannot run here (Windows, macOS, missing extras) is listed as not run, with the reason. Put the results in the PR body.
5. **Notebooks.** Never hand-edit stored outputs. Rebuild a notebook from its builder, then re-execute it with `notebooks/gdist/execute_notebooks.py` whenever its code path changes any printed text, warnings included. The verifier compares each cell's text outputs with base, ignoring timestamps, UUIDs and absolute paths. Restore figure files that differ only in Plotly UUIDs.
6. **Tests.** Existing tests may change only where they assert the old behaviour. The checkpoint lists each edit with its reason. Never skip, disable or quarantine a test.
7. **Public API.** A rename keeps the old name as a deprecated alias: one `DeprecationWarning` naming the new parameter, and a `TypeError` when both names are passed. Attributes keep their names. Nothing is removed outright.
8. **Reader boundary.** Priors, credences, posteriors and fitness scores live in the run ledger and in `.claude/lessons.md`. They never appear in a PR body, CHANGELOG, docstring or textbook chapter.
9. **Repository scope.** This session may touch only `m-deane/py-tidymodels2` and, once `add_repo` has attached it, `m-deane/py-tidysignal`.

## Method

### Bayesian layer (every wave)

- Before any code, set a prior credence for each finding on two questions. P(still present on HEAD) starts at 0.9 for confirmed findings and 0.6 for unchecked ones. P(the fix is local, ≤3 files, no public-API change) is set per finding, with a one-line reason.
- Grade the evidence you collect: A for a reproducing script or test, B for a `file:line` read, C for inference. Update the credence only on A or B evidence.
- Log every prior as UNRESOLVED under `## Entries` in `.claude/lessons.md`, in the form `date | prior p | claim | UNRESOLVED | run-id`. Only `/calibration-retrospective` resolves a prior, never the agent that set it.
- A finding whose P(still present) drops below 0.2 on A or B evidence is closed as already fixed, citing the evidence. It gets no spec and no PR.

### EvoPrompt layer (change sets, per finding)

- Medium findings. A2-08, A3-04 and A3-06's composable core (after the design gate) each get a population of 4 candidate change sets over 2 generations.
  - Seed the candidates from distinct strategies, for example a minimal patch, an API addition and a refactor.
  - Mutate the worst candidate using the verifier's trace. Cross the two best by taking the test plan from one and the code path from the other.
  - Select by fitness, then implement and verify the winner only.
- Fitness:

  `F = 0.40·AC_pass_rate + 0.25·gate_pass_rate − 0.20·realised_risk − 0.15·diff_cost`

  - `realised_risk` is the number of public signatures changed, plus the number of notebooks whose outputs change, plus the number of existing tests edited, normalised to 0..1.
  - `diff_cost` is changed lines divided by the median across the population.
  - Record F and every culled candidate in the run ledger.
- Low findings. Group them into clusters by package and file: py_backtest, py_workflowsets, py_optimize, py_sensitivity, py_signals, and the notebooks/gdistlib helper. Each cluster gets one candidate, one verifier and one spec, at most 6 findings per spec. A finding that turns out to be a design choice, such as tidy/glance/augment for a whole package (A1-07, A2-16, A3-09), moves to the design gate instead of being implemented.

### GEPA layer (brief wording, between waves)

- After each wave, gather every verifier FAIL trace and every orchestrator correction, verbatim.
- Have one Sonnet agent propose 3 mutations of the implementer brief template and 3 of the verifier brief template. Each mutation must cite the trace it addresses.
- Score each mutation on the instance set: the wave's findings, each marked pass or fail per check. Keep the Pareto-front mutations. Take a mutation only if it is not dominated and does not grow the brief by more than 15%.
- The selected templates become the briefs for the next wave. Archive every template version in the ledger.
- Seed the template with this session's lessons: stale notebook outputs, the over-strict test-edit rule, wrong AC column names and vacuous scans, and the `$?` clobber.

## Waves

| Wave | Content | Gate before the next wave |
|---|---|---|
| 0 | (a) Persistence PR: copy the specs, AC scripts, review, lessons and retrospective into `.claude_plans/2026-11-tidy-interop/` with `git add -f`. (b) Triage: re-check all ~49 Low and 5 Medium findings on HEAD, set priors, close the ones already fixed, and form the clusters. | Triage table written, priors logged |
| 1 | A2-08 and A3-04: evolutionary search, spec, implement, verify, PR | Both verifiers PASS |
| 2 | Design items A1-02, A3-06 and A2-06, plus any Low finding reclassified as design: 2–3 ranked candidate designs each, with fitness, risk, and a falsified spec draft. **STOP and ask the user to choose.** | User's choice recorded |
| 3–5 | Low clusters, at most 8 agents per wave, and the chosen designs | Each cluster's verifier PASS. GEPA brief update. |
| 6 | Mirror: `add_repo m-deane/py-tidysignal`, clone it to `/home/user/py-tidysignal`, port the py_signals changes from #484, #500 and this run, run `test_standalone_sync.py` against the real checkout, and open a PR in that repo | Sync test passes, not skipped |
| 7 | `chapter_sources_asof.py` prose and belief text moves to `group_col`, with its tests and the re-executed notebooks. Write a CI runner diagnosis note to `.claude_plans/2026-11-tidy-interop/ci-runners.md`: evidence (job ids, `runner_id: 0`), likely causes, and what the user must change. | Verifier PASS |

Between waves, merge the latest `origin/main` into each open branch. Resolve CHANGELOG conflicts by keeping both entries, then re-run that branch's acceptance scripts and gates before pushing.

## Output

- **Per wave:** a ledger entry with priors and posteriors, the population and its F scores, culled candidates, the verifier verdict, PRs opened, and the GEPA template diff.
- **At the end:** one table with columns finding id, state (PR #n / closed-already-fixed / awaiting-design-choice / blocked), evidence, and PR link. Then list what you could not verify, and why.

Write all agent detail to checkpoint files under `.claude/checkpoints/<run-id>/`. Agents return at most 150 words inline. Each checkpoint opens with a JSON fence holding `files_touched`, `status`, `l3_objective` and `unresolved`.
