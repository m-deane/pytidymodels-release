# [HIGH-RISK] Close out the py_signals absorption: real-browser run, Space image, history import, cointegration, residual failures

## Risk Tier
HIGH-RISK · Tier C (supervised)
Suggested execution mode: single-with-verify, item by item in the order given in **Task**. Items 5 and 6 are independent and may run as a two-agent `/sprint`.
Irreversible step(s):
- git history import (filter-repo + subtree) → confirm first;
- any commit or push → confirm first;
- Space redeploy → confirm first;
- archiving the GitHub repo `m-deane/py-tidysignal` → the user does this, never you.

## Role
You are a senior Python + React + release engineer on py-tidymodels (Python port of R tidymodels, v1.0.2). Posture: **implementation and verification**. Deliver complete fixes with tests and no stubs or TODOs. Follow both `CLAUDE.md` files exactly.

## Objective (Definition of Done)
Done = every item in the OPEN list of `.claude_plans/tidysignal_absorption_2026-10-24/implementation_log.md` is either closed with command output saved to that log, or recorded as still OPEN with the exact command and the reason.

## Context (Stack & Jurisdiction)
**Project:** `/Users/mac/Desktop/py-tidymodels/py-tidymodels2`. `py_signals` (absorbed from `/Users/mac/Desktop/py-tidymodels/py-tidysignal`, distribution `py-tidysignals` 0.6.1) was copied in on 2026-10-25 and wired into a dashboard Signals tab. Nothing is committed.
**Stack:** Python 3.10–3.12 (venv `py-tidymodels2/` at the repo root, Python 3.12), numpy <2; FastAPI backend (`react-dashboard/backend/`), React 19 + Vite + TS + Playwright (`react-dashboard/frontend/`); HF Docker Space via `react-dashboard/deploy/`.
**Key paths:** `py_signals/`, `tests/test_signals/`, `react-dashboard/backend/{api/routes/signals.py,services/signals_service.py,services/signals_serializer.py}`, `react-dashboard/frontend/{e2e/signals.spec.ts,src/features/dashboard/Signals*.tsx,src/api/signals.ts}`, `react-dashboard/tests/{test_signals_route.py,signals_fixture.py}`.

## Grounding Facts (read first)
- `.claude_plans/tidysignal_absorption_2026-10-24/implementation_log.md`: what was built, which priors are confirmed, and the OPEN list. Update it; do not duplicate it.
- `_md/tidysignal_absorption_design_2026-10-24.md` §3 (repo transition, overlaps) and §9: the spec. Implement it; do not redesign it.
- `react-dashboard/frontend/playwright.config.ts`: starts uvicorn on 8010 and Vite on 5174 using `python` from `PATH`. Put the venv's `bin` first on `PATH` and set `PYTHONPATH` to the repo root.
- `react-dashboard/frontend/e2e/signals.spec.ts`: written and type-checked, never run (the sandbox refused to bind a port).
- `/tmp/claude-501/final_gate.txt` may be gone; the failing list is: 5 in `tests/test_architecture/test_conformal_validity.py`, 5 in `tests/test_workflowsets/test_flatten_folds_w2.py`, 2 in `test_nested_evaluate_parallel.py`, 1 each in `test_nested_n_jobs_forwarding.py`, `test_supervised_selection_fix.py`, `test_workflowset_conformal.py`. Twelve raised `PermissionError` in joblib's loky `_check_system_limits`; three are unexplained.
- Vitest failures with a working `localStorage` (`NODE_OPTIONS=--localstorage-file=$TMPDIR/ls.db npx vitest run`): `CompareProfiler.test.tsx` (1), `variableShortlistPanel.test.tsx` (1), `recommendPanel.test.tsx` (3). tsc also reports a pre-existing casing clash between `CompareProfiler.ts` and `compareProfiler.ts`.
- Cointegration: `py_signals/analysis/validation.py::test_cointegration` (Engle-Granger with an I(1) pre-check via `adfuller`) versus `py_parsnip/engines/statsmodels_vecm.py` (Johansen). They answer different questions.

## Tools, Resources & Switch Variables
Tools: `git`, `git filter-repo` (install with `pip install git-filter-repo` into a scratch venv if missing), `docker`, `npx playwright`, `npx vitest`, `pytest -p no:rerunfailures`, `gh` (read-only).
Gate commands:
- `cd react-dashboard/frontend && PATH=$PWD/../../py-tidymodels2/bin:$PATH PYTHONPATH=$PWD/../.. SIGNALS_FIXTURE_DIR=<dir> npx playwright test e2e/signals.spec.ts --project=chromium`
- `docker build -f react-dashboard/deploy/Dockerfile -t pytm-dash-check .` (repo root)
- `pytest tests/test_workflowsets tests/test_architecture/test_conformal_validity.py -m "not slow" -q -p no:rerunfailures`

Bayesian conditioning (for you; never in deliverables). Update beliefs only on graded evidence: OBSERVED (you ran it) about 10:1; INFERRED-direct (unambiguous reading) about 3:1; INFERRED-weak (plausibility) about 1.5:1 and it never moves a belief alone. Cap "this will work" claims at 0.75 until observed.

| id | prior | value | falsified if |
|---|---|---|---|
| C1 | the Playwright spec passes on first run | 0.40 | any assertion or timeout fails |
| C2 | the Space image runs the signals calls with no pip additions (was I6) | 0.65 | an import or route call fails in the built image |
| C3 | the 15 non-sandbox failures are all environmental | 0.60 | any fails outside the sandbox on a clean checkout of `HEAD` |
| C4 | the 5 vitest failures pre-exist on `HEAD` | 0.75 | any passes on a clean `HEAD` worktree |
| C5 | tidysignal's Engle-Granger can share one helper with the repo without changing results | 0.30 | any parity case differs by more than 1e-6 |

Log one disconfirming observation per prior, or what you searched for and found nothing. If every prior is confirmed with no surprise, say so; it is suspicious.

Switch variables:
- history-import: `filter-repo` on a **fresh clone** of py-tidysignal, then `git subtree add --prefix=py_signals`, after the user confirms — wrong value (filter-repo on the original, or a plain re-copy) → destroys history or leaves two competing `py_signals/` trees.
- subtree-prefix: `py_signals` with the already-present directory moved aside on a scratch branch — wrong value (importing over the existing directory) → merge conflicts on every file and a silent loss of the 2026-10-25 edits (3.10 gate, `__test__` flags, yardstick calls, `tidymodels.py`).
- cointegration: keep tidysignal's `test_cointegration` public API; extract only the shared `adfuller` pre-check into a private helper if parity holds, otherwise record "no shared helper" — wrong value (replacing it with the VECM/Johansen path) → changes the statistic that `assess_signal` reports.
- sandbox: tests that fail with `PermissionError` are re-run with the sandbox off; a failure that remains is a real finding — wrong value (accepting the sandbox explanation without a re-run) → real regressions hidden.
- autonomy: Tier C items need confirmation; everything else proceeds without asking.

## Task
Work through seven items in order, saving command output to the log after each.
1. **Playwright.** Start from a clean `PATH` (venv first). Build the fixtures with `react-dashboard/tests/signals_fixture.py`. Run the spec. Fix what it finds in `SignalsTab.tsx`, `SignalsCharts.tsx` or the spec, never by weakening an assertion. Check the Spatial Hub test by opening `/` and finding the Signals station.
2. **Space image.** Build the image, run it with the backend entry point, and call `POST /api/signals/datasets`, `/run` and `GET /api/signals/figure/{job_id}/divergence_heatmap` with the fixture tables. Do not add shap, seaborn or kaleido. Do not deploy.
3. **History.** Ask the user to confirm. On yes: clone py-tidysignal to a scratch folder, run `git filter-repo --path py_tidysignals/ --path tests/ --path-rename py_tidysignals/:py_signals/ --path-rename tests/:tests/test_signals/` on the clone, move the current `py_signals/` and `tests/test_signals/` to a scratch branch, `git subtree add` the clone, then re-apply the 2026-10-25 edits from the scratch copy and show that `pytest tests/test_signals -q` matches the pre-import count (about 1,600 passed). Do not push.
4. **Cointegration.** Decide with a seeded parity test (three seeds, tolerance 1e-6) before changing anything. Record the decision either way.
5. **Failures.** Re-run the 15 listed tests with the sandbox off. For each remaining failure, check out `HEAD` into a clean `git worktree`, run the same test there, and attribute it to this change or to the baseline. Fix only failures this change caused.
6. **Vitest.** Run the 5 failing tests on a clean `HEAD` worktree. Fix only those that pass there and fail here.
7. **Archive.** Draft the README pointer text for the old repo and hand it to the user; the user archives the repo.

## Constraints (hard)
- Never use mock data or stubbed backends (`.claude/CLAUDE.md`). Fixtures come from `_md/__data/generate_distillate_quantamentals.py --fast --seed 42 --end-date 2026-10-23 --out-dir <tmp>`.
- Write plans and progress only to `.claude_plans/`; tests only under `tests/` or `react-dashboard/tests/`; never touch `reference/` or `*.egg-info`.
- Run the backend with `UPLOAD_DIR`, `RESULTS_DIR` and `WORKFLOWS_DIR` pointing at a temp folder; it otherwise writes `./uploads` and `./results` under `react-dashboard/backend/`. Open `TestClient` as `with TestClient(app) as client:`.
- The working tree holds uncommitted work from this and other sessions. Stage nothing; never `git add -A`, `stash`, `reset` or `checkout --` other paths. Use `git worktree add` for baselines.
- Do not commit, push, deploy to the Space, or archive the GitHub repo.
- Do not invoke `/launch-agent-team` for parallel work; use `/sprint` (C-1). Do not treat `/run-workflow-orchestrator` as a parallel-agent runner.
- Reader boundary: priors, credences, switch variables and evidence grades in this prompt condition the run. Code, docs, CHANGELOG, UI text and the README pointer never mention them.

## Success Criteria
1. `e2e/signals.spec.ts` passes on chromium, or the log records the failing assertion and its fix status.
2. The built Space image answers the three signals calls with finite divergences and a Plotly figure that has traces; image build output is saved.
3. `pytest tests/test_workflowsets tests/test_architecture/test_conformal_validity.py -m "not slow" -q -p no:rerunfailures` has no failure that also passes on a clean `HEAD`.
4. The 5 vitest failures are each labelled "pre-existing" (fails on `HEAD`) or "regression" (fixed).
5. The cointegration decision is recorded with parity numbers.
6. `pytest tests/test_signals tests/test_architecture -m "not slow" -q -p no:rerunfailures` passes after any history import.

## Verification (tool-grounded)
(1) the three gate commands above, with output saved in the log  (2) `git worktree list` shows the baseline worktrees and `git worktree remove` cleaned them up  (3) `git log --oneline -- py_signals | wc -l` is about 99 after the history import (OBSERVED count recorded; if you skip the import, record "not run")  (4) `grep -rn py_tidysignals py_signals tests/test_signals react-dashboard` is empty.
Self-assessment without tool output does not count as done.

## Examples
Input: `PermissionError: [Errno 1] Operation not permitted` from `joblib/externals/loky/process_executor.py:_check_system_limits` in `test_flatten_folds_w2.py`.
Expected output: re-run with the sandbox off; if it passes, log "environmental (sandbox)"; if it still fails, check out `HEAD` into a worktree and run it there before deciding who owns the failure.

Input: `test_cointegration` on a seeded pair of I(1) series gives statistic -3.12 in tidysignal and -3.12 through a shared helper.
Expected output: parity within 1e-6 on three seeds, so extract the pre-check helper and keep the public function unchanged; otherwise log "no shared helper" with the differing numbers.

## Deliverables
- Fixes (if any) with their tests, and the updated `implementation_log.md` (per item: commands, pass/fail counts, prior updates, OPEN items).
- The README pointer text for the archived repo.
- Confirmation that the Verification commands passed, and a list of what is still OPEN with exact commands.
- If run as `/sprint`: each agent writes `.claude/checkpoints/{id}/{agent}.md` first; inline return ≤150 words.

## Execution & Routing
Run this prompt as single-with-verify, one item at a time; items 5 and 6 may run as a two-agent `/sprint` (agent A owns `tests/`, agent B owns `react-dashboard/frontend/`).
Parallel agents → `/sprint` (checkpoints), then `/retry` / `/run-resume` on timeout. Not `/launch-agent-team`.
Fixed gated path → `/compose {recipe}`. Sequential multi-phase → `/run-workflow-orchestrator` (not parallel).
"Success looks like" is success criteria, not a session goal. Wave 3+ → `/context-budget`.
