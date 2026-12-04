# Filofax projects — dashboard desirability and end-to-end

Branch: `filofax/pt2-dashboard-desirability-e2e-2026-12-02`
Base: `origin/main` at `3d786655` (style: black-format eight test_signals files, #601).
Local `main` at the start of this run was `1bd554c5`, one commit behind. The branch was cut from the fetched tip.

## What the leaderboard already supported

Measured on `3d786655` before any edit. Confidence: high (read from that tree).

The Model Comparison leaderboard already had an opt-in Derringer-Suich column:

- Toggle state and the server fetch: `react-dashboard/frontend/src/features/leaderboard/ModelLeaderboard.tsx:166` and `:232-260`. Turning Desirability on POSTed observed min/max bounds. RMSE and MAE were minimise, R² was maximise (`:173-184`, `:193-196`). A grouped run also sent each series its own bounds (`:197-202`, `leaderboardTypes.ts:453-471`).
- The column and the rank cards rendered the server number: `ModelLeaderboard.tsx:390-412` and `:711-723`. The **#** column stayed on the primary metric (`buildLeaderboardRows`, `leaderboardTypes.ts:371-403`). A run without `rankingContract === 'provenance-v1'` showed no rank at all (`ModelLeaderboard.tsx:305-307`).
- The client types and POST helper: `react-dashboard/frontend/src/api/leaderboardScoring.ts:17-37` and `:108-116`. `goal` was `'minimize' | 'maximize'`. `weights` was already on the request type and was not sent by the UI.
- Bounds helper: `leaderboardTypes.ts:427-445` (`observedDesirabilityTargets`).
- Unit and component tests already covered the POST of observed bounds and the 404 hide: `leaderboardScoring.test.ts`, `leaderboardScoringUI.test.tsx`.
- The API route accepts only those two goals: `react-dashboard/backend/api/routes/results.py:2190-2194`. A nominal target peak is implemented in `py_recipes/selection/desirability.py:23-44` and is rejected by both the route and `WorkflowSetResults.desirability`.

### The gap

A user could not set per-metric goal, bounds, or weight, and could not choose a target (a peak between the bounds). The composite did not change the rank. Playwright already had many specs, including a compare-tab desirability check on a refinery fit (`e2e/compare-fit.spec.ts`), and no spec that walked fit, then forecast, then the leaderboard on a fixture.

## What changed

User-defined ramps live in the leaderboard UI. Minimise and maximise edits, including weight and exponent, are posted to the existing desirability route. A target goal is scored in the browser with the same ramp as `derringer_desirability`, because posting it would be a 400 and the backend contract was out of scope. While Desirability is on, the **#** column ranks by the composite (higher is better), restarting inside each group, including when the stored primary-metric rank is withheld. Until the user edits a field, grouped runs still send per-group observed bounds. **Use observed bounds** restores that.

Files:

- `react-dashboard/frontend/src/features/leaderboard/desirabilityScore.ts` — ramp, geometric mean, draft parsing, rank.
- `react-dashboard/frontend/src/features/leaderboard/DesirabilityEditor.tsx` — goal, low, high, target, weight, exponent.
- `react-dashboard/frontend/src/features/leaderboard/ModelLeaderboard.tsx` — editor, request, rank.
- `react-dashboard/frontend/src/api/leaderboardScoring.ts` — comment that `target` is not sent.
- `react-dashboard/frontend/src/features/leaderboard/__tests__/desirabilityScore.test.ts`
- `react-dashboard/frontend/src/features/leaderboard/__tests__/leaderboardScoringUI.test.tsx`
- `react-dashboard/frontend/e2e/fit-forecast-leaderboard.spec.ts` — `mini_ts.csv`, two naive models, `y ~ 1`, forecast, then a target-goal rank.
- `react-dashboard/docs/desirability-and-e2e.md`

No new dependencies. No backend, `py_*`, deploy, or CI edits.

## Per-item prior to posterior

| inbox id | item | prior | posterior | because |
|---|---|---|---|---|
| pif393abb1f7c9922db223315 | Test end to end in React dashboard | V4 E3 F4, EV 5.33 | **done**. V4 E2 F5. Confidence high | Playwright and `compareRun` helpers were already there, so the new spec is one journey, not a harness. Chromium installed in this VM and `e2e/fit-forecast-leaderboard.spec.ts` passed (23.1s). |
| pie56b9639fc20905f7b037a9 | React dashboard custom desirability scorer | V3 E3 F3, EV 3.0 | **done**. V3 E2 F4. Confidence high | The toggle and the server composite already existed (see line citations above), so the work was the editor, the target ramp, and making rank follow the score. Doing that in the browser avoided a backend contract change. |

Re-rank after the first item: the scorer stayed second. Its EV rose slightly (E2, F4) once the existing POST path was confirmed, and it was still the remaining acceptance item, so it was built.

## Assumptions taken

- **gap-size.** Assumption: part of the scorer already exists. That was right. The toggle, observed bounds, and server column were left in place. Only the editor, the target ramp, and the rank switch were added.
- **e2e-runtime.** Assumption to test, not to trust: Playwright might not run here. Chromium downloaded, the API venv imported, and the new spec passed headless. The spec is runnable in CI the same way as the other `frontend/e2e` specs (`npm run test:e2e` from `react-dashboard/frontend`, API on 8010, Vite on 5174).
- The **#** column should follow desirability while the control is on, rather than keeping the primary-metric rank beside a score column. Taken because the acceptance asks for the rank to update.
- Exponent is on the editor (default 1) because the library ramp and the POST body already have it. Leaving it at 1 preserves the old unedited score.
- Target-goal numbers are the test metrics already on the row (`test_rmse`, `test_mae`, `test_rsq`). A missing test value scores 0, matching the library's missing-value rule. Not verified by executing the Python function in this run; the unit tests lock the formula read from `py_recipes/selection/desirability.py:27-51` and the geometric mean in `react-dashboard/backend/api/routes/results.py:2267-2274`.
- The forecast journey uses two `naive_reg` models and `y ~ 1` so a horizon does not need future predictors. Verified: `POST /api/forecast/generate` returned 200. The server also logged a `UserWarning` that forged `new_data` had an all-NaN `y` column. The forecast still completed. Not investigated further (backend is out of scope).

## Commands run and results

From `react-dashboard/frontend` unless noted. Node v22.23.5. Python 3.12.3 in `/tmp/pt2-venv` (not committed).

| command | result |
|---|---|
| `npx vitest run` | 312 files, 3078 tests, passed (107.74s) |
| `npx tsc -b --pretty false` | exit 0 |
| `npm run lint` (`eslint .`) | exit 0, 37 warnings, 0 errors. The two unused `eslint-disable` comments in `ModelLeaderboard.tsx` were already on `3d786655`. Other warnings are in files this branch does not change. |
| `npx playwright install chromium` | Chrome for Testing 151.0.7922.34 installed |
| `PATH=/tmp/pt2-venv/bin:$PATH npx playwright test e2e/fit-forecast-leaderboard.spec.ts` | 1 passed (23.1s) |

`npm ci` in `frontend` printed `EXIT:1` in the install log after "added 666 packages" and an npm update notice. The binaries were present and the commands above ran. Cause of that exit code: not verified. `node_modules` is gitignored.

## Open questions for Matthew

1. Should `POST /api/results/{job}/desirability` accept `goal: "target"` so a target ramp is scored on the server with the same code as minimise and maximise? This branch keeps it in the browser because the route returns 400 and the backend was out of scope.
2. Is switching the **#** column to the desirability rank, while the control is on, what you want, or should the primary-metric rank stay and the desirability rank be a separate column?
3. The naive forecast on `y ~ 1` logs that forged future `y` is all NaN, then still returns 200. Is that warning expected for a horizon-only naive forecast?
