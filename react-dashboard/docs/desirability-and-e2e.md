# Leaderboard desirability and the fit-forecast journey

## What the leaderboard already did

The Model Comparison leaderboard (`ModelLeaderboard`) already had an opt-in
**Desirability** control. Turning it on posted observed min/max bounds to
`POST /api/results/{job}/desirability` and showed the server's 0-1 composite
in its own column. Error metrics were minimise, R² was maximise, and a grouped
run sent each series its own bounds. The rank column stayed on the primary
metric (Test RMSE by default). There was no way to type a goal, a bound, or a
weight.

The scoring route accepts `goal` of `minimize` or `maximize`, plus `low`,
`high`, `exponent`, and `weights`. It rejects a nominal `target` goal. The
Python ramp in `py_recipes/selection/desirability.py` does implement `target`
(one peak between the bounds). The browser uses that same ramp when a metric's
goal is Target, and still asks the route to score minimise and maximise edits.

## Custom desirability

Turn on **Desirability**. The **Custom desirability** editor lists each test
metric that has a value (RMSE, MAE, R²):

- **Goal** — Minimize, Maximize, or Target
- **Low / High** — the ends of the ramp. Low must be less than high.
- **Target** — shown for a Target goal, and it must sit strictly between low and high. The field starts at the midpoint of the observed bounds.
- **Weight** — relative weight in the geometric mean. Must be greater than 0.
- **Exponent** — ramp shape, default 1.

Until you edit a field, a grouped run keeps scoring each series on its own
observed bounds. After an edit, your bounds apply to every group. **Use
observed bounds** restores the first behaviour.

The composite is the weighted geometric mean. A metric that scores 0 makes
the whole row 0. The **#** column then ranks by that composite (higher is
better), restarting at 1 inside each group. A line under the editor says when
a Target goal was scored in the browser, from the test metrics shown in the
table. A missing test value scores 0.

## Fit → forecast → leaderboard

`frontend/e2e/fit-forecast-leaderboard.spec.ts` uploads
`frontend/e2e/fixtures/mini_ts.csv`, fits two naive models (`y ~ 1`, so the
forecast does not need future predictors), generates a horizon forecast, opens
the leaderboard, and sets RMSE to a Target goal.

From `react-dashboard/frontend`, with the dashboard backend dependencies
importable as `python`:

```bash
npm run test:e2e:install   # once, installs Chromium
npx playwright test e2e/fit-forecast-leaderboard.spec.ts
```

Playwright starts the API on port 8010 and Vite on port 5174 unless
`E2E_BASE_URL` is already set. The spec's own timeout is 180 seconds.
