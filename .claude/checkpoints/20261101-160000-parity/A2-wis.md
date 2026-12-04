# A2-wis — metrics-postprocessing-05

## Scope
Add `weighted_interval_score` to `py_yardstick` only. Registry direction
`minimize`. Usable from `metric_set` and `fit_resamples` when prediction
intervals are present. No dashboard, textbook, or streamlit edits.

## Already on main (not duplicated)
- `#345` strategy metrics and `rank_ic`.
- `crps_from_quantiles` is a CRPS label for `2 * mean(pinball)`. It is not
  registered as `weighted_interval_score` and has no interval-plus-point API.

## What shipped
- Bracher / scoringutils WIS (`weigh=TRUE`, median counted once): each central
  interval score is weighted by `alpha/2`, the point/median absolute error has
  weight `1/2`, denominator `K + 1/2`.
- Equals yardstick v1.4.0 `wis_one_quantile` (`2 * mean(pinball)`) on the same
  levels. Non-symmetric levels use that pinball form.
- Default central interval `(0.1, 0.9)` plus the point forecast.
- `metric_set` passes the point estimate together with `lower`/`upper`
  (`interval_takes_estimate`).

## Golden fixture `wis_interval_10_90`
truth `[5, 0, 6]`, point `4`, interval `[2, 8]` at quantiles 0.1/0.9.
Hand mean `73/45` ≈ `1.622222`. Same number from the interval formula and from
`2 * mean(pinball)`. Yardstick doc example (levels `.2 .4 .6 .8`, preds
`1:4` and `8:11`, truth `3.3, 7.1`) scores `1.275`.

## Test evidence
- Python 3.12: `tests/test_yardstick` 345 passed, 5 skipped.
  Full gate `pytest tests/ --ignore=tests/test_mlflow/ --ignore=tests/test_bayes/ -n 4`:
  11584 passed, 482 skipped, 1 xfailed, 14 failed, 26 errors in 3403s.
  Every failure and error is `ModuleNotFoundError: fastmcp` under `tests/test_mcp/`
  (extra not installed). Not touched by this change.
- Python 3.10.22 full gate, same command: 11584 passed, 482 skipped, 1 xfailed,
  14 failed, 26 errors in 3019s. Same 14 failures and 26 errors, all
  `ModuleNotFoundError: fastmcp` under `tests/test_mcp/`. Touched WIS +
  interval-routing tests 26 passed. Golden value prints `1.622222`.
  flake8 `E9,F63,F7,F82` = 0. black line-length 100 clean.
- mypy `py_hardhat py_parsnip` reports 8 pre-existing NumPy 2.5 stub errors in
  `smooth_adam.py`, `neuralforecast_nhits.py`, `parsnip_temporal_hierarchy.py`,
  `hybrid_lm_gam.py`. None of those files are in this diff.
