---
name: backtest_pit
description: Score a vintage backtest on revisions published by the forecast date.
---

# Backtest point-in-time

Use this when a later release must not enter the test predictors.

1. Build the vintage with `py_backtest.create_vintage_data` on an in-memory frame, or start from a frame that already has `as_of_date`.
2. Build folds with `py_backtest.VintageCV`. Leave `future_predictors` at `"unavailable"`, so a test key with no revision by the vintage date is blank. `"first_release"` fills those keys with a value published after the forecast date and warns. `"persistence"` carries the last training value forward and needs `outcome_col`.
3. Pass `outcome_col`. Put calendar columns that are known ahead in `known_in_advance`. The date column and the as-of column are rejected. The outcome is rejected when `outcome_col` names it. `py_backtest.VintageCV` raises `ValueError` for those names, and it raises `ValueError` when several rows share an observation date and a vintage and `group_col` is missing.

Failure modes:

- `"first_release"` looks filled in. It is not point-in-time.
- Omitting `outcome_col` lets an outcome name through `known_in_advance`, because the constructor cannot tell it from a predictor.
- A panel with no `group_col` would collapse to one row per date. The constructor raises before a fit.
