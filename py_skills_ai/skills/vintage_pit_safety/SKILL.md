---
name: vintage_pit_safety
description: Blank later vintage columns, then refuse a revision dated after the as-of date.
---

# Vintage point-in-time safety

Use this when a revision dated after the as-of date must not reach a model.

`blank_after_as_of` builds an in-memory vintage with `py_backtest.create_vintage_data` and blanks every column except the observation date and `as_of_date` on rows published after the as-of date. `pit_leak` refuses that revision as a predictor. Neither call fits a model.

This skill does not import `py_signals`.

Positive case: blank the later revision, including predictors, and stop.
Negative case: a revision date after the as-of date, offered as a predictor. `pit_leak` returns allow false.
