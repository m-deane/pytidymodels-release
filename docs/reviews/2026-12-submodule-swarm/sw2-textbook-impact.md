# SW2 textbook impact

Public names below are copied from the code on this branch. Every example in here was run on 3 Dec 2026.

## What changed

`BacktestResults.compute_horizon_metrics` takes one new keyword:

```python
compute_horizon_metrics(self, metrics_list=None, zero_based=None, by_vintage=False)
```

`by_vintage=False` still pools vintages and skips a horizon with fewer than 2 predictions. If predictions exist and every horizon is skipped, you get a `UserWarning` that says `fewer than 2`. `by_vintage=True` adds `vintage_date` and scores a vintage that has one prediction.

I ran one prediction: actual `1.0`, `.pred` `1.5`, vintage `2020-02-01`, date `2020-03-01`, metric `rmse`. The pooled call warned and returned an empty frame. `by_vintage=True` returned one row: `wf`, `2020-02-01`, `1M ahead`, `rmse`, `0.5`.

`audit_point_in_time(split)` is new. It is exported from `py_backtest`. `split` is a `VintageRSplit`. The frame columns are `check`, `ok`, `n`, `n_bad`, `detail`.

On a two-group fold (`group_col="g"`, `outcome_col="y"`, `initial=3`, `assess=1`, `future_predictors` left at the default `"unavailable"`) all five checks were `ok` True. Training had 6 rows. The test window had 2.

A single series with `outcome_col` left unset, `initial=4`, `assess=1`, gave this row:

```text
outcome_col_set  False  n=1  n_bad=1
outcome_col is unset, so testing() does not overlay a realized outcome
```

`testing()` on that fold returned `y` and `x` as NaN for `2020-05-01`. The realized May value is 4. It is not in the test frame.

`VintageCV.group_col` reads and writes the same value as `group_by`. I built a panel with `group_col="g"` and both attributes were `"g"`. A typo now raises `group_col column(s) ['regoin'] not found in data`. `group_by` is still the stored attribute, and it is still the deprecated alias for the constructor argument.

`validate_vintage_data` raises `ValueError` when the as-of column or the observation date has a missing timestamp. One `NaT` in `as_of_date` produced `Vintage date column 'as_of_date' has 1 missing value(s). Every row needs a real timestamp.`

`select_vintage(..., vintage_selection="exact", group_col=)` warns when a `(group, date)` key in the input has no row at that as-of. The rows it returns are the same rows as before. I used groups `a` and `b`, three months, and `b`'s January only on `2020-03-01` while the exact date was `2020-04-01`. The call returned 5 rows (`a` 3, `b` 2) and warned about 1 missing combination.

`detect_performance_degradation` returns `degradation_pct=None` when no workflow has `window + 1` vintages. One vintage and `window=3` gave `None`, `n_total` 0, `trend` `"unknown"`, `has_degradation` False. RMSE values 1, 2, 3, 4, 5, 6 with `window=3` are still `150.0`.

Plot helpers call `apply_theme` from `py_visualize.themes`. `py_story.visualizations.themes.apply_theme` is that same function. I compared the layout JSON of one corporate figure and the two calls matched.

No public name was removed. No new deprecation was added.

## Vintage checks

These are separate checks. They should stay separate. A publication date and a decision date are not the same pair of columns.

| Rule | Where | What it enforces | Test that locks it |
|---|---|---|---|
| `as_of` must be a real timestamp, and it must be at or after the observation timestamp | `py_backtest/vintage_utils.py` `validate_vintage_data`. `VintageCV` calls it | An as-of one day before the observation is rejected (`BT_EARLY rejected` on this branch). A `NaT` as-of is rejected | `tests/test_backtest/test_sw2_vintage_guards.py`, `tests/test_backtest/test_vintage_utils.py` |
| Several rows sharing one observation date and one as-of need `group_col` | `py_backtest/vintage_cv.py` | Panel collapse raises `ValueError` and names `group_col` | `tests/test_backtest/test_vintage_cv.py` |
| Keep rows with `as_of <= vintage_date` (`latest`), or `as_of == vintage_date` (`exact`) | `select_vintage` in `vintage_utils.py`. `VintageRSplit.training` and `testing` call it | Exact mode warns on a missing `(group, date)` key. Latest already did | `tests/test_backtest/test_sw2_vintage_guards.py` |
| Unpublished test predictors follow `future_predictors` | `py_backtest/vintage_split.py` `_point_in_time_test_predictors` | Default `"unavailable"` blanks them. `"first_release"` fills them and warns | `tests/test_backtest/test_vintage_leakage.py`, `tests/test_backtest/test_sw2_audit_point_in_time.py` |
| Vintage must be on or before the observation, compared at day grain | `py_signals/utils/validation.py` `_validate_vintage_integrity` | A vintage 14 days after the observation raises `VintageIntegrityError` (`SIG_LATE` on this branch). A vintage before the observation is accepted | Signals tests. This workstream did not change them |

`py_skills_ai.hooks.pit_leak.check` is a third shape again: it refuses an event dict whose `role` is `"predictor"` when `revision_date` is after `as_of`. It does not read a `VintageCV` fold. `audit_point_in_time` is the fold check.

## Chapters, quickstarts and API pages

`textbook/textbook/chapters/93-point-in-time-backtests.md`, the paragraph that starts "A misspelled `group_col` fails early". It says the error was `group_by column(s) ['regoin'] not found in data`. The message is now `group_col column(s) ['regoin'] not found in data`. The panel block above that paragraph, with last-train `x` of 56.03, 62.75 and 35.42, is about persistence fills. I did not re-run that block.

`docs/user_guide/backtesting.rst`, the "Horizon Comparison" section, names `compute_horizon_metrics()` and `zero_based`. It has no `by_vintage`. The default it describes is still the default.

`docs/api/backtest.rst` does not name `audit_point_in_time`, `by_vintage`, or the missing-timestamp error. Quickstart guides do not quote the old `group_by column(s)` string. I searched `textbook/textbook/quickstart` and `textbook/textbook/chapters`.

## New sections worth writing

### Check a fold before you read the RMSE

After `VintageCV` is built, call `audit_point_in_time` on `cv[0]`. Read `ok`. A strict fold with `outcome_col` set should be all True, which is what the two-group run above printed. Leave `outcome_col` unset and `outcome_col_set` is False: `testing()` will not overlay the realized value, and on an unpublished month that value is NaN. Pass `future_predictors="first_release"` and `unpublished_predictors_blank` is False, with `n_bad` counting keys that carry a predictor from after the vintage date. The test `test_first_release_fill_is_reported` saw `n_bad > 0` and a `FutureWarning` about 1 test key.

### One row per vintage, per horizon

`compute_horizon_metrics()` pools vintages, so a horizon that appears once disappears, with a warning if that happens to every horizon. `by_vintage=True` keeps the row. The 0.5 RMSE above is the worked example: one prediction, one month ahead, one vintage.

## Figures

A five-row audit table for the two-group fold, with `ok` marked, would show the checks without a second plot library. A second small frame, the single `by_vintage` row at 0.5, sits next to an empty pooled frame and the warning text. Chapter 93's panel figure can stay. The sentence under it is the part that needs the new error string.
