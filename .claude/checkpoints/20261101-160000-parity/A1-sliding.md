# A1-sliding checkpoint

Gap: `resampling-tuning-01` (Wave A, parity Top-15 sprint 20261101-160000-parity).

## Scope

Port rsample `sliding_window()`, `sliding_index()`, and `sliding_period()` into `py_rsample`. Honour `lookback`, `assess_start` / `assess_stop`, `complete`, `step`, `skip`, and `sliding_period` period units (`year`, `quarter`, `month`, `week`, `day`, `hour`, `minute`, `second`, `millisecond`), including `every` and `origin`. Panel rows that share a date stay in one set. Training contains no later dates than the anchor. Export from `py_rsample`.

## Plan

- New `py_rsample/sliding.py`. Window rules follow `rsample` `R/slide.R` and slider: positional `slide()`, index bounds with duplicate keys kept together, period groups via warp-style distances (month/year calendar offsets from 1970-01-01; week = 7-day chunks from the origin, default Thursday 1970-01-01).
- One `SlidingResamples` container of `RSplit`, iterable like `TimeSeriesCV`, so `fit_resamples` / tune consume it unchanged.
- Teach `audit_resamples` to infer `scheme="forward"` for `SlidingResamples`. Reuse the existing auditor; do not add a second leakage checker.
- Tests translate `rsample` `tests/testthat/test-slide.R` to 0-based indices, plus the published irregular-date example, plus a `date`/`symbol`/`y` golden panel: `sliding_period(..., period="month", lookback=12)` keeps whole dates together and `audit_resamples` is clean for the row gap that `assess_start` creates.

## Out of scope

Dashboard, textbook, streamlit docs, Themis, TabPFN, textrecipes, agua, sktime, Spark scoring, Ask Omega, package renames.

## Shipped

`sliding_window`, `sliding_index`, `sliding_period`, and `SlidingResamples` in `py_rsample`. `audit_resamples` infers `scheme="forward"` for `SlidingResamples`. `fit_resamples` consumes the slices with no tune changes.

Golden panel (`date` / `symbol` / `y`, AAA+BBB, daily 2018-01-01 through 2019-06-30), `sliding_period(..., period="month", lookback=12)`:

- 5 splits. Each fold is 13 train months and 1 test month, both symbols, no shared dates, train max date before test min date, row gap 0.
- Slice1 train 2018-01-01..2019-01-31 (792) / test 2019-02-01..2019-02-28 (56)
- Slice2 train 2018-02-01..2019-02-28 (786) / test 2019-03-01..2019-03-31 (62)
- Slice3 train 2018-03-01..2019-03-31 (792) / test 2019-04-01..2019-04-30 (60)
- Slice4 train 2018-04-01..2019-04-30 (790) / test 2019-05-01..2019-05-31 (62)
- Slice5 train 2018-05-01..2019-05-31 (792) / test 2019-06-01..2019-06-30 (60)
- `audit_resamples(..., date_column="date", target_horizon=0)`: ok, scheme forward, 0 findings.
- `assess_start=2, assess_stop=2`: 4 splits, row gaps 56 / 62 / 60 / 62 (the skipped month, both symbols). Audit clean at that horizon; `target_horizon=horizon+1` reports `insufficient_gap`.

Gate (NumPy 2, `.[dev]`), CI ignore set `test_mlflow`, `test_bayes`, `test_mcp`, `test_interpret`, `test_notebooks`, `-n 2`:

- py3.12: sliding+audit 52 passed; full suite 11530 passed, 407 skipped, 1 xfailed, 0 failed (17:51).
- py3.10: sliding+audit 52 passed; full suite 11530 passed, 407 skipped, 1 xfailed, 0 failed (20:45).
- black `--check` line-length 100: clean. flake8 `--select=E9,F63,F7,F82`: 0.
- mypy `py_hardhat py_parsnip --ignore-missing-imports`: pre-existing errors in untouched engines (8 on 3.12, 4 on 3.10). None in this diff.
- The CLAUDE.md command that does not ignore `tests/test_mcp/` fails collection (26 errors) because `fastmcp` is not in `.[dev]`. CI skips that directory. Same condition on main.
