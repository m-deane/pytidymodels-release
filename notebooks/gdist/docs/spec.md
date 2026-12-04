# Gdist textbook notebook corpus

## Problem Statement

A reader of the py-tidymodels textbook needs one executed example, on a single known series, for every chapter and every package, plus a point-in-time (as-of-date) replay of exploration, feature work, model fitting, and each vintage-backtest part. The synthetic gasoil-spread panel is that series: its data-generating process is known, so feature recovery and interval claims can be checked against a prior rather than against a leaderboard.

## Scope

1. Generate `_md/__data/gdist_fvm_synthetic.csv` from the existing generator (1,461 days × groups `GOE_NW` and `GOE_MED`).
2. One Jupyter notebook per textbook chapter 01–48 under `notebooks/gdist/final/`, using this panel as the worked example.
3. Chapter 37's notebook calls the public surface of all 21 `py_*` packages.
4. As-of-date notebooks under `notebooks/gdist/asof/` for EDA, feature selection, feature engineering, and model creation inside a vintage information set.
5. One as-of notebook per Chapter 28 part, including one notebook per backtest plot function, fold-aware selection, and the grouped-panel diagnostic.
6. Each notebook states a prior, runs code, and writes a posterior entry to `belief_final.json` or `belief_asof.json`.
7. Vintages come from `create_vintage_data(..., seed=42)` and are validated before any as-of fit.
8. Structural tests guard the file list, the prior/posterior contract, and the parent-feature list against the generator source.

## Acceptance Criteria

1. GIVEN the generator script, WHEN it runs, THEN the CSV has shape `(2922, 23)` and a `group` column with `GOE_NW` and `GOE_MED`.
2. GIVEN `notebooks/gdist/final/`, WHEN the corpus is listed, THEN all 48 chapter notebooks exist and each source contains a Prior section and `record_belief`.
3. GIVEN `notebooks/gdist/asof/`, WHEN the corpus is listed, THEN the EDA, selection, engineering, and model notebooks exist, plus one notebook for each Chapter 28 section and each of the 11 plot functions.
4. GIVEN a feature-selection posterior, WHEN parents are scored against the generator, THEN `diesel_crack` and `refinery_utilization` are eligible true parents and `speculation_ratio` is a non-parent.
5. GIVEN an as-of snapshot at `2022-06-01` with `group_by="group"`, WHEN `select_vintage` runs, THEN every returned `as_of_date` is on or before that vintage date and both groups are present.
6. GIVEN a pooled `VintageCV` without `group_by`, WHEN the first training fold is counted by group, THEN the notebook records the group-blind collapse; scoring uses per-group `VintageCV` objects.
7. GIVEN the classification notebook, WHEN its formula is read, THEN the outcome is `winter_indicator` and that column is not a predictor.
8. GIVEN the causal notebook, WHEN the primary treatment is built, THEN it is a median split of `speculation_ratio`, not of `target`.
9. GIVEN optional extras (`bayes`, `adam`, `neural`, `mlflow`), WHEN the import fails, THEN the notebook records the skip and still writes a belief entry.
10. GIVEN executed notebooks, WHEN belief files are read, THEN as-of entries do not copy final-track belief keys as their own results.

## Out of Scope

- React dashboard registration, Hugging Face deploy, and live LLM judge calls.
- Editing package source, textbook markdown, or the existing `_md/06-vintage-backtest-goe-example.ipynb`.
- Fabricated coefficients when PyMC, ADAM, or neuralforecast are not installed.
- Re-running the full notebook corpus inside the default CI gate (structural tests only; execution is a local/session step).

## Technical Decisions

- Notebooks live in the existing repository on branch `cursor/gdist-textbook-notebooks-2706`. No nested project or second `pyproject.toml`.
- Shared I/O is `notebooks/gdist/gdistlib.py` (CSV, vintage parquet, belief shards). Modeling code stays in the notebook cells.
- Belief files are merged from per-notebook shards under a file lock so execution can be sequential or parallel.
- Heavy fits use one group, short windows, `n_jobs=1`, and `slice_limit`. The DGP prior is unchanged.
- Plots are Plotly figures with `show=False`, saved as HTML plus a matplotlib PNG drawn from the figure traces.
