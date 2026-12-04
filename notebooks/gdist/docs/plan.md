# Implementation plan

## Commands

- Build notebooks: `python notebooks/gdist/build_notebooks.py`
- Structural tests: `python -m pytest tests/test_gdist_notebooks -q`
- Execute (after the editable install): `python notebooks/gdist/execute_notebooks.py`
- Regenerate the CSV: `python _md/__data/generate_gdist_fvm_synthetic.py`

## File structure

- `notebooks/gdist/gdistlib.py` — data contract, vintage cache, belief merge, plot save
- `notebooks/gdist/build_notebooks.py` — writes every ipynb from chapter cell sources
- `notebooks/gdist/execute_notebooks.py` — nbclient runner, as-of order preserved
- `notebooks/gdist/final/*.ipynb` — 48 chapter notebooks
- `notebooks/gdist/asof/*.ipynb` — workflow stages and vintage parts
- `notebooks/gdist/_state/` — belief JSON, vintage parquet, backtest pickle, figures
- `tests/test_gdist_notebooks/test_corpus_contract.py` — structural acceptance tests
- `notebooks/gdist/README.md` — how to run
- `notebooks/gdist/TODO.md` — deferred extras

## Tasks

1. MUST — `gdistlib.py` data load, parents, vintage, belief lock. Test: corpus contract imports the parent list.
2. MUST — `build_notebooks.py` emits final 01–16. Test: those files contain Prior and `record_belief`.
3. MUST — builder emits final 17–32. Same structural test.
4. MUST — builder emits final 33–48, including 21 package sections in chapter 37. Test: 21 package names appear in the chapter 37 notebook.
5. MUST — builder emits as-of workflow notebooks 01–04. Test: filenames exist.
6. MUST — builder emits as-of 28-1 through 28-5 and 28-7 through 28-9. Test: `select_vintage` uses `vintage_date` and `date_column`.
7. MUST — builder emits 11 plot notebooks. Test: each plot function name appears in its notebook.
8. MUST — structural pytest module. Test: `pytest tests/test_gdist_notebooks -q`.
9. MUST — execute the corpus and repair API mismatches. Test: belief shards exist for every notebook that finishes; failures recorded in TODO with the exception text.
10. SHOULD — interval coverage on the conformal/quantile notebook and the trust notebook.
11. SHOULD — per-group assess RMSE written by the as-of model notebook.
12. COULD — install `[bayes]`, `[adam]`, `[neural]` and re-run the skip notebooks. Deferred when the extra is absent.

## Build sequence

Tasks 1–8 are sequential in one process (the builder is one script). Task 9 waits on the virtualenv install, then runs notebooks. Final chapters are independent. As-of order is: 28-2 (vintage), 28-1, 28-3, 28-4, workflow 01–04, 28-5, plots, 28-7, 28-8, 28-9.

## Scope budget

MUST tasks 1–9 are the session. COULD extras stay in TODO.md unless the import succeeds during execution.
