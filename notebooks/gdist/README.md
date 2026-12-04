# Gdist textbook notebooks

Executed walkthrough of the py-tidymodels textbook on the synthetic gasoil-spread panel (`GOE_NW`, `GOE_MED`).

The structural mean is in `_md/__data/generate_gdist_fvm_synthetic.py`. `diesel_crack` and `refinery_utilization` are parents. `speculation_ratio` is not. Each notebook states that prior, runs the chapter's API, and writes a posterior into `notebooks/gdist/_state/belief_final.json` or `belief_asof.json`.

## Information sets

- `final/` uses the revised series from the generator.
- `asof/` builds one vintage with `create_vintage_data(..., seed=42)` and then conditions on `vintage_date`. As-of notebooks do not read `belief_final.json`.
- A pooled `VintageCV` without `group_by` is only a collapse diagnostic. Scores come from per-group vintages.

## Regenerate

```bash
python _md/__data/generate_gdist_fvm_synthetic.py
python notebooks/gdist/build_notebooks.py
python notebooks/gdist/e2e/_build_e2e_07.py
python notebooks/gdist/coverage_matrix.py
python -m pytest tests/test_gdist_notebooks -q
python notebooks/gdist/execute_notebooks.py
```

`GDIST_NB_ONLY=28-2` executes notebooks whose names contain that fragment. `GDIST_NB_TIMEOUT` defaults to 600 seconds.

Optional extras (`bayes`, `adam`, `neural`, `mlflow`) are skipped in place when they are not installed. The skip text is stored in the belief file. See `TODO.md`.

## Layout

- `final/` — chapters 01–48, including one section per `py_*` package in chapter 37
- `asof/` — point-in-time EDA, selection, engineering, model creation, and one notebook per Chapter 28 part and plot
- `e2e/` — relationship, vintage, and signal notebooks, plus `e2e-07-fit-forecast-evaluate-postprocess.ipynb` (fit, forecast, yardstick, round, sqlite on `GOE_NW`)
- `gdistlib.py` — CSV load, vintage cache, belief merge
- `coverage_matrix.py` — writes `docs/notebooks-coverage.md`
- `docs/spec.md`, `docs/plan.md` — corpus contract
