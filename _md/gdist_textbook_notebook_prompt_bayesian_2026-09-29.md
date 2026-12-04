# Bayesian End-to-End Notebook Prompt — gdist FVM data × every py-tidymodels chapter and submodule

**How to use:** copy everything below the line into a fresh agent session that has filesystem and shell access to the py-tidymodels2 repo. This is a **build-and-execute** mission. You write one Jupyter notebook that walks the synthetic gdist fair-value-model (FVM) data through the whole modelling workflow, in this order: exploratory analysis, feature selection, feature engineering, model creation, then evaluation, tuning, explanation, reporting and production. Every textbook chapter and every `py_*` package appears at least once.

The key property of this data is that its data-generating process (DGP) is **known exactly**. That turns every estimate the notebook produces into something you can calibrate: coefficients, selected features, intervals, effects and elasticities all get scored against the truth. The mission inherits the discipline of `_md/textbook_reference_expansion_prompt_bayesian_2026-08-11.md`: **nothing written from memory or from docstrings counts until it has been executed.**

A preparation pass has already done much of that execution. Nine mappers read all 36 chapters and all 20 packages, and a DGP profiler ran about 130 probe scripts against gdist. Their per-cell evidence is in the ledger `.claude_plans/gdist_textbook_notebook_2026-09-29/prep_evidence.md` (about 4,900 lines, ~326 KB: 194 probed cells, a profiler fact table, a 20-package API reference, 224 landmines, 115 priors). Three critics then audited this prompt by executing its snippets; their corrections are folded in and logged at the end of that ledger (`## Revision log`). **Do not read the ledger in full** — §5 says which slices to read when.

---

# Conditions

## L1 Jurisdiction
- **Language/runtime:** Python 3.12 (the verified interpreter was 3.12.13, a uv-managed CPython).
- **Scientific stack, with the versions the evidence was gathered on:** numpy 1.26.4 (core pin `numpy>=1.25,<2`), pandas 2.3.3, scikit-learn 1.9.0, scipy (core), statsmodels 0.15.0, pymc 5.25.1 and pytensor 2.31.7 (the `[bayes]` extra caps these at pymc <5.26 and pytensor <2.32), arviz 0.23.4, mlflow 3.16.1 (any mlflow 3.x rejects file stores), shap 0.48.0, econml 0.16.0, prophet 1.4.0, xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10, mapie 1.5.0, dash 4.4.1, plotly, fastmcp 4.0.10, SALib 1.5.1, PyALE 1.2.0, knockpy 1.3.2, pyHSICLasso 1.4.2, ruptures 1.1.10, pygam 0.12.0, pmdarima 2.1.1, duckdb 1.5.6, IPython (via ipykernel 7.3.0), nbformat 5.11.1, nbclient 0.11.0, nbconvert.
- **Library under test:** py-tidymodels **v1.0.2** (`pyproject.toml`), 20 packages: `py_core`, `py_hardhat`, `py_parsnip`, `py_rsample`, `py_workflows`, `py_recipes`, `py_yardstick`, `py_tune`, `py_workflowsets`, `py_bayes`, `py_interpret`, `py_backtest`, `py_mlflow`, `py_visualize`, `py_stacks`, `py_story`, `py_reconcile`, `py_causal`, `py_sensitivity`, `py_mcp`. Imported from the repo via `PYTHONPATH`, never from an installed wheel.

## L2 Posture
**implementation.** Build the notebook, execute it, grade it, verify it mechanically and report on it. This is not a docs audit and not a library fix. If you find a `py_*` defect, report it; do not patch it.

## L3 Objective (provenance: user-stated)
> User, verbatim: *"give me a prompt based on bayesian principles to take the synthetic gdist data and create a python notebook going step by step the entire exploratory, feature selection, feature engineering and model creation workflow, using every submodule and chapter from the pytidymodels textbook with this data as an examople [sic]"*

The agent produces `_md/44-gdist-bayesian-end-to-end-workflow.ipynb` plus a verifier script. The objective is met when a third party running `verify_nb44.py` (L6) can confirm:

1. **(1a, checkable now)** Every code cell carries an `execution_count` and its saved outputs from one final top-to-bottom run. `nb.metadata['gdist44_execution']` records the path used (`nbclient-kernel` or `in-process-IPython (no kernel)`, see §0.2). Error outputs appear only in cells tagged `landmine` or `defect`, which print the real caught error on purpose.
   **(1b, may stay OPEN)** A kernel-based execution via nbclient. If the sandbox blocks the kernel, 1b is recorded as OPEN in the report with the exact command for the user to run — it never blocks the rest of the mission.
2. Parts run in the order the user asked: exploratory → feature selection → feature engineering → model creation, followed by evaluation, tuning, explanation, reporting and production. **No model is fit and no metric is printed in Part 0.**
3. A runtime coverage cell asserts, from values computed while the notebook ran, that every one of the 36 chapter files (listed from disk) has at least one executed check and that each of the 20 packages is in `sys.modules` with at least one recorded call.
4. The priors table and the pre-registered resolution rules are created, hashed and printed **before** any data summary; every Part ends with a prior-update cell that computes posteriors from the evidence dict by rule (no hand-typed posteriors).
5. A `SCORECARD` table scores coefficients, selected features, intervals, effects, elasticities and importances against the known DGP.
6. The companion ledgers, verifier and report listed in L6 exist and pass the verifier.

## L4 Constraints (project-specific)
1. **Write surface.** You may create or modify only:
   - `_md/44-gdist-bayesian-end-to-end-workflow.ipynb`
   - `.claude_plans/gdist_textbook_notebook_2026-09-29/` — any file except `prep_evidence.md` (read-only input). Builder and runner scripts go in its `build/` subfolder (kept as provenance); throwaway files go under `$ROOT` (§0.2), never elsewhere in the repo.
   - `_md/gdist_bayesian_notebook_report_2026-09-29.md`
   - `_md/README.md`, only as described in §6 item 5, and only if `tests/test_architecture/test_notebook_corpus.py` still passes afterwards.

   Everything the notebook creates at runtime goes under `OUT = tempfile.mkdtemp()`: `mlflow.db`, registered models, snapshots, the CSV used by `read_sql`, HTML reports, deployment bundles, `search_state.json`, PNGs, `priors.csv`.
2. **Leave the library and protected paths alone.** Never edit `py_*/` source, `reference/`, the in-repo venv `py-tidymodels2/`, or `*.egg-info/`. Never `pip install -e .` (it rewrites `py_tidymodels.egg-info/`); put the repo on `PYTHONPATH`.
3. **No commit and no push.** Git in this checkout is broken (`fatal: bad object HEAD`).
4. **No fabricated data.**
   - The only data source is the sanctioned generator `_md/__data/generate_gdist_fvm_synthetic.py`: seed 42 for the analysis; seeds 1000–1199 only in the replicate-calibration cell, labelled as such.
   - Allowed labelled derivations: a NaN-masked **copy** for the `drop_na_target` demo, a binarised `high_spread` label for `logistic_bayes` and the ch09 classification metrics, and `create_vintage_data` revisions (labelled synthetic).
   - Never fabricate OHLC columns, count targets, treatments or outputs. Where a chapter's machinery has nothing to act on (log transform, imputation, WoE, OHLC indicators, Poisson likelihood, cross-sectional hierarchy), say so and show the honest adaptation.
5. **Splits and resampling.** Chronological only: `initial_time_split` for the holdout, `time_series_cv` for CV; `vfold_cv` and `group_vfold_cv` only as labelled contrasts. Nested and per-group work uses a **per-group** 80/20 split. Drop `group` from modelling frames except in sections that study `group`.
6. **Formula and recipe hygiene.** Formula workflows use explicit term lists (`F_TRUE`, `F_ALL`), never `'target ~ . - x'`. Recipes use `recipe(frame, 'target ~ .')` on a frame whose columns you already chose, plus `step_rm(...)`. Put `step_fourier` before `step_date` (or pass `keep_original_date=True`). Never put `seasonal_factor` and `fourier_p365_k1_sin` in the same OLS. After every fit, print or assert the fitted term list.
7. **Parallelism and runtime environment.** `n_jobs=1` everywhere; `JOBLIB_MULTIPROCESSING=0`, `LOKY_MAX_CPU_COUNT=1`, `OMP_NUM_THREADS=1` set before any import. MLflow uses a `sqlite:///` URI under `OUT` with `MLFLOW_DISABLE_TELEMETRY=true`. `PYTENSOR_FLAGS` compiledir set before pymc is imported. **Exception you cannot control:** the pymc engine ignores `cores=` and always samples chains in separate processes ("Multiprocess sampling (2 chains in 2 jobs)", `py_bayes/engines/pymc_linear_reg.py` ~132–142) — record it as a defect; fall back to `chains=1` only if a hang is observed, and log it.
8. **Servers and UI.** Never start a server or open a browser: no `app.run()`, `run_dashboard()`, `fig.show()`, or MCP server process (the in-process `fastmcp.Client` and direct tool calls are fine). `py_visualize` functions return plotly Figures and **take no `show=` argument** — display the returned figure object; pass `show=False` only where the signature has it (`py_backtest.plot_vintage_cv_folds`, `explain_plot`'s matplotlib plots). Set `plotly.io.renderers.default = 'plotly_mimetype'` in Part 0 so plotly.js is not embedded (notebook stays small).
9. **Test metrics.** Any cross-engine metric is computed with `py_yardstick` on `predict(test)`, never read from the `stats` frame (pymc and quantile_reg write no test rows).
10. **Honesty.** Each section is labelled **natural**, **adapted** or **degenerate** for gdist, with every degenerate case explained in prose. Failing engines (`causal_forest`, `mars`, `naive_bayes`, MCP prompts) go in `try/except` that prints the real error, in a cell tagged `landmine` or `defect`.
11. **Autonomy.** Never wait for the user. A permission you lack (kernel port binding, network) is recorded as OPEN in the report with the exact command, and the mission continues on the fallback path.

## L5 Facts
- Repo root: `/Users/mac/Library/CloudStorage/Dropbox/02-data-science/pytidymodels-ecosystem/py-tidymodels2`. Package `py-tidymodels`, version 1.0.2.
- Data generator: `_md/__data/generate_gdist_fvm_synthetic.py`, function `generate_synthetic_data(n_samples=500, random_seed=42)`.
  - The CSV `_md/__data/gdist_fvm_synthetic.csv` is absent because `.gitignore` line 69 ignores `**/__data/*.csv`.
  - Generator output equals the prep-pass CSV (np.allclose True, m9/p10; re-verified m8/p13 and dry run).
- Dataset: 500 rows × 23 columns, daily 2022-01-01 to 2023-05-15, 0 missing values.
  - Target column `target_gasoil_spread_m2m3`, renamed to `target`.
  - `group` is `GOE_NW` for rows 0–249 (2022-01-01..2022-09-07) and `GOE_MED` for rows 250–499 (2022-09-08..2023-05-15).
- Chapters: `textbook/textbook/chapters/` holds 36 files, 01–34, 36 and 37 (no 35), from `01-software-for-modeling.md` to `37-submodule-deep-dives.md`.
- Packages: 20 `py_*` packages. `py_judge/` holds only a stale `__pycache__`; not a package.
- Notebook corpus:
  - Highest existing notebook is `_md/43-mcp-tools-eda.ipynb`, so 44 is free.
  - `_md/README.md`: numbering is the directory's own sequence, not the textbook chapters; the 10–21 gap is intentional. Its extras table has columns Library / import, Extra, Notebooks.
  - `tests/test_architecture/test_notebook_corpus.py` checks only notebooks it names (title rule: no `# Chapter N` prefix) plus README needles.
  - `tests/test_notebooks/test_smoke_execute.py` has an explicit SMOKE list. Do not add 44 (it needs extras).
- Non-re-exported locations, all verified:
  - `MetricSet` and `WorkflowSetResults` → `py_workflowsets.workflowset`
  - `compare_models` → `py_bayes.analysis.model_comparison`
  - `posterior_predictive_check` → `py_bayes.diagnostics`
  - `compare_prior_predictive` → `py_bayes.analysis`
  - `list_feature_selection_steps` → `py_mcp.tools.metadata`
  - `generate_pdf_report` → `py_story.export`
  - `INT_PARAMS` and `TuneResults` → `py_tune.tune`
  - `list_engines` → `py_parsnip.engine_registry`
  - `StepSelectGeneticAlgorithm` → `py_recipes.steps.genetic_selection`
  - `StepVif` → `py_recipes.steps.advanced_selection`
- Method locations that are easy to get wrong (verified by the reviser):
  - `extract_fit_engine()` exists on ModelFit only. From a WorkflowFit use `wf_fit.extract_fit_parsnip().extract_fit_engine()` or `wf_fit.extract_fit_parsnip().fit_data['model']`.
  - `compare_conformal` is a WorkflowSet method, not a WorkflowFit method.
  - `TuneResults.collect_metrics()` takes no arguments; `WorkflowSetResults.collect_metrics(summarize=False)` exists.
  - `rank_results` takes `metric='rmse'` by keyword (positional use hits the deprecated `rank_metric`).
- Output schemas:
  - `extract_outputs()` returns the tuple (outputs, coefficients, stats).
  - `stats` is long format with columns `split`, `metric`, `value`; the R² metric is `r_squared`.
  - sklearn and statsmodels coefficient intervals are columns `ci_0.025` and `ci_0.975`.
  - pymc coefficients use `term`, `estimate`, `std_error`, `lower_ci`, `upper_ci`, `rhat`, `ess_bulk`; sigma is not in that table.
- Canonical holdout: `initial_time_split(df, prop=0.8, date_column='date')` → train 400 rows (2022-01-01..2023-02-04), test 100 rows (2023-02-05..2023-05-15, all `GOE_MED`).
- Canonical CV: `time_series_cv(train, date_column='date', initial=250, assess=30)` → 5 expanding folds; per-fold oracle RMSE 8.157, 8.325, 8.263, 7.901, 7.263 (mean about 7.98).
- Oracle floors: true-DGP mean scores 7.309 test and 7.961 train RMSE; calendar-only floor 12.05; mean-only baseline 13.42.
- Canonical OLS (explicit terms, group dropped): all-20 test RMSE 7.363; true-9 test RMSE 7.456. The dot-formula over the full frame (group included) scores 7.661.
- Execution environment facts: an nbclient kernel cannot start inside the macOS sandbox (port bind and IPC both raise EPERM, m9/p11 and dry run); an in-process IPython executor works (reviser-verified).
- Evidence:
  - Ledger: `.claude_plans/gdist_textbook_notebook_2026-09-29/prep_evidence.md`. Section anchors: chapters start at lines matching `^## Ch`; Part B profiler facts ~4019; Part C packages ~4086; Part D landmines ~4466; Part E priors ~4746; revision log at the end. Re-grep if lines shift.
  - Probe scripts: `/private/tmp/claude-501/-Users-mac-Library-CloudStorage-Dropbox-02-data-science-pytidymodels-ecosystem-py-tidymodels2/116a1731-69c4-588f-8fe3-99a88fd223b9/scratchpad/probes/` (m1-foundations … m9-reporting-ops, profiler, critic-api, reviser). A tmp path that may be gone; the ledger is then authoritative.

## L6 Output
- **Notebook:** `_md/44-gdist-bayesian-end-to-end-workflow.ipynb`.
  - nbformat 4.5, kernelspec `python3` (display name "Python 3", language python), saved **executed, with outputs**; `metadata.gdist44_execution` set (L3 #1a).
  - First markdown cell is a title that does **not** match `# Chapter \d+`, followed by a sentence that `_md` numbering is independent of the textbook chapters.
  - Every code cell carries metadata tags: `part:<P.S>` (e.g. `part:1.6`), one or more `ch:<NN>`, one or more `pkg:<py_name>`, `grade:OBSERVED|INFERRED`, plus `landmine` or `defect` on cells that print a caught error, `priors` on the Part 0 priors cell, `update` on each prior-update cell, `degraded` on minimal fallback cells (§5 tiers).
  - Each Part opens with a markdown cell (with its natural/adapted/degenerate labels). Each of Parts 1–8 closes with an `update_part(P)` cell (§1.2). Parts 0 and 9 have no pre-registered tests and get no update cell.
- **Checkpoints** in `.claude_plans/gdist_textbook_notebook_2026-09-29/`:
  - `round_log.md`: one `## Round N` section per round, written **before** starting the next round: cells written, cells executed, grades, runtime, defects found, protocol deviations. Round 0 records the `FROZEN` pre-registration hash.
  - `priors_ledger.md`: markdown table `id | hypothesis | naive prior | prep credence | test(s): part → rule | LR | notebook posterior | resolved (T/F/open) | evidence cell tags | grade`. Exactly 41 rows (§1.4). The posterior and resolved columns are copied verbatim from the final printed `PRIORS` (or `OUT/priors.csv`), never retyped.
  - `coverage_ledger.md`: generated from the notebook's `COVERAGE` frame plus a package block — `unit (chapter file or package) | Part.§ | cell tags | gdist fit | grade OBSERVED/INFERRED/UNCOVERED | ground-truth check + result | pitfall found`. Exactly 36 chapter rows plus 20 package rows.
  - `verify_nb44.py` (§6 item 4) — an external verifier that exits non-zero on any failed check.
  - `build/` — builder and runner scripts.
- **Final report:** `_md/gdist_bayesian_notebook_report_2026-09-29.md`, markdown under 250 lines, with exactly these sections: what was built; runtime (and which execution path); coverage counts; calibration retrospective (Brier scores, §1.2); new defects; open items (including L3 #1b if OPEN).

## Switch variables
- data-source: generator `generate_synthetic_data(500, 42)` loaded by absolute path from `REPO`; `$GDIST_CSV`, if set, is only an equality check — wrong assumption: reading `__data/gdist_fvm_synthetic.csv` → FileNotFoundError on a fresh checkout (gitignored); wrong assumption: preferring a tmp CSV → saved outputs depend on the executor's machine.
- execution-path: nbclient kernel if it starts, else the in-process IPython executor (§0.2) — wrong assumption: "`nbconvert --to script` + run the .py is an execution" → a notebook with no saved outputs, failing L3 #1a.
- holdout-split: chronological `initial_time_split(prop=0.8)`, 400/100 — wrong assumption: "`initial_split` is random" → no random splitter exists; a hand-rolled random split leaks the season and breaks every evidence number.
- cv-plan: `time_series_cv(initial=250, assess=30)`, `skip=0`, 5 folds — wrong assumption: "`skip` is the step size" → `skip=30` gives 3 folds with untested gaps; the per-fold oracle floor no longer lines up.
- group-semantics: `group` is a time-period label, not a cross-sectional panel — wrong assumption: panel → "heterogeneity", pooled random effects and a `Total` hierarchy that are pure artefacts (reconcile sums predictions for different dates).
- prior-scale: pymc priors wide on the raw scale, or on the z-scale after `step_normalize` — wrong assumption: the defaults `normal(0, 2.5)` are harmless → intercept 4.8 (truth 20), refinery 9.2 (truth 20), supply_index sign flipped, 6/9 coverage (m8, full data).
- interval-type: prediction intervals come from `conformal_predict` or `predict(type='predictive')` quantiles — wrong assumption: `type='conf_int'` is a prediction interval → about 26% coverage of y (interval for the mean).
- parallelism: `n_jobs=1` plus `JOBLIB_MULTIPROCESSING=0` — wrong assumption: library defaults → loky `PermissionError` in sandboxed runs (conformal cv+/jackknife+/enbpi/auto, `step_select_permutation`, `fit_resamples(n_jobs=2)`); `compare_conformal` silently returns `conf_method='failed'`; `step_select_hsic_lasso` silently keeps all 20 columns (EPERM swallowed by its keep-all fallback).
- formula-style: explicit term lists for formulas; `'target ~ .'` on a pre-selected frame for recipes — wrong assumption: `'target ~ . - group'`, or an explicit recipe formula whose term a step consumes → `mold` silently fits all 21–22 columns (group included), no warning.
- shim-policy: exactly **one** runtime compatibility shim (Granger `verbose=` under statsmodels 0.15), in one labelled cell, restored afterwards, reported as a defect. No HSIC shim (with `JOBLIB_MULTIPROCESSING=0` HSIC keeps 9 unshimmed, reviser-verified) and no econml shim — wrong assumption: "no shims" → Granger keeps all 20 and the scorecard reads a fallback as a selection; wrong assumption: "shim anything" → the notebook hides real defects or misattributes environment errors to the library.
- mlflow-store: `sqlite:///<OUT>/mlflow.db` — wrong assumption: default `./mlruns` → MlflowException (filesystem backend in maintenance mode).
- mcmc-budget: draws=300, tune=300, chains=2, `random_seed=1`, `check_convergence(rhat_threshold=1.05, ess_threshold=100)` stated in prose — wrong assumption: strict defaults (1.01/400) at this budget → `rhat_ok`/`ess_ok` False on healthy fits; wrong assumption: library defaults 2000/1000/4 → 30–45 min extra runtime.

---

# 0. What's already known (read first)

## 0.1 Evidence base and how to read grades
- **OBSERVED**: executed against gdist in the scratch venv and the output was read. **INFERRED**: read from source or composed from observed pieces, not run verbatim. **UNCOVERED**: not checked.
- OBSERVED at prep time is still a **hypothesis for you** (credence about 0.9) until you re-run it. The prep pass found dozens of chapter examples that are simply wrong: `evaluate(metrics=)`, `extract_outputs(conformal_alpha=)`, `mase(training_actuals=)`, `f1_score`, `step_corr`, `SimAnnealControl(restart_threshold=)`, `generate_recipe_grid(data=)`, sensitivity `method='scenario'`. The critics then found errors in this prompt's own draft (see the ledger's revision log). Base rate for "code runs as written" is low — including code in this prompt.
- Probe references look like `m3/p09` (mapper m3, probe p09); the ledger indexes them by chapter.

## 0.2 Environment and execution
**Facts** (OBSERVED unless noted):
- The repo venv `py-tidymodels2/` has Dropbox **online-only** site-packages: each module's first import blocks 4–8 s while Dropbox downloads the file. A first full import does finish (it took many minutes in prep) and later imports are fast once the files are local. The real blocker is that it lacks the notebook's extras. Missing: pymc, shap, mlflow, econml, SALib, prophet, neuralprophet, dash, nbformat, nbconvert, knockpy, PyALE. Present: statsmodels, lightgbm, xgboost, catboost, plotly, pmdarima, fastmcp, mcp. Its `py_parsnip` resolves to the repo through the editable install. Do not use it for this build. `.venv_dashboard_test/` symlinks to a nonexistent `/Users/matthewdeane/…` interpreter. Git is broken (`fatal: bad object HEAD`).
- A scratch uv venv outside Dropbox, with the repo on `PYTHONPATH`, imported all 20 packages (4.9 s warm) and ran every probe. L1 versions come from it.
- **Sandbox-only hazards** (macOS Seatbelt): writes under the real `~` are blocked (redirect `HOME`, `MPLCONFIGDIR`, `XDG_CACHE_HOME`); loky semaphores raise `PermissionError`; plotly `show()` tries a browser; MLflow telemetry host is blocked; **an nbclient kernel cannot start** (TCP bind → `PermissionError`; IPC transport → `ZMQError Operation not permitted`; IPC paths > 103 chars fail separately).
- Cold costs: first `py_recipes` import 21–29 s; first PyMC compile 35–140 s, later fits 4–13 s.
- Bash calls do not keep shell state: every call must `source "$ROOT/env.sh"` first.

**Setup — choose a fixed root once.** Pick a literal non-Dropbox path once (sandboxed: under `$TMPDIR`, e.g. `/tmp/claude-501/gdist44`; unsandboxed: e.g. `~/.venvs/pytm-gdist`), write it into `env.sh`, and never recompute it (a fresh `mktemp` per call would discard the PyTensor compile cache each time).

- **Option B (preferred if present):** the prep-pass scratch venv. If `/private/tmp/claude-501/-Users-mac-Library-CloudStorage-Dropbox-02-data-science-pytidymodels-ecosystem-py-tidymodels2/116a1731-69c4-588f-8fe3-99a88fd223b9/scratchpad/env.sh` exists, copy it to `$ROOT/env.sh`, append the lines marked (+) below, point `PYTENSOR_FLAGS` at `$ROOT/pytensor`, and use its `PY`.
- **Option A:** build a venv. *verify-first: not executed in the prep pass; uv flags `-r`/`--extra` exist in uv 0.11.7.* Network: pass `allowed_domains: ["pypi.org", "files.pythonhosted.org"]` on the install call.
```bash
ROOT=/tmp/claude-501/gdist44                  # literal; pick once
REPO=/Users/mac/Library/CloudStorage/Dropbox/02-data-science/pytidymodels-ecosystem/py-tidymodels2
mkdir -p "$ROOT"/home "$ROOT"/mpl "$ROOT"/pycache "$ROOT"/pytensor "$ROOT"/uvcache
cat > "$ROOT/env.sh" <<EOF
export ROOT=$ROOT REPO=$REPO PY=$ROOT/venv/bin/python PYTHONPATH=$REPO
export OMP_NUM_THREADS=1 MPLBACKEND=Agg PYTHONPYCACHEPREFIX=$ROOT/pycache UV_CACHE_DIR=$ROOT/uvcache
export PYTENSOR_FLAGS=compiledir=$ROOT/pytensor
export HOME=$ROOT/home MPLCONFIGDIR=$ROOT/mpl XDG_CACHE_HOME=$ROOT/home/.cache
# (+) the lines below are also appended in Option B
export JOBLIB_MULTIPROCESSING=0 LOKY_MAX_CPU_COUNT=1 MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=1
EOF
source "$ROOT/env.sh"
uv venv "$ROOT/venv" --python 3.12
uv pip install --python "$PY" -r "$REPO/pyproject.toml" \
  --extra bayes --extra interpret --extra mlflow --extra sql --extra causal --extra dashboard --extra mcp \
  --extra regime --extra sensitivity --extra hsic --extra knockoff --extra dev --extra notebooks
uv pip install --python "$PY" "prophet>=1.2.0"   # NOT [timeseries]/[all]: they pull neuralprophet/torch
"$PY" -c "import numpy,pandas,sklearn,pymc,pytensor,mlflow,nbclient,nbformat,nbconvert,IPython;print(numpy.__version__,pandas.__version__,sklearn.__version__,pymc.__version__,pytensor.__version__,mlflow.__version__,nbclient.__version__,nbformat.__version__,nbconvert.__version__,IPython.__version__)"
```
Expected: numpy stays 1.26.x (the `[bayes]` caps keep numpy<2). If the resolver pulls numpy 2, stop and report; do not force it. Redirecting `HOME` also hides any user-level `python3` kernelspec, so nbclient resolves the venv's own kernel.

**Execution ladder** (final run and any full run):
1. Try the kernel once: `cd "$REPO/_md" && "$PY" -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 --ExecutePreprocessor.kernel_name=python3 44-gdist-bayesian-end-to-end-workflow.ipynb`. Success → `gdist44_execution = 'nbclient-kernel'`, L3 #1b PASS.
2. On `PermissionError`/`ZMQError`/kernel death, run the **in-process executor** (reviser-verified with stdout, stderr, DataFrame results, an error cell, a matplotlib figure and a plotly figure; resulting .ipynb validated, 43 KB). Save it as `build/run_inproc.py`:
```python
import io, os, sys, base64, nbformat
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
NB = os.path.join(os.environ['REPO'], '_md', '44-gdist-bayesian-end-to-end-workflow.ipynb')
STOP = sys.argv[1] if len(sys.argv) > 1 else None          # optional: stop after cells tagged part:<STOP>.*
os.chdir(os.path.dirname(NB)); nb = nbformat.read(NB, as_version=4)
sh = InteractiveShell.instance()
sh.displayhook.write_output_prompt = lambda: None; sh.displayhook.write_format_data = lambda *a, **k: None
code = [c for c in nb.cells if c.cell_type == 'code']
last = max((i for i, c in enumerate(code, 1) if STOP and any(t.startswith('part:' + STOP + '.') for t in c.metadata.get('tags', []))), default=None)
for n, cell in enumerate(code, 1):
    with capture_output() as cap:
        r = sh.run_cell(cell.source, store_history=True)
    outs = []
    if cap.stdout: outs.append(nbformat.v4.new_output('stream', name='stdout', text=cap.stdout))
    if cap.stderr: outs.append(nbformat.v4.new_output('stream', name='stderr', text=cap.stderr))
    for o in cap.outputs: outs.append(nbformat.v4.new_output('display_data', data=o.data, metadata=o.metadata))
    for num in plt.get_fignums():
        buf = io.BytesIO(); plt.figure(num).savefig(buf, format='png', bbox_inches='tight')
        outs.append(nbformat.v4.new_output('display_data', data={'image/png': base64.b64encode(buf.getvalue()).decode(), 'text/plain': '<Figure>'}, metadata={}))
    plt.close('all')
    if r.result is not None:
        fmt, md = sh.display_formatter.format(r.result)
        if fmt: outs.append(nbformat.v4.new_output('execute_result', data=fmt, metadata=md, execution_count=n))
    if r.error_in_exec is not None:
        e = r.error_in_exec; outs.append(nbformat.v4.new_output('error', ename=type(e).__name__, evalue=str(e), traceback=[]))
    cell.outputs, cell.execution_count = outs, n
    if last is not None and n == last: break
nb.metadata['gdist44_execution'] = 'in-process-IPython (no kernel)'
nbformat.validate(nb); nbformat.write(nb, NB)
```
   Run it as `source "$ROOT/env.sh" && "$PY" "$REPO/.claude_plans/gdist_textbook_notebook_2026-09-29/build/run_inproc.py"`. Do not call `plt.show()` in cells (under Agg it only warns). With an argument (e.g. `run_inproc.py 3`) it stops after the last cell tagged `part:3.*` — a partial run for iteration only; the final run takes no argument. L3 #1b is then OPEN; put the step-1 command in the report's open items.
3. A static check (`jupyter nbconvert --to script --output-dir "$ROOT"` then running the .py from `$REPO/_md`) is allowed only as a syntax smoke test. It never counts as an execution and must not write into `_md/`.

The first code cell prints `sys.executable` and the key versions and asserts `numpy<2` and `pymc<5.26` (pymc via `importlib.metadata.version`). Check the venv prefix only if an env var such as `GDIST44_EXPECT_PREFIX` is set — never hard-code a machine path into the notebook.

## 0.3 The data and the known DGP (ground truth)
```
target = 20 + 1.5*diesel_crack + 0.3*brent - 0.2*crude_inventory_days + 20*refinery_utilization
         + 1.0*seasonal_factor + 5*winter_indicator - 0.15*product_inventory_days
         + 0.1*demand_index - 0.08*supply_index + N(0, 8^2)
```
- **Nine true signals. Eleven decoys with zero effect:** `wti` = brent + N(-2, 3²) and `dubai` = brent + N(-5, 3²) (collinear with brent); `temperature` = 15 + 10·sin(doy) + N(0, 5²) (a proxy for `seasonal_factor`); `gasoline_crack`, `jet_crack`, `economic_growth`, `industrial_production`, `shipping_cost`, `port_congestion`, `volatility_index`, `speculation_ratio`.
- **Deterministic calendar columns** (profiler): `seasonal_factor` = 8·sin(2π(dayofyear−1)/365) (max diff 8.9e-16); `winter_indicator` covers Jan 1–Mar 31 plus Dec **3**–31; row index mod 365 = `dayofyear−1` for every row; month dummies reconstruct winter with R² .985, Fourier K=1 .693, K=6 .926. Everything else is iid (no predictor autocorrelation).
- **FVM framing:** contemporaneous fundamentals, so this is **nowcasting**, not h-step forecasting of unknown regressors.

**Truth table.** Profiler: OLS on the true 9, first 400 rows, 90% t-intervals. sd(x) over all 500 rows (ddof=1). Expected |t| and power for n=400, σ=8.

| feature | true β | sd(x) | β·sd(x) (÷8) | OLS est [SE] | 90% CI covers | expected \|t\| / power | tier |
|---|---|---|---|---|---|---|---|
| Intercept | 20 | – | – | 11.77 [7.85] | yes | imprecise (refinery never near 0) | – |
| diesel_crack | 1.5 | 4.798 | 7.20 (.900) | 1.520 [.083] | yes | 18.2 / 1.00 | A |
| seasonal_factor | 1.0 | 5.608 | 5.61 (.701) | 0.971 [.081] | yes | 13.7 / 1.00 | A |
| brent | 0.3 | 14.72 | 4.42 (.552) | 0.262 [.028] | yes | 10.8 / 1.00 | A |
| winter_indicator | 5 | 0.494 | 2.47 (.309) | 4.331 [.907] | yes | 6.1 / 1.00 | A |
| crude_inventory_days | −0.2 | 11.35 | 2.27 (.284) | −0.204 [.035] | yes | 5.7 / 1.00 | A |
| refinery_utilization | 20 | 0.072 | 1.44 (.181) | 30.94 [5.55] | **no** | 3.6 / .95 | B |
| product_inventory_days | −0.15 | 8.667 | 1.30 (.163) | −0.117 [.047] | yes | 3.2 / .90 | B |
| demand_index | 0.1 | 10.01 | 1.00 (.125) | 0.080 [.041] | yes (p=.049) | 2.5 / .70 | C |
| supply_index | −0.08 | 9.927 | 0.79 (.099) | −0.042 [.040] | yes (p=.294) | 2.0 / .52 | C |

`GT_EFFECT` (importance ground truth) = |β|·sd(x) with the sd above; its order is diesel > seasonal > brent > winter > crude (winter 2.47 vs crude 2.27, so the 4th slot is fragile). The train-only version (m6) gives the same top-5 order.

**Verified numbers you will cite repeatedly** (OBSERVED):
- **Noise floors.** Oracle test RMSE **7.309** (realised test noise sd 7.286, mean −0.93); oracle train 7.961. 90% band for the RMSE of 100 iid N(0, 8²) draws: [7.06, 8.92]. Monte Carlo (m2/p14): OLS-9 test RMSE 95% band [6.98, 9.22] given the same X; gap (OLS-9 − oracle) 1/50/99% quantiles −0.177/0.104/0.516, P(gap < −0.3) = 0.001. Population R² ≈ .657 (profiler, var(signal) 122.6; m1 quoted ~.633 — re-derive). Calendar-only floor √(64+81) = 12.05.
- **Collinearity.** r: brent–wti .980, brent–dubai .979, wti–dubai .963, temperature–seasonal .824; no other pair > .5. VIF (all 20, full data): brent 46.7, wti 26.9, dubai 25.4; true-9 max VIF 1.19. Adding wti and dubai inflates brent's SE ×6.8 (.024 → .163).
- **Sampling artefacts in seed 42** (legitimate noise, not method failures): refinery_utilization sits z = 1.91 from truth on the full data (1.97 on 400 rows; noise–regressor r = +.089/+.101); over replicate seeds 1000–1199 with 1.645·SE intervals, 4.5% reach |z| ≥ 1.9 (m8/p13; Monte Carlo expectation 5.7% ± 1.6% under normality). volatility_index is a false discovery (p = .024 full, .047 at 400).
- **Group** has no effect: Chow F = 1.302, p = .226; `is_med` dummy −0.075 (p = .918); true-residual t-test p = .94. The +7.1 train→test mean shift is seasonal composition (train/test means 79.41/86.52; seasonal part 2.12 → 9.75).
- **Time structure.** Target ACF .16–.24 at lags 1–14 (Ljung-Box Q14 = 294), all calendar-induced; true-9 residuals white (LB p .20–.42). ADF on the raw target: p = .1155 (AIC, 13 lags) vs p = 1.25e-5 (BIC); KPSS rejects; the deseasonalised target is stationary. **Never difference the target.**

## 0.4 Top verified landmines (full list with evidence: ledger Part D)
| # | Landmine (OBSERVED unless marked) | Fix |
|---|---|---|
| 1 | `mold` rewrites the **entire RHS** whenever the data has a datetime column and the RHS contains any `.` (`'target ~ . - group'`, `'. - wti'`, `+ I(x**2)`, even `I(brent*0.5)`). No warning (m1/p10–11, `py_hardhat/mold.py` 237–265). | Explicit term lists or pre-dropped columns; print the coefficient variables. |
| 2 | An explicit **recipe** formula whose term a step consumes (`step_dummy`, `step_pca`) silently fits ALL columns: 21 or 19 terms (m3/p14–15). | `recipe(frame,'target ~ .')` + `step_rm`; assert the term list. |
| 3 | `fit_nested` with `add_recipe` ignores the recipe formula's RHS: 21 coefficients instead of 3 (m7/p08). | Subset the columns before `fit_nested` (m7/p15). |
| 4 | `evaluate()`/`extract_outputs()` take no `metrics=`/`conformal_alpha=`; `extract_preprocessed_data` requires `data`; R² is `r_squared`; no `.engine_fit`; **WorkflowFit has no `extract_fit_engine()` and no `fit_data`** (critic-api/pE, reviser). | `evaluate(test)`, filter `split=='test'` or use yardstick; engine object via `wf_fit.extract_fit_parsnip().extract_fit_engine()` or `.extract_fit_parsnip().fit_data['model']`. |
| 5 | `stats[stats.metric=='rmse'].iloc[0]` is the **train** RMSE; pymc and quantile_reg write no test rows. | Filter `split=='test'` or yardstick on `predict`. |
| 6 | `predict(type='conf_int')` is an interval for the **mean**: 26% coverage of y (statsmodels), 20–26% (pymc). | `conformal_predict(n_jobs=1)` or `type='predictive'` quantiles. |
| 7 | pymc default priors `normal(0,2.5)` are raw-scale → prior-data conflict (6/9 covered). `half_cauchy(0, 2)` parses to beta=0 → SamplingError. `half_normal` unsupported. `linear_reg(engine='pymc', prior_…=)` → TypeError. | `linear_reg().set_engine('pymc', prior_…=…, level=0.90)`, `half_cauchy(10)`, z-scale priors. |
| 8 | `pymc_hierarchical` silently **ignores** `prior_coefs`/`prior_intercept`. | `prior_fixed_coefs`, `prior_group_intercept_mean`/`_sd`; `Workflow.fit_global` injects `group_col`. |
| 9 | `check_convergence(WorkflowFit)` → AttributeError; at 300 draws the defaults (1.01/400) fail (max rhat 1.017, min ESS 397 in the dry run). | Pass `wf.extract_fit_parsnip()`; state 1.05/100 in prose. |
| 10 | loky `PermissionError` in sandboxed runs: conformal cv+/jackknife+/enbpi/auto, `step_select_permutation`, `fit_resamples(n_jobs=2)`, `forecast(conf_level=)`; `compare_conformal` fails **silently**; HSIC's keep-all fallback swallows the EPERM. | `JOBLIB_MULTIPROCESSING=0`, `n_jobs=1`, `joblib.parallel_config(backend='threading')` for `compare_conformal`. |
| 11 | `step_select_knockoff` default `statistic='lasso_coef'` → keep-all fallback; Granger under statsmodels 0.15 → keep-all (20 kept unshimmed, 7 shimmed); `step_select_for_model('linear')` → passthrough; `block_permutation` with BY-FDR → top-1. | `statistic='lasso'` after `step_normalize`; the Granger shim; parsnip model names; `fdr_method=None`; always record warnings. |
| 12 | `step_vif` drops the causal `brent` with `dubai` and **keeps the decoy wti**, at every threshold and method. `must_keep` cannot restore a column an earlier step dropped. `Recipe.step_select_domain_constraints` always raises TypeError. | VIF as diagnostic only; `rec.add_step(StepSelectDomainConstraints(...))` placed **before** VIF (OBSERVED, critic-api/pC: keeps brent, drops wti and dubai). |
| 13 | GA NSGA-II with `metric='rmse'` is sign-inverted: the knee picks 5 pure decoys; `_final_fitness` stores **negated** RMSE. | `metric='r_squared', maximize=True`; report `-_final_fitness`. |
| 14 | `step_date` drops `date` (default `keep_original_date=False`), so a later `step_fourier('date')` is a silent no-op. `step_dummy` keeps ALL levels. `step_novel` creates no `_new` column. `step_target_encode` leaks in-sample. `step_corr` does not exist. | Fourier first or `keep_original_date=True`; `step_rm` one dummy; target encoding out-of-sample only; `step_select_corr`. |
| 15 | `time_series_cv`: `skip` is an extra gap; `slice_limit` keeps the **earliest** folds. `TuneResults.collect_metrics()` returns per-fold rows and takes no arguments. `select_by_one_std_err` picks the **least** regularised model. Tuned `WorkflowSet` summaries pool configs. `iterative_search` reports a per-round best and expands the **last** formula. | `skip=0`; aggregate folds yourself; manual one-SE rule; group by `.config`; drive `IterationState` in an explicit loop. |
| 16 | `py_yardstick.ljung_box` always NaN under statsmodels 0.15. `mase` takes `train=`, but `rmsse` takes `training_data=` (`train=` → ValueError). `crps(std=<scalar>)` → IndexError. `metric_set` silently drops `mase`/`rmsse` without `train`. | `acorr_ljungbox`; `mase(y, p, train=tr.target)`, `rmsse(y, p, training_data=tr.target)` or `metric_set(rmse, mase, rmsse)(y, p, train=tr.target)`; `crps(y, mean=p, std=np.full(len(y), s))`. |
| 17 | `causal_forest`/CausalForestDML: `TypeError LassoCV … n_alphas` (econml 0.16.0 + sklearn 1.9.0). Meta-learners reject non-binary treatment. `estimate_ate` CI bootstraps a fixed CATE vector (overconfident). | try/except; hand-rolled DML for continuous treatment; `aipw_ate` as primary interval. |
| 18 | `forecast(horizon)` without `new_data` raises for any exogenous model. `arima_reg()` default orders = ARIMA(0,0,0) = the mean. `naive_reg` RMSE 20.9 (no persistence). | Nowcast with `predict(test)`; explicit orders; `null_model` baseline. |
| 19 | `NestedWorkflowFit.reconcile` pairs groups **by position**, not date. TopDown with signed residuals → daily RMSE 454. `create_vintage_data` noises binary/calendar columns. `VintageCV` without `outcome_col` scores against first release. `rank_results` shows `n_vintages=1`, `std` NaN. | Temporal hierarchy via `from_matrix`; explicit TopDown proportions; repair calendar columns; `outcome_col='target'`; own dispersion. |
| 20 | `ModelStory(causal_graph=)` ignored; `importance='coefficients'` scale-dependent; StorySet headline R² in-sample; `analyze_interactions` on RF takes 33 s. | Label domain priors as priors; pick models from `rank_results`. |
| 21 | Sensitivity: no `method='scenario'`; `metric='rmse'` → ValueError; misspelt kwargs **silently swallowed**; tornado/OAT shocks are % of level (scale, not importance); PFI on the test window ranks `seasonal_factor` 9th. | sklearn scorer names; assert on `.metadata`; PFI on train/full/CV folds. |
| 22 | MCP tools: `inspect.signature` misleads (`ctx` first); `list_feature_selection_steps` in `tools.metadata`; `evaluate_model` on fitting data inflates R² (.658 vs .582); 0 prompts (fastmcp 4.0.10). | All-keyword calls; quote held-out metrics only. |
| 23 | Dash `app.run_server` obsolete (even `hasattr` raises). `plot_decomposition(period=365)` → ValueError (500 < 730 rows). | Build the app object only; Fourier terms for annual seasonality. |
| 24 | `initial_time_split` does NOT sort (unsorted → raises). `gap=` silently swallowed (use `lag=`: 400/93). `drop_na_target` inert without `target=`. | Sort first; `lag=`; `target='target'`. |
| 25 | `py_visualize` plotting functions have no `show=` parameter → TypeError (dry run, reviser `inspect`). | Display the returned Figure; see L4 #8. |
| 26 | The pymc engine ignores `cores=`; chains run as 2 processes; fork warning in multithreaded parents. | Record as defect; `chains=1` only if a hang occurs. |

## 0.5 Where the evidence disagrees (resolve in the notebook; log as priors or notes)
1. **Scale-aware pymc coverage.** m2/p11: 9/9 on train at the default level 0.95 (INFERRED; no `level=`). m8/p02: 8/9 on full data at 0.90 (miss: refinery). Dry run: WIDE on train at 0.90 → 8/9 (refinery [21.4, 38.8] the miss), sigma 90% [7.50, 8.46]; z-scale on train → 8/9. Run on train with explicit `level`; quote m8's full-data figure as a labelled comparison.
2. **Leakage alarm.** m3's "test RMSE < ~7 ⇒ leak" is miscalibrated (m2: 2–3% false-alarm rate). **Adopt the oracle-relative rule** RMSE_model < RMSE_oracle(same test) − 0.3 and show why the absolute rule misfires.
3. **Population R²** .657 (profiler) vs ~.633 (m1). Re-derive and say which variance each uses.
4. **vfold vs tscv optimism for OLS**: m1 +0.12 (4-fold/6-month design, dot-formula variant), m5 −0.05 (canonical 5 folds). Both within 1 SE → "small on gdist, because fundamentals and noise are iid" (H07).
5. **Shims**: resolved by the shim-policy switch variable (Granger only).
6. **Conformal numbers differ by model** — not contradictions: lin9 (sklearn) split .92/27.39, cv+ .93/27.42, jackknife+ and auto .92/26.70 (m6, critic-api); lin20 split .94/28.76 (m9); statsmodels true-9 split .92/27.39 (m2). One canonical model per table.
7. **Variable names differ across probes.** Normalise every ported cell to the canonical Part 0 names: `TRUE_COEF` (with Intercept), `SIG`, `BETA`, `DECOY`, `ALL20`, `F_TRUE`, `F_ALL`, `GT_EFFECT`, `tr`/`te` (group-dropped train/test). Aliases to map: m1/m8 `TRUE` includes `'Intercept'`, m2/m3/m6/m9 `TRUE` is 9 slopes, m4 `TRUE` is a list; `PREDS` (m9), `PRED` (m4), `ALL` (m6), `FEATS` (m2) → `ALL20`; `F9`/`f9`/`f_true` → `F_TRUE`; `f_all`/`fall` → `F_ALL`; `dat`/`model_df` → `tr`; m3's `decoys` includes `'group'`; m6's `rmse` lambda shadows yardstick `rmse` (don't); m5's `from scipy import stats` collides with the `stats` frame from `extract_outputs()` → always `import scipy.stats as sps`.

---

# 1. Bayesian operating principles

## 1.1 Agent discipline (applies to you, the builder)
1. **Every claim is a hypothesis until you have executed it** — prep OBSERVED items (~0.9 credence), critic corrections, and this prompt's snippets alike.
2. **Grade everything** OBSERVED / INFERRED / UNCOVERED (cell tag `grade:`), with a reason whenever not OBSERVED.
3. **Evidence moves credences by rule, not by feel.** The notebook's posteriors come only from `update_part` (§1.2). In `round_log.md`, give each surprise a likelihood ratio in words and numbers ("strong, ~10:1: 9/9 vs expected 0.63").
4. **Check adversarially, within a cap**: one break attempt per Part (wrong dtype, a consuming step order, missing `train=`, the `n_jobs` path). A Part with zero pitfalls is itself suspicious.
5. **Prefer the narrower true claim**: "No selector beat all-20 OLS by more than the RMSE sampling SE (~0.57) on this seed", not "selection doesn't help".
6. **Do not fabricate** data, outputs, APIs or results. A cell that genuinely fails, isolated in try/except with its error shown and tagged `landmine`/`defect`, is a legitimate teaching cell.
7. **Report defects; do not fix them.** Keep a running defects list (the ledger seeds about 40).

## 1.2 The notebook's analytic spine
The notebook teaches the Bayesian workflow *on* a problem whose answer is known.

**Pre-registered priors and resolution rules (Part 0.2, tagged `priors`).** Written before any data summary. *Mechanics reviser-executed on toy inputs; port and re-run.*
```python
import hashlib, json, collections
ROWS = [...]   # (id, hypothesis, naive_prior, prep_credence) — the 41 rows of §1.4
TESTS = [...]  # (id, part, rule, LR) — the rules of §1.4, verbatim; one hypothesis may have several tests
PRIORS = pd.DataFrame(ROWS, columns=['id', 'hypothesis', 'prior', 'prep_credence'])
PRIORS['posterior'] = PRIORS['prior']; PRIORS['resolved'] = 'open'; PRIORS['evidence'] = ''
FROZEN = hashlib.sha256(json.dumps([ROWS, TESTS]).encode()).hexdigest()[:12]; print('pre-registration hash', FROZEN)
EVID = {}      # evidence cells write NUMBERS (or bools/lists) here, never posteriors
def update_part(part):
    for hid, p, rule, lr in TESTS:
        if p != part: continue
        i = PRIORS.index[PRIORS.id == hid][0]
        try: r = bool(eval(rule, {'EVID': EVID, 'abs': abs}))
        except Exception as e:   # missing EVID key (failed/cut cell) or a bad value (None, wrong type)
            PRIORS.loc[i, 'evidence'] += f' [P{part}: {type(e).__name__} {e}]'
            if part == max(t[1] for t in TESTS if t[0] == hid): PRIORS.loc[i, 'resolved'] = 'open'
            continue
        q = PRIORS.loc[i, 'posterior']; odds = q / (1 - q) * (lr if r else 1 / lr)
        PRIORS.loc[i, 'posterior'] = odds / (1 + odds); PRIORS.loc[i, 'resolved'] = 'T' if r else 'F'
        PRIORS.loc[i, 'evidence'] += f' [P{part}: {r}, LR {lr}]'
    ids = sorted({t[0] for t in TESTS if t[1] == part})
    print(PRIORS[PRIORS.id.isin(ids)].round(3).to_string(index=False))
    PRIORS.to_csv(os.path.join(OUT, 'priors.csv'), index=False)
```
- The posterior starts from the **naive prior** and is multiplied by the pre-registered LR (or 1/LR when the rule is False). A hypothesis with several tests is updated sequentially — the Part 1 posterior is the Part 4 prior. The last test's value is the resolution.
- LR scale, fixed in §1.4: **30** = deterministic API/behaviour check (reproducible, not sampling); **10** = statistical check with a wide margin; **3** = single-seed statistical check near its threshold.
- A missing EVID key or any error while evaluating a rule (a failed or cut cell) skips that test. The row keeps its previous posterior, and `resolved` is reset to `open` if the skipped test was its last pre-registered one. That way a hypothesis is never Brier-scored on an earlier test alone. Never back-fill a value by hand.
- If a rule must change after Round 0 (e.g. an EVID key is renamed), keep the original hash, log the change as a **protocol deviation** in `round_log.md` and the report.
- **Part 9 Brier scores:** primary = prep credence vs resolved (a real forecast: "will re-execution reproduce this?"); secondary = naive prior vs resolved, with the caveat that these priors were written by an author who knew the DGP and prep results (illustrative, hindsight-selected). Exclude `open` rows from both and print how many. The posterior is not scored — it is computed from the same evidence that resolves it.

**Coverage and scoring bookkeeping (also Part 0.2).** `COVERAGE = []`, `CALLS = collections.Counter()`, `SCORE = []`, with helpers:
- `use(*pkgs)`: `CALLS.update(pkgs)` — call it right after each package API call succeeds.
- `cover(chapter_file, sec, check, value, passed)`: append a row from a value computed at runtime (`chapter_file` is the real filename, e.g. `05-spending-our-data.md`).
- `score(category, quantity, estimate, truth, metric, passed)`: append to the DGP scorecard; `category` ∈ coefficient, selection, interval, effect, elasticity, importance.
- The MCP direct-call shim (`mcp_ctx`, `mcp_call`, ported from ledger Ch37 / m9/p07) is defined here too, so Part 1.7 can use it.

**Bayesian content of the Parts:**
- **Prior predictive checks** before any PyMC fit: observed target mean 80.8, sd 13.2; the default prior implies sd ≈ 600 and the wide prior ≈ 9,000 (unseeded Monte Carlo; 610/8,742 on one run, 620/9,350 on another). Assert only orders of magnitude (e.g. sd > 20× 13.2).
- **Posterior checks:** PPC p-values, convergence (rhat, ESS, divergences), predictive-interval vs credible-band coverage, LOO signal9 vs all20.
- **Calibrate every estimate against the DGP** via `score(...)`: coefficients (coverage, z); selected features (precision/recall on the true 9; Brier of inclusion credences); intervals (coverage, width vs the oracle 90% width 2·1.645·8 = 26.32); effects (winter ATE = 5, refinery = 0.2 per pp); elasticities (β·x̄/ȳ); importances (vs `GT_EFFECT`, **not** raw β — refinery's β = 20 misleads).
- **One seed cannot test coverage:** replicate cell over seeds 1000–1199 (OLS surrogate). Frame single-seed misses such as refinery as expected.
- **Sequential updating:** fit GOE_NW, `WorkflowFit.update` with GOE_MED, compare with the full batch.
- **Bayesian model comparison:** LOO/WAIC; a conjugate paired-difference posterior on CV-fold RMSE (Student-t: P(A better), P(ROPE), 95% interval); optional hierarchical PyMC perf_mod; GP-surrogate tuning (`tune_bayes`) framed as Bayesian optimisation.
- **Decision-level summary:** posterior inclusion credences per feature (2.9 → 4.4b), scored against truth.

## 1.3 Why feature selection comes *before* feature engineering
The user's order (EDA → FS → FE → models) is also right for this data. Say so in the notebook:
1. The DGP is defined on the **raw** fundamentals, so precision/recall against the true 9 is only well-defined there; screen first.
2. Raw screening shows which traps come from the data itself: the collinear price block, the seasonal proxy `temperature`, the underpowered `supply_index`/`demand_index`, the chance false positive `volatility_index`.
3. Engineering then **changes the candidate set** (Fourier/month terms rebuild `seasonal_factor`/`winter_indicator`; PC1 replaces brent/wti/dubai; lags add columns), so selection is **repeated inside recipes after engineering** (3.11), scored on DGP-equivalent terms.

## 1.4 Pre-registered priors ledger (41 rows)
*Naive prior* = illustrative naive-practitioner prior, **authored after the prep pass** (the notebook says so in 0.2). *Prep credence* = the prompt author's post-probe belief that re-execution will resolve the rule True. Each rule is a Python expression over `EVID`; the Part is where its update cell runs; the key's producing cell is in brackets.

| id | hypothesis (atomic) | naive prior | prep cred. | test(s): Part → rule [EVID key from §] | LR |
|---|---|---|---|---|---|
| H01 | `group` has zero true effect | .90 | .97 | P1 → `EVID['resid_group_p'] > 0.05 and EVID['chow_p'] > 0.05` [1.5]; P4 → `EVID['nested_max_gap_se'] < 2 and EVID['panel_icc'] < 0.01` [4.11] | 3; 3 |
| H02 | Marginal \|r\| ranks `temperature` above most (≥5) true signals | .70 | .98 | P1 → `EVID['n_signals_below_temperature'] >= 5` [1.3] | 10 |
| H03 | A log-transform of the target is unwarranted | .85 | .97 | P1 → `abs(EVID['target_skew']) < 0.5` [1.2] | 10 |
| H04 | The target is non-stationary and should be differenced | .30 | .03 | P1 → `EVID['adf_p_deseason'] > 0.05` [1.4] | 10 |
| H05 | The holdout floor is ~7.3, not 8 | .50 | .98 | P1 → `EVID['test_noise_rmse'] < 7.6` [1.6] | 10 |
| H06 | The train→test mean shift is mostly seasonal composition | .70 | .97 | P1 → `EVID['shift_seasonal_part'] / EVID['shift_total'] > 0.7` [1.6] | 10 |
| H07 | Random-fold CV optimism for OLS-20 is < 0.2 RMSE | .50 | .85 | P5 → `abs(EVID['cv_rmse_tscv_ols20'] - EVID['cv_rmse_vfold_ols20']) < 0.2` [5.4] | 3 |
| H08 | ≥80% of non-fallback selectors (VIF excluded) keep all five Tier-A signals | .80 | .90 | P2 → `EVID['tierA_all_frac'] >= 0.8` [2.3] | 3 |
| H09 | supply_index and demand_index are selected inconsistently | .60 | .90 | P2 → `0.1 < EVID['vote_supply_index'] < 0.9 and 0.1 < EVID['vote_demand_index'] < 0.9` [2.9] | 3 |
| H10 | `step_vif` drops brent and keeps the decoy wti | .50 | .97 | P2 → `'brent' in EVID['vif_removed'] and 'wti' not in EVID['vif_removed']` [2.4] | 30 |
| H11 | Conditional linear selectors beat tree/importance selectors on F1 | .70 | .92 | P2 → `EVID['f1_linear_median'] > EVID['f1_tree_median']` [2.3] | 3 |
| H12 | Knockoff, as called by default, controls FDR | .60 | .30 | P2 → `EVID['knockoff_default_fdp'] <= EVID['knockoff_default_q']` [2.5] | 10 |
| H13 | Selection credibly improves CV RMSE over all-20 OLS | .40 | .15 | P2 → `EVID['sel_gain'] > 2 * EVID['sel_gain_se']` [2.10] | 3 |
| H14 | GA NSGA-II with an RMSE objective is sign-inverted | .10 | .95 | P2 → `EVID['nsga_rmse_knee_n_decoys'] >= 3` [2.7] | 10 |
| H15 | Fourier(365, K=1) sin has \|r\| > .99 with `seasonal_factor` | .80 | .99 | P3 → `EVID['r_fourier_seasonal'] > 0.99` [3.1] | 30 |
| H16 | A target lag adds signal *conditional on the fundamentals* | .20 | .03 | P3 → `EVID['lag_p_conditional'] < 0.05` [3.3] | 10 |
| H17a | Price-block PC1 explains > 90% of block variance | .80 | .99 | P3 → `EVID['pc1_var_ratio'] > 0.90` [3.5] | 30 |
| H17b | Global PCA(5) hurts test RMSE by > 0.5 vs raw-20 | .60 | .95 | P3 → `EVID['rmse_pca5'] - EVID['rmse_raw20'] > 0.5` [3.5] | 10 |
| H17c | PLS(5) stays within 0.2 test RMSE of raw-20 | .70 | .90 | P3 → `EVID['rmse_pls5'] - EVID['rmse_raw20'] < 0.2` [3.5] | 3 |
| H18 | An explicit recipe formula silently widens when a named term is consumed | .30 | .90 | P3 → `EVID['n_terms_explicit_recipe'] > EVID['n_terms_intended']` [3.9] | 30 |
| H36 | MCP recipe recommendations are informative about this DGP | .40 | .10 | P3 → `EVID['mcp_has_collinearity_filter'] and EVID['mcp_n_lag_rolling_on_iid'] == 0` [3.10] | 3 |
| H19 | Some tree or boosting model beats OLS-20 on test RMSE | .20 | .05 | P4 → `EVID['best_tree_test_rmse'] < EVID['ols20_test_rmse']` [4.3] | 10 |
| H20 | Default pymc priors cover ≥ 8/9 slopes at 90% | .50 | .05 | P4 → `EVID['cov90_default'] >= 8` [4.4] | 10 |
| H21 | Wide raw-scale priors cover ≥ 8/9 slopes at 90% | .75 | .55 | P4 → `EVID['cov90_wide'] >= 8` [4.4] | 3 |
| H22 | The sequential update lands within 1 posterior sd of the full batch | .60 | .92 | P4 → `EVID['update_max_abs_z'] <= 1.0` [4.5] | 10 |
| H23 | `predict(type='conf_int')` works as a 95% prediction interval | .30 | .02 | P4 → `EVID['cov_confint_ols9'] >= 0.84` [4.2] | 30 |
| H25 | LOO prefers the 9-signal model over all 20 by > 2 dse | .70 | .85 | P4 → `EVID['loo_elpd_diff'] > 2 * EVID['loo_dse']` [4.4] | 10 |
| H26 | `dynamic_reg` converges at the notebook budget | .40 | .05 | P4 → `EVID['dlm_max_rhat'] < 1.05` [4.9] | 10 |
| H37 | The single 100-row test reproduces the CV ordering of true9 vs all20 | .60 | .10 | P5 → `(EVID['test_rmse_true9'] < EVID['test_rmse_all20']) == (EVID['cv_rmse_true9'] < EVID['cv_rmse_all20'])` [4.2, 5.5] | 3 |
| H24a | Split-conformal and pymc-predictive 90% intervals both cover within .90 ± .06 | .75 | .93 | P6 → `abs(EVID['cov_conformal_split'] - 0.90) <= 0.06 and abs(EVID['cov_pymc_predictive'] - 0.90) <= 0.06` [6.2, 4.4] | 3 |
| H24b | Split-conformal 90% width is within 10% of the oracle 26.32 | .70 | .85 | P6 → `abs(EVID['width_conformal_split'] / 26.32 - 1) <= 0.10` [6.2] | 3 |
| H27a | SHAP mean\|φ\| top-4 of linear true-9 = `GT_EFFECT` top-4 | .80 | .95 | P6 → `EVID['shap_top4_lin9'] == 4` [6.1] | 3 |
| H27b | SHAP top-4 of the random forest = `GT_EFFECT` top-4 | .60 | .35 | P6 → `EVID['shap_top4_rf'] == 4` [6.1] | 3 |
| H28 | A stack or ensemble beats true-9 OLS on test | .25 | .15 | P6 → `EVID['stack_test_rmse'] < EVID['ols9_test_rmse']` [6.3, 4.2] | 3 |
| H29 | PFI on the test window under-ranks `seasonal_factor` vs train | .50 | .95 | P6 → `EVID['pfi_rank_seasonal_test'] >= EVID['pfi_rank_seasonal_train'] + 3` [6.4] | 10 |
| H30 | AIPW with seasonal adjustment covers the winter ATE = 5 | .60 | .80 | P6 → `EVID['aipw_winter_lo'] <= 5 <= EVID['aipw_winter_hi']` [6.5] | 3 |
| H31 | `causal_forest` runs and recovers refinery ≈ 20 (within 2 SE) | .70 | .02 | P6 → `EVID['cf_ok'] and abs(EVID['cf_refinery'] - 20) < 2 * EVID['cf_refinery_se']` [6.5] | 30 |
| H32 | Reconciling on the `group` hierarchy is degenerate (no same-date pairs) | .85 | .97 | P7 → `EVID['group_recon_same_date_pairs'] == 0` [7.1] | 30 |
| H33 | `VintageCV` without `outcome_col` scores against the first-release target | .30 | .97 | P7 → `not EVID['vcv_default_target_equals_final']` [7.2] | 30 |
| H34 | py_story narratives are trustworthy without guarding | .50 | .20 | P8 → `EVID['story_unguarded_defects'] == 0` [8.1] | 10 |
| H35 | KS drift flags ≥ 2 date-driven features and ≤ 3 of the 17 iid ones | .70 | .85 | P8 → `EVID['drift_flags_datedriven'] >= 2 and EVID['drift_false_pos'] <= 3` [8.2] | 3 |

Notes: H31's rule short-circuits when `cf_ok` is False (set it in the except branch). "Date-driven" in H35 = `seasonal_factor`, `winter_indicator`, `temperature`. H08's selector families and H11's family labels are the `family` column of the 2.3 scorecard (conditional-linear, tree/importance, filter, search).

---

# 2. Chapter coverage map (all 36 files)
Fit codes: **N** natural, **A** adapted, **D** degenerate (the notebook says why and shows the honest adaptation). Every row's check becomes at least one `cover(...)` call.

| Ch | Title | Part.§ | Fit | What the section does on gdist | Ground-truth check |
|---|---|---|---|---|---|
| 01 | Software for Modeling | 0.3–0.5, 4.2–4.3 | A | Markdown: the 3 model purposes on gdist; `ModelSpec` immutability; canonical pipeline (with the `evaluate(metrics=)` bug fixed) in 4.2; 3-engine boost swap in 4.3 | Canonical OLS (F_ALL, group dropped) test 7.363 ≈ 1.007× oracle; true-9 7.456; dot-formula incl. group 7.661 shown as a landmine #1 demo |
| 02 | Python DS primer | 1.1 | N | pandas audit: missingness, frequency, doy alignment, `groupby(group)` date ranges (Cell 02.2), `read_sql` via DuckDB, melt → pivot round trip (Cell 02.4) | 0 NaN; freq 'D'; alignment True; round trip equal |
| 03 | Modeling fundamentals | 0.5, 2.1 | N | `mold`/`forge` (date excluded, unseen level); kitchen sink with VIF and the RF decoy trap | brent SE ×6.8; `temperature` 3rd in RF |
| 04 | Ames data → gdist dictionary | 1.2–1.5 | A | Data dictionary by economic role; log prior rejected; no NaNs/high cardinality (said aloud); correlations; group-residual test | Top-9 by \|r\| holds 3 decoys; Fourier recovers [0, 8, 0]; residual group p=.94 |
| 05 | Spending our data | 1.6 | N | Time split, `describe`, `lag` vs `gap`, unsorted error, 3-way split, `drop_na_target` on a masked copy, tscv folds, group resamplers as degenerate (vfold contrast moved to 5.4) | Test noise sd 7.29; +7.1 shift is seasonal |
| 06 | Fitting with parsnip | 4.1–4.2 | N | spec→fit→predict→evaluate; `manual_reg` oracle; `null_model` vs `naive_reg`; ARIMA AR(1)+exog | Oracle 7.309; null 13.42; naive 20.88; ar.L1 = −0.07 |
| 07 | A model workflow | 4.2, 6.2 | N | Formula vs recipe path (identical OLS), branching, extractor landmines, nowcast vs `forecast()` | Recipe = formula to 1e-12; conf_int covers 26% |
| 08 | Recipes | 3.1–3.4, 3.9 | N | Fourier/date scored against the DGP; step-order landmine; selectors; lags, rolling, naomit; suffixes; canonical recipe | r(sin, seasonal) = 1.0000; conditional lag coef 0.000 (p=.998) |
| 09 | Judging effectiveness | 5.1–5.3 | N (+A) | Metric panel; mase/rmsse/aic/crps/pinball; diagnostics (broken ljung_box); MC sampling distribution; `group_evaluate`; **5.1b (A)** classification on the labelled `high_spread` from 4.8 with `f_meas`, `roc_auc`, `bal_accuracy`, `brier_score` | OLS-9 7.456 ∈ [6.98, 9.22]; logistic_bayes ROC-AUC vs the oracle classifier's ceiling |
| 10 | Resampling | 1.6, 5.4 | N | Fold geometry and per-fold oracle floor (1.6); `fit_resamples`; vfold vs tscv contrast; nested/global CV caveat (5.4) | Mean CV RMSE 8.137 vs floor 7.98 |
| 11 | Comparing with resampling | 5.5 | N | 3×3 WorkflowSet; `rank_results`; autoplot; **Bayesian paired posterior**; optional PyMC perf_mod | true9_lr first; P(true9 < all20) = .91 paired vs .675 pooled |
| 12 | Tuning and overfitting | 5.6 | N | Overfit xgb (train 0.001 / test 9.44); `tune()` grids; elastic net cannot beat the floor; manual one-SE rule | Tuned 8.317 ≈ untuned OLS-20 8.318 |
| 13 | Grid search | 5.7 | N | `show_best`/`select_best`/`finalize`; `tune_random`; RF grid | Finalized test 7.362; RF ≥ 9.76 CV |
| 14 | Iterative search | 2.8, 5.8 | A | `tune_bayes` (GP), simulated annealing, genetic, racing on boost_tree; explicit `IterationState` backward elimination | Elimination keeps wti for brent (8.127 < 8.137, winner's curse) |
| 15 | Screening many models | 2.2, 5.9 | N | Single-predictor screen scored against the answer key; recipe grid; desirability/pareto/MetricSet; per-config tuned sets | 6/9 true in the top 9; demand_index 19th |
| 16 | Dimensionality reduction | 3.5 | A | PCA on the price block (natural); global PCA/PLS/ICA/KPCA; WorkflowSet with tscv | PC1 98.3%; pca5 10.22 vs pls5 7.34 |
| 17 | Encoding categoricals | 3.6 | A | Dummy trap and fix; novel levels (NW→MED months); `step_other`; target-encoding leakage; cyclic encoding; WoE as **D** | Group CI covers 0; TE in-sample .453 > cross-fit .395 |
| 18 | Explaining models | 6.1 | N | SHAP additivity; slope vs β; top-4 vs `GT_EFFECT`; RF interactions null; raw-path TS guard; per-period SHAP (Cell 18.6, labelled "period, not panel") | Additivity 4e-14; lin 4/4, RF 3/4 |
| 19 | Trusting predictions | 6.2 | A | Coverage/width per conformal method vs oracle 26.32; calibration curve; `WorkflowSet.compare_conformal` (in-sample) | split .92 / 27.39 |
| 20 | Ensembles | 6.3 | A | Leak-free holdout and OOF stacking; residual correlation; expected null result | Stack ≥ lin9 7.456; OOF weight 100% lin9 |
| 21 | Time-series forecasting | 4.10 | A | Univariate TS vs regression; `forecast()` needs X, so nowcast; calendar-only h-step; Ljung-Box; tscv WorkflowSet | Univariate 11.3–13.4 vs floor 12.05; LB p ≥ .24 |
| 22 | Bayesian modeling | 4.4–4.8, 4.4b | N | **The spine.** Prior predictive; default vs wide vs z-scale priors; convergence; conf_int vs predictive; PPC; LOO; inclusion credences; update NW→MED; hierarchical; replicates; logistic_bayes (A), poisson_bayes (D) | 6/9 vs 8/9 coverage; update \|z\| ≤ .53 |
| 23 | Hierarchical reconciliation | 7.1 | D→A | Total = NW + MED is meaningless (pairing by position); **temporal** hierarchy (week = Σ7 days) via `from_matrix` | 0 same-date pairs; BottomUp daily RMSE = base 7.38; weekly vs 8√7 |
| 24 | Panel and nested | 1.5, 4.11 | A | Per-group split; nested fit as stability check; recipe-RHS bug and workaround; `fit_global` dummy; `panel_reg` degenerate; `WorkflowSet.fit_nested` | Coefficient gaps ≤ 1.8 SE; ICC 2.7e-5 |
| 25 | Advanced feature selection | 2.3–2.6, 2.9–2.10, 4.4b | N | 16-selector scorecard (precision/recall/fallback/family); VIF trap; knockoff FDR calibration; domain constraints; vote credences → posterior inclusion credences; WorkflowSet with tscv | Stepwise BIC P=1.0 R=.67; all-20 wins CV |
| 26 | Causal inference | 6.5 | A | `causal_forest` failure shown; hand-rolled DML for refinery; winter ATE under adjustment sets A/B/C; placebo | AIPW 5.45 [3.69, 7.21] covers 5; set C biased ~9 |
| 27 | Storytelling | 8.1 | N | `ModelStory` importance precision@9; PDP slopes; causal labels as priors; test-split summary; `StorySet` stability | 7/9; diesel slope 1.51 |
| 28 | Vintage backtesting | 7.2 | A | Synthetic vintages (labelled); calendar repair; `outcome_col`; revision penalty vs a noise-free twin; DM test | +0.48 RMSE revision impact; DM p=.97 |
| 29 | MLflow | 8.2 | N | sqlite store; save/load/pyfunc; registry; ModelCard carrying the DGP; drift test scored against the DGP; monitoring; deployment | Drift false positives 1 vs 0.85 expected |
| 30 | Visualizations/dashboards | 1.3, 1.5, 8.3 | A | Correlation heatmap; panel views labelled as periods; residual ACF; decomposition(365) error; CV splits; build-only Dash app | Heatmap recovers the 4 constructed pairs |
| 31 | Financial time series | 3.7 | D | Indicators on iid brent as a **negative control**; regime detection with a variance-scaled penalty; forced breakpoints as false discovery; no OHLC → no ADX/ATR | Hurst .49; pct-change ACF −.50 |
| 32 | Production workflows | 1.6, 3.2, 8.4 | A | NaN handling on a labelled masked copy; Blueprint/pickle round trip; formula combinations; `closed='left'` leak check | Pickle max \|Δ\| = 0 |
| 33 | GA feature selection | 2.7 | N | Single-objective GA; ensemble frequency; NSGA-II sign bug; hard domain genes | P=R=.889; CV 8.27 |
| 34 | Sensitivity analysis | 6.4 | N | PFI window artefact; PDP/ALE/ICE slopes vs β; elasticity vs truth; tornado scale lesson; Morris; `compare_sensitivity`; TS raw perturbation | Elasticity = β̂·x̄/ȳ to 4 dp |
| 36 | Model catalog | 4.3, 4.8, 4.9 | A | One model per category (standard and raw paths); boost engine swap; Bayesian category; quantile models; degenerate categories labelled (poisson, croston, naive_bayes, mars, panel, causal) | Linear 7.16–7.65; trees 7.8–9.8 |
| 37 | Submodule deep dives | 0.4, 1.7, 3.10, 8.4–8.6 | A | `py_core` freeze/unfreeze/pickle; MCP EDA and recipe advice scored as priors; MCP in-sample pitfall; runtime coverage cell | MCP `evaluate_model` in-sample R² .658 > held-out .582 (assert); `explore_dataset` recovers 4/4 constructed pairs (recall printed); `_unfreeze` returns tuples; "Data type: panel" is wrong |

`dynamic_reg` has no chapter of its own; it appears in ch36 and in Part 4.9 as a qualitative stability check.

---

# 3. Package coverage matrix (all 20)
† = import from a submodule **not** re-exported at package top level. Each Part below must call `use('<pkg>')` after a successful call.

| Package | Key imports (verified) | Parts |
|---|---|---|
| py_core | `from py_core import _deep_freeze_dict, _deep_freeze_value, _unfreeze` (the entire `__all__`; frozen form is a `mappingproxy`, not picklable; `_unfreeze` turns lists into tuples) | 0.4, 8.4 |
| py_hardhat | `from py_hardhat import mold, forge, read_sql, snapshot_dataset, list_snapshots, load_snapshot`; † `py_hardhat.formula_safety.validate_formula` | 0.5, 1.1, 1.6 |
| py_parsnip | `from py_parsnip import linear_reg, manual_reg, null_model, naive_reg, rand_forest, boost_tree, arima_reg, prophet_reg, exp_smoothing, quantile_reg, panel_reg, dynamic_reg, logistic_bayes, poisson_bayes, causal_forest, …` (63 names); † `py_parsnip.engine_registry.list_engines` | 0, 2, 4, 5, 6 |
| py_rsample | `from py_rsample import initial_time_split, training, testing, time_series_cv, vfold_cv, group_vfold_cv, time_series_nested_cv, time_series_global_cv, TimeSeriesCV, VFoldCV` (`import py_rsample.vfold_cv as m` binds the *function*) | 0.1, 1.6, 5.4 |
| py_workflows | `from py_workflows import workflow, Workflow, WorkflowFit, NestedWorkflowFit, IterationState` | all |
| py_recipes | `from py_recipes import recipe, all_numeric_predictors, all_nominal_predictors, all_numeric, StepSelectDomainConstraints`; `from py_recipes.steps import StepNormalize, StepPCA`; † `py_recipes.steps.genetic_selection.StepSelectGeneticAlgorithm`, † `py_recipes.steps.advanced_selection.StepVif` | 2, 3 |
| py_yardstick | `from py_yardstick import rmse, mae, r_squared, metric_set, mase, rmsse, crps, pinball_loss, aic, bic, interval_coverage, interval_width, winkler_score, durbin_watson, shapiro_wilk, adf_test, ljung_box, group_evaluate, f_meas, roc_auc, bal_accuracy, brier_score` | 5, 6 |
| py_tune | `from py_tune import tune, grid_regular, grid_random, fit_resamples, tune_grid, tune_random, tune_bayes, tune_race_anova, tune_race_win_loss, tune_sim_anneal, tune_genetic, finalize_workflow, BayesControl, RaceControl, SimAnnealControl, GeneticControl`; † `py_tune.tune.INT_PARAMS` | 5 |
| py_workflowsets | `from py_workflowsets import WorkflowSet, iterative_search, generate_formula_combinations, generate_recipe_grid, leave_out_formula_vars`; † `py_workflowsets.workflowset.MetricSet` | 2, 3, 5, 6.2 |
| py_bayes | `import py_bayes.engines` (before `set_engine('pymc')`, and **after** Part 0.5's engine count); `from py_bayes import check_convergence, compare_priors`; † `py_bayes.diagnostics.posterior_predictive_check`; † `py_bayes.analysis.compare_prior_predictive, summarize_prior_predictive`; † `py_bayes.analysis.model_comparison.compare_models` | 4.4–4.8 |
| py_interpret | Methods `explain`, `explain_plot`, `explain_interactions` on ModelFit/WorkflowFit/NestedWorkflowFit; `from py_interpret import partial_effects` (pass `wf.extract_fit_parsnip()`) | 6.1, 6.4 |
| py_backtest | `from py_backtest import create_vintage_data, validate_vintage_data, select_vintage, get_latest_vintage_data, VintageCV, plot_vintage_cv_folds` | 7.2 |
| py_mlflow | `import py_mlflow as M`: `save_model`, `load_model`, `register_model`, `transition_model_stage`, `get_latest_model`, `compare_model_versions`, `ModelCard`, `detect_data_drift`, `log_prediction_batch`, `monitor_model_performance`, `validate_deployment`, `create_deployment_artifact`, `log_workflowset_results`, `load_bundle` | 8.2 |
| py_visualize | `import py_visualize as V`: `plot_correlation`, `plot_correlation_pairs`, `plot_panel_eda`, `plot_panel_acf`, `plot_forecast`, `plot_residuals`, `plot_acf`, `plot_decomposition`, `plot_cv_splits`, `plot_forecast_multi`, `plot_model_comparison`, `create_dashboard` (none take `show=`) | 1.3, 1.5, 8.3 |
| py_stacks | `from py_stacks import stacks, SimpleEnsemble` | 6.3 |
| py_story | `from py_story import ModelStory, StorySet`; † `py_story.export.generate_pdf_report, generate_pptx_report` | 8.1 |
| py_reconcile | `from py_reconcile import HierarchySpec, reconcile, BottomUp, TopDown, MinTrace, OptimalCombination` | 7.1 |
| py_causal | `from py_causal import estimate_ate, aipw_ate, balance_check, overlap_check, refutation_test` | 6.5 |
| py_sensitivity | Method `fit.sensitivity(data, method=…)`; `from py_sensitivity import compare_sensitivity`; `WorkflowSet.sensitivity(train_data=, eval_data=)` | 6.4 |
| py_mcp | `import py_mcp.server`; `from py_mcp.registries import DatasetRegistry, ModelRegistry, ResultsRegistry`; `py_mcp.tools.data` (load_dataset, explore_dataset, profile_for_modeling); `py_mcp.tools.recipes.recommend_recipe_steps`; † `py_mcp.tools.metadata.list_feature_selection_steps`; `py_mcp.tools.modeling` (build_and_fit_workflow, evaluate_model); `py_mcp.tools.advanced.generate_model_story`; `py_mcp.tools.sensitivity.sensitivity_importance` | 0.2 (shim), 1.7, 3.10, 8.5 |

`py_judge/` is not a package. Do not import or count it.

---

# 4. Notebook architecture and key verified calls
Code below is excerpted from probes (OBSERVED) or re-executed by the critics/reviser, unless marked *INFERRED — verify first*. Full cell code with outputs is in the ledger under each chapter. Port each cell, **rename to the canonical names**, run it, and compare with the ledger. A deviation > ~0.05 RMSE, or any change of sign or rank, is evidence: log it.

**State contract.** Objects each Part must leave defined for later Parts (the cumulative runner relies on it):

| Part | Exports |
|---|---|
| 0 | `REPO`, `OUT`, `gen`, `df_raw`, `df`, `TRUE_COEF`, `SIG`, `BETA`, `DECOY`, `ALL20`, `F_TRUE`, `F_ALL`, `GT_EFFECT`, `split`, `train`, `test`, `tr`, `te`, `PRIORS`, `TESTS`, `EVID`, `FROZEN`, `COVERAGE`, `CALLS`, `SCORE`, `use`, `cover`, `score`, `update_part`, `mcp_ctx`, `mcp_call` |
| 1 | `cv` (canonical tscv), `mu_train`, `mu_test` (DGP means) |
| 2 | `SEL` (scorecard frame with `family`), `VOTES` (feature → vote share, n voters), `F_SCREEN` (top-9 single-predictor formula from 2.2) |
| 3 | `rec_canon`, `fit_canon` |
| 4 | `fit_ols9`, `fit_ols20` (statsmodels), `fit_bayes_default`, `fit_bayes_wide`, `fit_bayes_z`, `RF`, `XGB` (specs), `fit_rf`, `fit_xgb`, `TEST_RMSE` (dict), `hs_train`, `hs_test`, `fit_logit_bayes` |
| 5 | `m` (metric set), `ws_res`, `res_en`, `final_fit` |
| 6 | `fit_lin9`, `fit_lin20` (sklearn) |

## Part 0 — Setup, priors, ground truth, stack orientation (~40 s; no model fit, no metric)
**0.1 Environment guard and load** (tag `grade:INFERRED`; each line from OBSERVED probes; the load pattern dry-run verified):
```python
import os, sys
for k, v in [('JOBLIB_MULTIPROCESSING', '0'), ('LOKY_MAX_CPU_COUNT', '1'), ('MLFLOW_DISABLE_TELEMETRY', 'true'), ('MLFLOW_DISABLE_AGENT_HINT', '1')]:
    os.environ.setdefault(k, v)                      # before ANY sklearn/joblib/mlflow import
import runpy, tempfile, warnings
from pathlib import Path
from importlib.metadata import version
import numpy as np, pandas as pd
print(sys.executable, {p: version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'statsmodels', 'pymc', 'mlflow']})
assert int(np.__version__.split('.')[0]) < 2 and tuple(map(int, version('pymc').split('.')[:2])) < (5, 26)
REPO = Path(os.environ.get('REPO') or Path.cwd().resolve().parent)
gen = runpy.run_path(str(REPO / '_md/__data/generate_gdist_fvm_synthetic.py'))['generate_synthetic_data']
df_raw = gen(n_samples=500, random_seed=42)
if os.environ.get('GDIST_CSV'):                     # optional equality check only
    assert np.allclose(pd.read_csv(os.environ['GDIST_CSV']).target_gasoil_spread_m2m3, df_raw.target_gasoil_spread_m2m3)
df = df_raw.rename(columns={'target_gasoil_spread_m2m3': 'target'}); df['date'] = pd.to_datetime(df['date'])
OUT = tempfile.mkdtemp(prefix='gdist44_'); df_raw.to_csv(os.path.join(OUT, 'gdist.csv'), index=False)   # for read_sql in 1.1
TRUE_COEF = {'Intercept': 20, 'diesel_crack': 1.5, 'brent': 0.3, 'crude_inventory_days': -0.2, 'refinery_utilization': 20,
             'seasonal_factor': 1.0, 'winter_indicator': 5, 'product_inventory_days': -0.15, 'demand_index': 0.1, 'supply_index': -0.08}
SIG = [k for k in TRUE_COEF if k != 'Intercept']; BETA = {k: TRUE_COEF[k] for k in SIG}
DECOY = ['wti', 'dubai', 'gasoline_crack', 'jet_crack', 'temperature', 'economic_growth', 'industrial_production',
         'shipping_cost', 'port_congestion', 'volatility_index', 'speculation_ratio']
ALL20 = SIG + DECOY; F_TRUE = 'target ~ ' + ' + '.join(SIG); F_ALL = 'target ~ ' + ' + '.join(ALL20)
GT_EFFECT = pd.Series({k: abs(BETA[k]) * df[k].std(ddof=1) for k in SIG}).sort_values(ascending=False)   # truth, all 500 rows
from py_rsample import initial_time_split
split = initial_time_split(df, prop=0.8, date_column='date'); train, test = split.training(), split.testing()   # explained in 1.6
tr, te = train.drop(columns=['group']), test.drop(columns=['group'])
import plotly.io as pio; pio.renderers.default = 'plotly_mimetype'
print(df.shape)                                     # the only data-derived print before the priors
```
**0.2 Priors, pre-registration and bookkeeping** (tag `priors`): the §1.2 code with §1.4's 41 rows and all tests, the markdown caveat that the naive priors were authored after the prep pass, `FROZEN` printed, plus `COVERAGE`/`CALLS`/`SCORE`, the helpers and the MCP shim. Record `FROZEN` in `round_log.md` Round 0.

**0.3 The three purposes** (markdown, ch01): descriptive (seasonal structure), inferential (recover 9 betas with calibrated intervals), predictive (holdout RMSE vs the oracle floor). Print the DGP formula and truth constants — not any data-derived number.

**0.4 Immutability and `py_core`** (ch01/ch37; reviser-executed):
```python
from py_core import _deep_freeze_dict, _unfreeze
from py_parsnip import linear_reg
d = _deep_freeze_dict({'a': [1, 2], 'b': {'c': [3]}}); print(type(d).__name__, d, _unfreeze(d))   # mappingproxy; lists -> tuples
print(type(linear_reg(penalty=0.1).args).__name__)                                              # mappingproxy
spec = linear_reg()
for code in ["spec.penalty = 0.1", "spec.args['penalty'] = 0.1", "spec.engine = 'statsmodels'"]:
    try: exec(code)
    except Exception as e: print(code, '->', type(e).__name__)     # FrozenInstanceError / TypeError / FrozenInstanceError
ridge = spec.set_args(penalty=0.1)                                  # returns a NEW spec
use('py_core', 'py_parsnip')
```
**0.5 `mold`/`forge` and the engine registry** (ch03; OBSERVED m1/p02, dry run): `m = mold('target ~ .', train)`; `f = forge(test, m.blueprint)` (new_data **first**); date auto-excluded, `group` → `group[T.GOE_NW]`; shapes 400×22 and 100×22. Then `from py_parsnip.engine_registry import list_engines`: count 63, `import py_bayes.engines`, count 67 (reviser-verified in a fresh process; no py_bayes import may precede this cell). Print shapes and counts only.

## Part 1 — Exploratory analysis and spending the data (~40 s)
Chapters 02, 04, 05, 10 (fold geometry), 30 (EDA plots), 24 (group as time label), 32 (NaN copy), 37 (MCP EDA).

- **1.1 Audit** (OBSERVED m1/p06):
  ```python
  print('missing', int(df.isna().sum().sum()), 'dup dates', df.date.duplicated().sum(), 'freq', pd.infer_freq(df.date))
  print('doy aligned with generator:', bool(((df.date.dt.dayofyear - 1).values == (np.arange(len(df)) % 365)).all()))
  ```
  Plus `groupby('group')` date ranges (Cell 02.2), a melt → pivot round trip asserting equality (Cell 02.4), `read_sql` via DuckDB on `OUT/gdist.csv` using the raw column name `target_gasoil_spread_m2m3`, and `snapshot_dataset(..., snapshot_dir=OUT)`.
- **1.2 Target distribution.** `EVID['target_skew']` (≈ −.163; kurtosis −.119) falsifies the log prior. Say plainly that ch04's NaN, outlier and high-cardinality moves have nothing to act on.
- **1.3 Correlations scored against truth** (OBSERVED m1/p06): rank |r| with an `is_signal` column; `EVID['n_signals_below_temperature']`. Show `V.plot_correlation(df, columns=ALL20 + ['target'], threshold=0.7, mask_upper=True, cluster=True)` (no `show=`; m9/p04, dry-run fixed); `cover` the 4 constructed pairs.
- **1.4 Seasonality.** Fourier least squares on doy recovers [0, 8, 0] (m1/p06). ACF; ADF under AIC vs BIC plus KPSS; `EVID['adf_p_deseason']` from ADF on target minus the calendar part (1.0·seasonal + 5·winter). Conclude: never difference. `plot_decomposition(period=365)` raises ValueError (tag `landmine`).
- **1.5 Is `group` a regime?** True-DGP residual group means and t-test (`EVID['resid_group_p']`, ≈ .94). Chow test implemented with statsmodels (*INFERRED — code not captured*; expect F = 1.302, p = .226) → `EVID['chow_p']`. `V.plot_panel_eda` / `plot_panel_acf` labelled **"period views, not a panel"**.
- **1.6 Spending the data** (OBSERVED m1/p03, m5/p02; dry run):
  ```python
  from py_rsample import training, testing, time_series_cv
  cv = time_series_cv(train, date_column='date', initial=250, assess=30)     # canonical: 5 folds
  for kw in [{'gap': 7}, {'lag': 7}, {'lag': '7 days'}]:
      d = initial_time_split(df, prop=0.8, date_column='date', **kw).describe().iloc[0]
      print(kw, d.n_train, d.n_test, d.test_start.date())                   # gap ignored (400/100); lag 400/93
  ```
  DGP means `mu_train`/`mu_test` (from `TRUE_COEF`, no fitting): `EVID['test_noise_rmse']` (7.309), per-fold oracle floor, and the +7.1 shift decomposition → `EVID['shift_total']`, `EVID['shift_seasonal_part']` (m1/p13). Also the unsorted-input error (`landmine`), a 3-way split, `drop_na_target` with `target='target'` on a **labelled masked copy** (ch32; m9/p08), `group_vfold_cv` (trains on the future), and global CV with empty per-group scores.
- **1.7 The agent's prior.** MCP `explore_dataset` and `profile_for_modeling` via `mcp_call` (m9/p07), scored: correlated-pairs recall of the 4 constructed pairs (expect 4/4); "Data type: panel" is wrong.
- **1.8** `update_part(1)` → H01 (first test), H02–H06.

## Part 2 — Feature selection on raw fundamentals (~2–3 min)
Chapters 03, 15, 25, 33, 14 (IterationState). All selection on `tr` only.

- **2.1 Kitchen sink** on `F_ALL` (m1/p05 variant): VIF, brent p=.07, RF importance ranks `temperature` 3rd.
- **2.2 Single-predictor screen** (ch15; OBSERVED m5/p07, dry-run fixed, 1.1 s):
  ```python
  from py_workflowsets import WorkflowSet, generate_formula_combinations
  from py_yardstick import metric_set, rmse, mae
  from py_parsnip import linear_reg
  f1 = generate_formula_combinations(outcome='target', predictors=ALL20, min_predictors=1, max_predictors=1)
  ws1 = WorkflowSet.from_cross(formulas=f1, models={'lr': linear_reg()})
  r1 = ws1.fit_resamples(cv, metrics=metric_set(rmse, mae))
  PRED_OF = {wid: ws1.workflows[wid].preprocessor for wid in ws1.workflows}   # e.g. formula_5_lr -> 'target ~ seasonal_factor'
  print(r1.rank_results(metric='rmse'))
  ```
  Expect `temperature` 2nd, `wti` 4th, `dubai` 5th, true `demand_index` 19th.
- **2.3 Selector scorecard** (ch25; OBSERVED m4/p11; the 16-selector cell is in the ledger). One shim only (shim-policy), in its own cell tagged `defect`:
  ```python
  import statsmodels.tsa.stattools as _sts
  _g = _sts.grangercausalitytests
  _sts.grangercausalitytests = lambda x, maxlag, verbose=None, **kw: _g(x, maxlag, **kw)
  ```
  For each selector: kept set, precision/recall on the true 9, `silent_fallback` from recorded warnings, `family`, decoys picked, signals missed. Restore `_sts.grangercausalitytests = _g` afterwards. HSIC runs unshimmed (keeps 9 with `JOBLIB_MULTIPROCESSING=0`); optionally show the EPERM keep-all fallback in a separate `landmine` cell with multiprocessing re-enabled. Present Granger as the **wrong tool**: effects are contemporaneous, yet iid `diesel_crack` "Granger-causes" the target at p=.0006. Set `EVID['tierA_all_frac']`, `EVID['f1_linear_median']`, `EVID['f1_tree_median']`; `score('selection', ...)` per selector.
- **2.4 VIF trap** (OBSERVED m4/p03): `_removed_features` = `['brent','dubai']` → `EVID['vif_removed']`.
- **2.5 Knockoff FDR calibration**: q ∈ {.1, .2, .3, .5} × 8 seeds, realised FDP ≤ q, but q=.1 falls back on 7/8 seeds (m4/p09). Always `statistic='lasso'` after `step_normalize`. Default call → `EVID['knockoff_default_fdp']`, `EVID['knockoff_default_q']` (the step's default `fdr`, read via `inspect.signature`).
- **2.6 Domain constraints** (OBSERVED m4/p06; critic-api/pC on the group-dropped frame):
  ```python
  from py_recipes import recipe, StepSelectDomainConstraints   # Recipe.step_select_domain_constraints raises TypeError
  DC = dict(must_keep=['brent'], forbidden=['wti', 'dubai'], monotonic_increasing=['diesel_crack'], monotonic_decreasing=['crude_inventory_days'])
  after_vif = recipe(tr, 'target ~ .').step_vif(threshold=5.0, outcome='target').add_step(StepSelectDomainConstraints(**DC))
  before_vif = recipe(tr, 'target ~ .').add_step(StepSelectDomainConstraints(**DC)).step_vif(threshold=5.0, outcome='target')
  ```
  `after_vif` warns that must_keep `brent` is absent; `before_vif` keeps brent and drops wti and dubai (OBSERVED).
- **2.7 GA** (ch33; OBSERVED m4/p07–p09): single objective (P=R=.889, `-_final_fitness` 8.27); `n_ensemble=5` frequencies as *algorithmic* uncertainty (`volatility_index` 5/5); NSGA-II `metric='rmse'` (inverted → `EVID['nsga_rmse_knee_n_decoys']`) vs `metric='r_squared', maximize=True`; hard domain genes (18.8 s with a VIF constraint).
- **2.8 CV-driven backward elimination** (ch14; OBSERVED m5/p09): keeps 8/9, swaps `wti` in for `brent`, 8.127 < 8.137 (winner's curse). Show the `iterative_search` per-round-best bug and recover the global best from `round_metrics`.
- **2.9 Selection vote credences** (*INFERRED design*): per feature, votes from the non-fallback selectors in 2.3 plus one vote for "OLS-20 90% t-interval on `tr` excludes 0"; credence = (votes_in + 1) / (voters + 2) (Beta(1,1) posterior mean); columns feature | truth | vote share | power tier (§0.3) | credence. Set `VOTES`, `EVID['vote_supply_index']`, `EVID['vote_demand_index']`. No Part 4 object is needed.
- **2.10 Does selection buy accuracy?** WorkflowSet over the selected sets with the canonical `cv` (m4/p10 used 2 folds): `EVID['sel_gain']` = all-20 CV RMSE − best selected-set CV RMSE, `EVID['sel_gain_se']` = sd of per-fold differences / √5. Expect all-20 first; every gap below the RMSE SE (~0.57).
- **2.11** `update_part(2)` → H08–H14.

## Part 3 — Feature engineering (~1 min)
Chapters 08, 16, 17, 31, 32, 37.

- **3.1 Date features scored against the DGP** (OBSERVED m3/p02–p03):
  ```python
  rec = (recipe(df, 'target ~ .')
         .step_fourier('date', period=365, K=2)          # MUST precede step_date (or keep_original_date=True)
         .step_date('date', features=['month', 'dayofweek', 'dayofyear', 'quarter']))
  b = rec.prep(df).bake(df)
  ```
  `EVID['r_fourier_seasonal']` (1.0000); month × winter crosstab (Dec 1–2 = 0); reversed order → no Fourier columns (`landmine`).
- **3.2 Selectors and time steps**: bare `step_normalize()` leaves the target alone but rescales `winter_indicator`; univariate `step_lag` fallback lags the target; multivariate bare `step_lag` lags 20 predictors, not the target; `group_by='group'` costs 7 rows (486 vs 493); `step_rolling(closed='left')` is leak-free (m3/p03, p08; ch32).
- **3.3 Conditional vs marginal lag test** (OBSERVED m3/p06): lag alone coef .166 (p=.001); true 9 + lag coef .000 → `EVID['lag_p_conditional']` (≈ .998).
- **3.4 Transforms and interactions**: `_log`/`_yeojohnson` suffixes keep originals; `inplace=True` overwrites; interactions named `a_x_b` (m3/p03).
- **3.5 Dimensionality reduction** (ch16; OBSERVED m3/p02, p06, p07):
  ```python
  rp = recipe(df, 'target ~ .').step_normalize(['brent', 'wti', 'dubai']).step_pca(['brent', 'wti', 'dubai'], num_comp=2)
  prp = rp.prep(df); bp = prp.bake(df)
  print(prp.prepared_steps[1].pca.explained_variance_ratio_)   # PreparedStep attrs: .pca, .columns, .num_comp
  ```
  `EVID['pc1_var_ratio']` (.983); holdout test RMSE `EVID['rmse_pca5']` (10.22), `EVID['rmse_pls5']` (7.34), `EVID['rmse_raw20']` (7.36); ica5, kpca5; WorkflowSet ranking with `cv`.
- **3.6 Encoding** (ch17; OBSERVED m3/p06–p14): dummy trap (se 7.7e7) and fix `step_dummy(['group']).step_rm(['group_GOE_NW'])` → 1.328 ± 1.104 (true 0); train on NW, bake MED: Oct–Dec encode all-zero, `step_novel` adds no column; `step_other(0.1)` keeps only January; target-encoding leakage .453 vs .395 cross-fitted; cyclic `dayofyear_sin` r = 1.000; WoE raises on a continuous target → **D**.
- **3.7 Financial features** (ch31, **D**, negative control; m7/p12–p13): RSI, MACD, Bollinger, drawdown, Hurst, pct-change on iid `brent` (Hurst .49, pct-change ACF −.50); `step_detect_regime(penalty=2000, date_column='date')` on the target finds the seasonal trough (Jul 10, Oct 23), not winter; forced `n_bkps=3` on brent → false breakpoints. No OHLC → ADX, ATR, Stochastic **not run**.
- **3.8 `step_stationary`** (profiler, cautionary): 20 `_diff` columns, 16–18 exact copies; `keep_original=True` makes the design singular. Do not use it on gdist.
- **3.9 Canonical recipe → workflow** (reviser-executed: 20 terms incl. Intercept, test RMSE 7.458):
  ```python
  rec_canon = (recipe(tr, 'target ~ .')
         .step_fourier('date', period=365, K=1)
         .step_date('date', features=['month'])
         .step_mutate({'winter_m': lambda d: d['date_month'].isin([1, 2, 3, 12]).astype(int)})
         .step_rm(['date_month', 'seasonal_factor', 'winter_indicator'])
         .step_normalize(['brent', 'wti', 'dubai']).step_pca(['brent', 'wti', 'dubai'], num_comp=1)
         .step_yeojohnson(['shipping_cost'], inplace=True)          # default inplace=False would add a duplicate decoy
         .step_normalize(all_numeric_predictors()))
  fit_canon = workflow().add_recipe(rec_canon).add_model(linear_reg()).fit(tr)
  terms = list(fit_canon.extract_outputs()[1].variable); assert 'shipping_cost_yeojohnson' not in terms and 'PC1' in terms
  ```
  Then a **separate** `landmine` cell demonstrating the widening: an explicit recipe formula naming a term a step consumes (m3/p14–15) → `EVID['n_terms_explicit_recipe']` vs `EVID['n_terms_intended']`.
- **3.10 MCP's recipe recommendation as a prior** (m9/p07): lag and rolling features on iid brent/wti/dubai, no collinearity filter → `EVID['mcp_has_collinearity_filter']`, `EVID['mcp_n_lag_rolling_on_iid']`.
- **3.11 Re-selection after engineering** (*INFERRED — verify first; prep prior UNCOVERED m4*): `step_select_stepwise(outcome='target', criterion='aic')` and the GA on the engineered set (Fourier/month instead of calendar columns, PC1 instead of the price block); score recovery on DGP-equivalent terms.
- **3.12** `update_part(3)` → H15–H18, H36.

## Part 4 — Model creation (~8–10 min, dominated by MCMC)
Chapters 01, 06, 07, 36, 22, 21, 24. **All holdout fits use `train`/`tr`; predictive metrics use `test` with yardstick.**

- **4.1 Oracle and baselines** (OBSERVED m2/p02, p09): `manual_reg(coefficients=BETA, intercept=20.0)` → 7.309; `null_model` 13.42; `naive_reg` 20.88; drift 24.19. The target has no persistence. `TEST_RMSE` starts here.
- **4.2 Canonical pipeline and OLS inference** (ch01/06/07; m2/p03, reviser): spec → fit → `evaluate(test)` (no `metrics=`). `fit_ols9`/`fit_ols20` on `F_TRUE`/`F_ALL` with `set_engine('statsmodels')` → `EVID['test_rmse_true9']` (7.456), `EVID['test_rmse_all20']` and `EVID['ols20_test_rmse']` (7.363), `EVID['ols9_test_rmse']`; the dot-formula-with-group 7.661 in a `landmine` cell. 95% coverage 8/9 (P(all 9) = .95⁹ = .63); `score('coefficient', ...)` per slope. `conf_int` coverage of y → `EVID['cov_confint_ols9']` (≈ .26). Formula vs recipe path identical to 1e-12. Extractors: `fit_ols9.extract_fit_parsnip().extract_fit_engine()`.
- **4.3 Catalog sweep** (ch36; pieces OBSERVED m2/p06–p09; the predict loop *not run verbatim*): one model per category on `F_ALL`, scale-sensitive models behind `step_normalize`; boost_tree engine swap xgboost/lightgbm/catboost (m1/p08); raw-path sweep with `'target ~ date + …'`; quantile models (`quantile_reg` .05/.95: coverage .92, width 28.2; boost quantiles .87 / 30.2). `EVID['best_tree_test_rmse']`. Degenerate categories in try/except (`defect`/`landmine`): `poisson_reg` runs with the wrong likelihood, `naive_bayes` ValueError, `mars` has no `pyearth`; `mlp` a negative result (21.1); `rule_fit` needs `.set_mode('regression')`.
- **4.4 Bayesian linear regression** (ch22 spine; OBSERVED m8/p02–p03, p15; dry run on train). Prior predictive first (dry run, 6.1 s):
  ```python
  import py_bayes.engines
  from py_bayes.analysis import compare_prior_predictive
  MCMC = dict(draws=300, tune=300, chains=2, random_seed=1, progressbar=False, level=0.90)
  WIDE = dict(prior_intercept='normal(0, 100)', prior_coefs='normal(0, 50)', prior_sigma='half_cauchy(10)')
  ZP = dict(prior_intercept='normal(80, 20)', prior_coefs='normal(0, 10)', prior_sigma='half_cauchy(10)')
  pp = compare_prior_predictive(linear_reg().set_engine('pymc'), train, F_TRUE, priors={'default': {}, 'wide': WIDE, 'z': ZP}, n_samples=200, verbose=False)
  fit_bayes_wide = workflow().add_formula(F_TRUE).add_model(linear_reg().set_engine('pymc', **MCMC, **WIDE)).fit(train)
  zrec = recipe(train[SIG + ['target']], 'target ~ .').step_normalize(all_numeric_predictors())     # reviser: 10 terms
  fit_bayes_z = workflow().add_recipe(zrec).add_model(linear_reg().set_engine('pymc', **MCMC, **ZP)).fit(train[SIG + ['target']])
  ```
  `pp` is a dict of wide `.pred_prior_k` frames; take the sd of the pooled draws. Back-transform z-scale slopes by dividing by the train sd (ddof=0, as `step_normalize` uses — verify). Default / wide / z 90% slope coverage → `EVID['cov90_default']` (m8 full data: 6/9), `EVID['cov90_wide']` (dry run: 8/9), z (8/9). Also:
  - Sigma from `fit.extract_fit_parsnip().fit_data['posterior_samples'].posterior['sigma']`; its 90% interval contains 8 ([7.50, 8.46]).
  - `check_convergence(fit.extract_fit_parsnip(), rhat_threshold=1.05, ess_threshold=100)`, and show the defaults failing.
  - 90% `conf_int` coverage (.20) vs `predictive` quantile coverage (.92) → `EVID['cov_pymc_predictive']`.
  - PPC p-values .51–.68; LOO signal9 vs all20 → `EVID['loo_elpd_diff']` (7.9), `EVID['loo_dse']` (2.4).
  - Decoys (all-20 fit): 10/11 intervals contain 0; `volatility_index` the expected false positive.
- **4.4b Posterior inclusion credences** (*INFERRED design*): add the all-20 PyMC 90% interval excludes-0 as one more voter to the 2.9 table; print feature | truth | vote share | tier | posterior-interval-excludes-0 | credence; `score('selection', ...)` with the Brier score of credences vs truth (9 true / 11 false).
- **4.5 Sequential update** (OBSERVED m8/p04; full data, labelled **inferential, not a holdout**):
  ```python
  nw, med = df[df.group == 'GOE_NW'], df[df.group == 'GOE_MED']
  wf = workflow().add_formula(F_TRUE).add_model(linear_reg().set_engine('pymc', **MCMC, **WIDE))
  fit_nw = wf.fit(nw); fit_up = fit_nw.update(med); fit_full = wf.fit(df)    # update -> NEW fit; fit_nw unchanged
  ```
  Max |z| of updated vs full, scaled by the full-batch SE → `EVID['update_max_abs_z']` (.53, intercept). `update()` is mean-field moment matching (drops correlations).
- **4.6 Hierarchical over `group`**: `pymc_hierarchical` with `prior_fixed_coefs` and `prior_group_*` via `Workflow.fit_global` (m8/p05); group variance not identified with 2 groups; the chapter's kwargs **silently ignored** (refinery 6.34; `defect`).
- **4.7 Replicate calibration** (OBSERVED m8/p13): seeds `range(1000, 1200)`, `gen(500, seed)`, OLS on all 500 rows, 1.645·SE intervals. Expected coverage .88–.935 per coefficient (Monte Carlo band 0.90 ± 1.96·√(.09/200) ≈ [.858, .942]); share with |z_refinery| ≥ 1.9 = .045. Another seed set or t-intervals shifts these within the band — not a failed reproduction.
- **4.8 Bayesian GLMs**: `logistic_bayes` on a binarised `high_spread` (train median threshold; `hs_train`/`hs_test`, labelled adaptation); `type='prob'`/`'class'` (`'numeric'` raises). `poisson_bayes` runs silently on a continuous target → **D**.
- **4.9 `dynamic_reg`** (OBSERVED m8/p14): once, z-scored and y-centred, ~126 s. **Non-converged (max rhat 2.08), qualitative only** → `EVID['dlm_max_rhat']`. Flat trajectories expected (static DGP). `update()` raises NotImplementedError. First to cut under budget pressure (the rule then stays `open`).
- **4.10 Time-series framing** (ch21; OBSERVED m7/p03–p04, p14): univariate ARIMA/ETS/Prophet/naive 11.3–13.4 vs the calendar floor 12.05; ARIMAX true 9 → 7.44, `ar.L1` ≈ 0; `forecast(horizon)` without X raises (`landmine`) → nowcast; calendar-only h-step 11.32; Ljung-Box p ≥ .24.
- **4.11 Panel and nested** (ch24; OBSERVED m7/p06, p08, p15): per-group 80/20 split; recipe-RHS bug (`defect`) and the column-subset workaround (10 coefficients per group); max coefficient gap in SE units → `EVID['nested_max_gap_se']` (≤ 1.8); `fit_global` auto-adds the group dummy (−0.62); `panel_reg` singular RE covariance, ICC → `EVID['panel_icc']` (2.7e-5); `WorkflowSet.fit_nested(...).evaluate(te2).rank_results(metric='rmse')`.
- **4.12** `update_part(4)` → H01 (second test), H19–H23, H25, H26.

## Part 5 — Evaluation, resampling, comparison and tuning (~3–5 min)
Chapters 09–15.

- **5.1 Metric panel and diagnostics** (m2/p05; critic-api/pE2–pE3): `mase(te.target, p, train=tr.target)`, `rmsse(te.target, p, training_data=tr.target)`, `crps(te.target, mean=p, std=np.full(len(p), s))`; `aic`/`bic` need `n_params`; `ljung_box` NaN (`defect`) → `acorr_ljungbox`.
- **5.1b Classification metrics (ch09, A)**: reuse 4.8's `hs_test` labels and `logistic_bayes` probabilities; `f_meas`, `roc_auc`, `bal_accuracy`, `brier_score` (not f1_score/auc_roc/balanced_accuracy). Ceiling: the oracle classifier P(y > thr | x) = Φ((E[y|x] − thr)/8) gives the attainable ROC-AUC.
- **5.2 Monte Carlo sampling distribution of test RMSE** (OBSERVED m2/p14): yields the oracle-relative leakage rule (§0.5 #2).
- **5.3 `group_evaluate`** by train/test × period (m2/p14).
- **5.4 `fit_resamples` vs the per-fold oracle floor, and vfold vs tscv** (OBSERVED m5/p02, p09; m1/p09):
  ```python
  from py_tune import fit_resamples
  from py_rsample import vfold_cv
  m = metric_set(rmse, mae)
  res = fit_resamples(workflow().add_formula(F_ALL).add_model(linear_reg()), resamples=cv, metrics=m, control={'save_pred': True})
  cm = res.collect_metrics()            # TuneResults: PER-FOLD rows (metric, value, .resample, .config); no arguments
  ```
  Aggregate folds yourself → `EVID['cv_rmse_tscv_ols20']`; the same workflow on `vfold_cv(train, v=5)` (labelled contrast) → `EVID['cv_rmse_vfold_ols20']`.
- **5.5 3×3 WorkflowSet plus Bayesian paired comparison** (OBSERVED m5/p05–p06; critic-api/pE2):
  ```python
  import numpy as np, scipy.stats as sps
  ws_res = WorkflowSet.from_cross(preproc={'true9': F_TRUE, 'all20': F_ALL, 'screen9': F_SCREEN}, models={'lr': linear_reg(), 'rf': RF, 'xgb': XGB}).fit_resamples(cv, metrics=m)
  raw = ws_res.collect_metrics(summarize=False)                  # metric, value, .resample, .config, wflow_id
  W = raw[raw.metric == 'rmse'].pivot(index='.resample', columns='wflow_id', values='value')
  def paired_posterior(a, b, rope=0.1):
      d = (W[a] - W[b]).values; n = len(d)
      post = sps.t(df=n - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(n))
      return dict(pair=f'{a} - {b}', mean_diff=round(d.mean(), 3), ci95=tuple(np.round(post.ppf([.025, .975]), 3)),
                  p_b_better=round(1 - post.cdf(0), 3), p_rope=round(post.cdf(rope) - post.cdf(-rope), 3))
  ```
  (`F_SCREEN` = the top-9 formula from 2.2; `RF`/`XGB` from 4.3.) `paired_posterior('true9_lr', 'all20_lr')` → p_b_better ≈ .091, i.e. P(true9 < all20) ≈ .91. Folds share rows, so this posterior is somewhat overconfident; the optional PyMC perf_mod gives P(best)=.47 and P(true9<all20)=.675 — model specification matters. `EVID['cv_rmse_true9']`, `EVID['cv_rmse_all20']`.
- **5.6 Tuning** (ch12): overfit xgb (train 0.001, test 9.44); `tune_grid` elastic net best 8.3169 vs untuned 8.3175; `select_by_one_std_err` picks the smallest penalty (`defect`) → manual one-SE rule (*INFERRED*; `res_en.grid` holds `.config`).
- **5.7 Finalize and evaluate** (ch13): finalized test 7.362; all 9 signs correct, `speculation_ratio` −2.05 a noise fit; `tune_random` auto-discovers parameters; the RF grid never reaches ≤ 9.76.
- **5.8 Iterative search** (ch14; OBSERVED m5/p04): `tune_bayes` (GP surrogate; `param_info` required; cast integers with `INT_PARAMS`, *INFERRED line*); `SimAnnealControl(restart_after=)`; `tune_genetic` (4-digit config ids); racing (win_loss eliminates nothing on 5 folds). Every tree search stays ≥ 9.26.
- **5.9 Screening tools** (ch15; m5/p05, p07, p10): `generate_recipe_grid` with step **objects**, `desirability`, `pareto`, `MetricSet` via the † path, `pct_improvement_over_baseline`, per-config analysis of a tuned WorkflowSet (pooled 8.630 hides the 8.320 config).
- **5.10** `update_part(5)` → H07, H37.

## Part 6 — Trust, explanation, sensitivity and causality (~1.5 min)
Chapters 18, 19, 20, 34, 26.

- **6.1 SHAP** (OBSERVED m6/p02–p04, p11): `fit_lin9`/`fit_lin20` (sklearn) and `fit_rf` on `tr`.
  ```python
  sh = fit_lin9.explain(test)
  g = sh.groupby('observation_id')['shap_value'].sum() + sh.groupby('observation_id')['base_value'].first()
  slopes = {v: np.polyfit(d.feature_value, d.shap_value, 1)[0] for v, d in sh.groupby('variable')}
  imp = lambda s: s.groupby('variable')['shap_value'].apply(lambda v: v.abs().mean()).sort_values(ascending=False)
  top4 = set(GT_EFFECT.index[:4])
  ```
  `EVID['shap_top4_lin9']` (4), `EVID['shap_top4_rf']` (3; temperature 3rd); `score('importance', ...)`. RF `explain_interactions` returns an ndarray; null result (interactions ~20× smaller). Per-period SHAP (Cell 18.6) labelled "period, not panel". `explain_plot(..., show=False)` for matplotlib plots; raw-path ARIMA raises NotImplementedError (`landmine`).
- **6.2 Conformal** (OBSERVED m6/p09, p16): `fit.conformal_predict(test, alpha=0.10, method=meth, n_jobs=1)`; `auto` selects jackknife+; split → `EVID['cov_conformal_split']` (.92), `EVID['width_conformal_split']` (27.39); cv+ .93/27.42; jackknife+/auto .92/26.70. Multi-alpha calibration curve with SE; `WorkflowSet.compare_conformal` under `joblib.parallel_config(backend='threading')`, labelled **in-sample**; `score('interval', ...)`.
- **6.3 Stacking** (ch20; OBSERVED m6/p07, p13, p14): time-block candidates, then OOF candidates with a `.fold` column; OOF meta-learner puts 100% weight on lin9; `compare_to_candidates` is in-sample. `EVID['stack_test_rmse']`.
- **6.4 Sensitivity** (ch34; OBSERVED m6/p08, p10–p13): PFI on train vs test → `EVID['pfi_rank_seasonal_train']`, `EVID['pfi_rank_seasonal_test']` (9th); PDP/ALE/ICE slopes vs β; elasticity vs truth β·x̄/ȳ (`score('elasticity', ...)`); tornado reflects scale, not importance; Morris with `n_trajectories=`/`morris_levels=` (assert `.metadata` echoes them); `compare_sensitivity(fits, data)`; raw-path ARIMA `perturb='raw'`; GAM `partial_effects(wf.extract_fit_parsnip())` → linear curves.
- **6.5 Causal** (ch26; OBSERVED m8/p10–p12; critic-api/pI):
  ```python
  from py_causal import estimate_ate, aipw_ate
  d2 = df.drop(columns=['group']).rename(columns={'winter_indicator': 'treatment'})
  ADJ = {'A': [...], 'B': [...], 'C': [...]}           # adjustment sets; never name this `cv`
  a = aipw_ate(d2, 'target', 'treatment', ADJ['A'])      # doubly robust, influence-function SE, trims e(x) to [.01, .99]
  ```
  `causal_forest` fails with the real TypeError (`defect`; in the `except` branch set only `EVID['cf_ok'] = False`). If it unexpectedly succeeds, set `EVID['cf_ok'] = True`, `EVID['cf_refinery']` (effect per unit of utilization, comparable to the true 20) and `EVID['cf_refinery_se']`, so H31's rule can resolve. Hand-rolled cross-fitted DML for refinery: .30–.35 per pp vs truth .2 (seed 42). Winter ATE under A (seasonal adjusted: AIPW 5.45, CI (3.69, 7.21) → `EVID['aipw_winter_lo']`, `EVID['aipw_winter_hi']`), B (+cos(doy): positivity violation, R-learner 54.4), C (omitted confounder, ~9). Placebo ≈ 0. `score('effect', ...)`.
- **6.6** `update_part(6)` → H24a, H24b, H27a, H27b, H28–H31.

## Part 7 — Temporal structure: reconciliation and vintages (~30 s)
Chapters 23 and 28.

- **7.1 Reconciliation.** First the degenerate `group` hierarchy: `reconcile` via `NestedWorkflowFit` returns coherent=True while pairing 2022-07-20 with 2023-03-27 (count same-date pairs → `EVID['group_recon_same_date_pairs']`), and raises a broadcast error on unequal lengths (`landmine`). Then the **temporal hierarchy** (OBSERVED m7/p09):
  ```python
  days = [f'd{i}' for i in range(7)]
  HT = HierarchySpec.from_matrix(S=np.vstack([np.ones((1, 7)), np.eye(7)]), names=['week'] + days, bottom_names=days, levels=['week', 'day'])
  ```
  BottomUp, MinT-ols/wls, OptComb (MinT-ols = OptComb). TopDown with explicit proportions (*INFERRED — verify first*); with residuals it gave daily RMSE 454 (OBSERVED, `landmine`).
- **7.2 Vintages** (OBSERVED m7/p10–p11): `create_vintage_data(..., revision_lag='7 days', seed=42)` (labelled synthetic), **restore the calendar columns**, `VintageCV(..., outcome_col='target')`; also one fold with `outcome_col=None` and check whether its test target equals the final target → `EVID['vcv_default_target_equals_final']` (False). `fit_backtests(n_jobs=1)` vs a noise-free twin via `compare_vintage_vs_final(final_results=...)`: revision impact +0.48 RMSE, DM p=.97; dispersion computed yourself; the "revision impact" is fully determined by the notebook's own `revision_std`. `plot_vintage_cv_folds(..., show=False)`.
- **7.3** `update_part(7)` → H32, H33.

## Part 8 — Reporting and production (~1.5 min)
Chapters 27, 29, 30, 32, 37.

- **8.1 `ModelStory`** (OBSERVED m9/p02): `fit.evaluate(test)` **first**; precision@9 for auto/permutation/coefficients (7/9 each; the coefficient ranking is scale-dependent and puts a decoy 3rd); PDP slopes vs β; `domain_knowledge=` **labelled as an analyst prior**; `causal_graph` ignored (`defect`); `split='test'`; `export_report` to `OUT` (PDF falls back to HTML); `StorySet` "best model" uses in-sample R² → pick from `rank_results`. Count the defects found by these guards → `EVID['story_unguarded_defects']`.
- **8.2 MLflow** (OBSERVED m9/p03, p09; critic-api/pI):
  ```python
  import mlflow
  DB = os.path.join(OUT, 'mlflow.db')
  mlflow.set_tracking_uri('sqlite:///' + DB); mlflow.set_registry_uri('sqlite:///' + DB)
  import py_mlflow as M
  dr = M.detect_data_drift(df[df.group == 'GOE_NW'][ALL20], df[df.group == 'GOE_MED'][ALL20], threshold=0.05, method='ks')
  ```
  `dr['drifted_features']` = seasonal_factor, jet_crack, temperature → `EVID['drift_flags_datedriven']` (2), `EVID['drift_false_pos']` (1 vs 0.85 expected). Also save/load round trip (max |Δ| = 0), pyfunc load (works; ch37's claim is stale), registry stages (FutureWarning), a ModelCard with Known-DGP and Priors sections, monitoring with `window='3650d'`, the correct deployment signatures, `log_workflowset_results` and `load_bundle`.
- **8.3 Visual diagnostics** (m9/p04): `plot_forecast`, `plot_residuals(split=…)` (`'test'` needs `evaluate`), residual ACF (1 of 20 lags outside), `plot_cv_splits`, `plot_forecast_multi`, `plot_model_comparison`, a **build-only** `V.create_dashboard(...)`. No `show=`.
- **8.4 Production** (m9/p08; reviser-executed py_core part): Blueprint/`mappingproxy` TypeError; pickle round trip; `generate_formula_combinations` over the collinear block; and
  ```python
  import pickle
  fz = _deep_freeze_dict({'a': [1, {'b': 2}]})
  try: pickle.dumps(fz)
  except TypeError as e: print('frozen spec args are not picklable:', e)      # cannot pickle 'mappingproxy' object
  assert _unfreeze(fz)['a'][0] == 1 and isinstance(_unfreeze(fz)['a'], tuple)
  use('py_core')
  ```
- **8.5 MCP** (OBSERVED m9/p07): `mcp_call` all-keyword; `build_and_fit_workflow` held-out R² .582 vs `evaluate_model` on the same data .658 → `assert in_sample_r2 > heldout_r2` (ch37 check); `generate_model_story`; `sensitivity_importance`; `list_feature_selection_steps` from `tools.metadata`. The fastmcp `Client` path sits behind `RUN_ASYNC_CLIENT = False` (it needs top-level await; *INFERRED*), so the default run never awaits.
- **8.6 Runtime coverage cell** (*INFERRED — verify first*):
  ```python
  chapters = sorted(f for f in os.listdir(REPO / 'textbook/textbook/chapters') if f.endswith('.md'))
  PACKAGES = ['py_core', 'py_hardhat', 'py_parsnip', 'py_rsample', 'py_workflows', 'py_recipes', 'py_yardstick', 'py_tune',
              'py_workflowsets', 'py_bayes', 'py_interpret', 'py_backtest', 'py_mlflow', 'py_visualize', 'py_stacks',
              'py_story', 'py_reconcile', 'py_causal', 'py_sensitivity', 'py_mcp']
  COV = pd.DataFrame(COVERAGE, columns=['chapter', 'sec', 'check', 'value', 'passed'])
  SCORECARD = pd.DataFrame(SCORE)
  assert len(chapters) == 36 and set(COV.chapter) == set(chapters), set(chapters) ^ set(COV.chapter)
  assert len(PACKAGES) == 20 and all(p in sys.modules and CALLS[p] > 0 for p in PACKAGES), [p for p in PACKAGES if CALLS[p] == 0]
  assert COV.passed.notna().all()
  assert set(SCORECARD.category) >= {'coefficient', 'selection', 'interval', 'effect', 'elasticity', 'importance'} and len(SCORECARD) >= 40
  COV.to_csv(os.path.join(OUT, 'coverage.csv'), index=False); SCORECARD.to_csv(os.path.join(OUT, 'scorecard.csv'), index=False)
  ```
  `coverage_ledger.md` is generated from `COV` plus the package block, not typed by hand.
- **8.7** `update_part(8)` → H34, H35.

## Part 9 — Calibration retrospective (~5 s)
- Print the final `PRIORS` (prior, prep credence, posterior, resolved, evidence) and `FROZEN`.
- Brier scores per §1.2: primary = prep credence vs resolved; secondary = naive prior vs resolved (hindsight caveat); `open` rows excluded and counted.
- Print the `SCORECARD` summary by category.
- "What the data taught us", at minimum: marginal screening misleads; VIF picks the decoy; selection doesn't buy RMSE here; default priors conflict with the data; `conf_int` ≠ PI; trees lose to the linear DGP; `group` is time.

Notebook runtime budget: about 25 min, hard cap 45 min (per-cell timeout 1200 s). Over budget → cut in this order: optional PyMC perf_mod, `dynamic_reg` (markdown note of its prep result; H26 stays open), `analyze_interactions`, extra racing and GA runs.

---

# 5. Method

## Reading plan (context budget)
The ledger is ~80–90k tokens; do not read it whole.
- **Round 0:** ledger header (lines 1–31), Part B (profiler), Part D (landmines), Part E (priors) and the revision log at the end.
- **Each later Round:** only the chapter sections that Round's Part covers (`grep -n '^## Ch' prep_evidence.md` for offsets) and the matching Part C package entries.
- Write `round_log.md` **before** starting each next Round so work survives context compaction.

## Must-ship tiers
- **T1:** Parts 0–4, the 8.6 coverage cell, Part 9, the three ledgers, `verify_nb44.py`, the report — plus, for every chapter and package not yet covered, one minimal executed cell tagged `degraded` with a real `cover(...)` check.
- **T2:** Parts 5–6 in full. **T3:** Parts 7–8 in full.
- Under pressure, ship T1 with `degraded` cells rather than an unexecuted or partial notebook.

## Budgets and stall rules
- Each Round: at most ~30 min of agent time, ending with `round_log.md` written.
- A failing cell gets at most **two** fix attempts. Then wrap it in try/except that prints the real error, tag it `landmine` or `defect`, log it, and move on.
- Adversarial pass: at most 3 re-runs plus 1 break attempt per Part.
- Permissions you lack → OPEN in the report; never wait.

## Round 0: environment, data, inventory, pre-registration
1. Set up `$ROOT/env.sh` (§0.2; Option B if present). Smoke test in the build venv: import all 20 packages, fit `linear_reg` on `F_TRUE`, bake a `step_normalize` recipe, and run one PyMC fit **through the in-process executor on a 3-cell scratch notebook** (this warms the compiledir and catches fork problems on the real execution path). Try the nbclient kernel once on the same scratch notebook to decide L3 #1b early. Print versions vs L1; a mismatch is a switch-variable event — log it.
2. Load the data by the generator and, if present, compare with `$GDIST_CSV`: shape (500, 23), `np.allclose`, doy alignment.
3. Re-derive counts: 36 chapter files, 20 packages, `list_engines()` 63 → 67 in a **fresh** interpreter (importing all 20 packages first makes it 67/67).
4. Read per the reading plan. Seed `priors_ledger.md` (41 rows from §1.4) and `coverage_ledger.md` (56 rows, PENDING). Record `FROZEN` once Part 0.2 has run.
5. Build mechanics: `build/build_nb44.py` assembles cells (with tags) via `nbformat` from per-Part lists; `build/run_inproc.py` (§0.2) runs the notebook cumulatively (Parts 0..N in one process — the notebook's own cells are what run). Optionally cloudpickle the picklable namespace to `$ROOT/state_partN.pkl` after each Part to speed iteration (*INFERRED*); PyMC fits are rebuilt, not pickled.

## Rounds 1–9: one per Part (0 → 9)
For each Part: **write** its cells (port from the ledger, normalise names, add tags and `use`/`cover`/`score`/`EVID` calls); **execute** Parts 0..N cumulatively; **grade** every cell against the ledger numbers and make one break attempt; **update** `priors_ledger.md` (copied from the printed `PRIORS`), `coverage_ledger.md` and `round_log.md`. Do not start a Part while the previous Part has an unexecuted cell.

## Final run, verification, adversarial pass
1. Full top-to-bottom execution via the §0.2 ladder (kernel if possible, else in-process).
2. Run `verify_nb44.py`; fix until it exits 0 (within the stall rules).
3. Adversarial pass: re-run three OBSERVED numbers with another seed where sensible (MC RMSE, knockoff seed, GA seed) and report the spread; confirm no cell reads a test metric from `stats` for pymc or quantile_reg.
4. Report: priors right/wrong (Brier), prep OBSERVED facts that failed to reproduce, chapter claims that are wrong, critic corrections that did or did not hold — each based on your own executions.

---

# 6. Deliverables
1. `_md/44-gdist-bayesian-end-to-end-workflow.ipynb`, executed with outputs (L6 format).
2. `.claude_plans/gdist_textbook_notebook_2026-09-29/priors_ledger.md`, `coverage_ledger.md`, `round_log.md`, `build/` (L6 formats). `prep_evidence.md` is read-only input.
3. `_md/gdist_bayesian_notebook_report_2026-09-29.md`, under 250 lines.
4. `.claude_plans/gdist_textbook_notebook_2026-09-29/verify_nb44.py`, runnable with the build venv (`"$PY" verify_nb44.py`), exit code 0 only if all hold:
   - `nbformat.validate` passes; `metadata.gdist44_execution` present; kernelspec `python3`; title does not match `# Chapter \d+`.
   - Every code cell has an `execution_count`; `error` outputs only in cells tagged `landmine` or `defect`.
   - Tags: all 36 `ch:` values and all 20 `pkg:` values appear on executed cells; Part headers 0–9 appear in order; the cell tagged `priors` precedes every cell tagged `part:1.*`; there is one `update` cell per Part 1–8.
   - The coverage cell's output shows no assertion error.
   - `priors_ledger.md` has 41 data rows and `coverage_ledger.md` 56; the report is under 250 lines and has the six L6 headings.
5. Optional README edit (either form, never both): (a) append `44` to the Notebooks cell of the existing `[interpret]`, `[dashboard]`, `[regime]` and `[mlflow]` rows, and add rows for `pymc` `[bayes]`, `duckdb` `[sql]`, `econml` `[causal]`, `fastmcp` `[mcp]`, `SALib`/`PyALE` `[sensitivity]`, `pyHSICLasso` `[hsic]`, `knockpy` `[knockoff]`, and prophet as a standalone install (not `[timeseries]`), each listing `44`; or (b) a short `## gdist Bayesian end-to-end (44)` section listing those extras and the standalone prophet install. Afterwards run `"$PY" -m pytest tests/test_architecture/test_notebook_corpus.py -q` (pytest comes with `--extra dev`; if absent, import the module and call its test functions) and revert your README edit if it fails.

**Budgets:** notebook execution ~25 min, hard cap 45; MCMC draws=300, tune=300, chains=2, `random_seed=1` for every PyMC fit (~12 fits at 4–27 s after the first compile); `dynamic_reg` one fit ~130 s; optional headline fit at draws=1000/tune=1000 behind `FINAL_RUN` (runtime INFERRED ~3×).

# 7. Constraints recap
- No commit or push. Write only the L4 paths; runtime artifacts under `OUT`; throwaway files under `$ROOT`.
- Do not edit `py_*`. Library defects go in the report with file:line where you can find it (e.g. `py_hardhat/mold.py:237-265`, `py_yardstick/metrics.py:419-466`, `py_tune/tune.py:580-592`, `iteration_state.py:151-161`, `recipe.py ~8482`, `py_bayes/engines/pymc_linear_reg.py:132-142`).
- Sanctioned generator data plus labelled derivations only.
- Chronological and per-group splits; drop `group` from modelling frames.
- `n_jobs=1`, `JOBLIB_MULTIPROCESSING=0`, `OMP_NUM_THREADS=1`, sqlite MLflow, `PYTENSOR_FLAGS` before the pymc import.
- No servers, no browsers, no `fig.show()`; `show=False` only where the signature has it.
- Install only into the external venv (Option A) — never into the repo. If installs are impossible, use Option B, or stop and report.

# 8. Kickoff
1. Round 0: `env.sh`, smoke test (including one in-process PyMC cell and one kernel attempt), data both ways, counts, reading plan, seeded ledgers.
2. Part 0: priors and pre-registration **before** any data summary; record `FROZEN`.
3. Parts 1 → 9 in order: exploratory → feature selection → feature engineering → model creation → evaluation/tuning → trust/explain/causal → temporal structure → reporting/production → retrospective, each closing with `update_part`.
4. Final execution via the ladder, `verify_nb44.py`, adversarial pass.
5. Final report with the calibration retrospective, defects and open items.

Begin Round 0 now.
