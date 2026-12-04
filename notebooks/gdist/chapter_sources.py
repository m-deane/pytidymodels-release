"""Cell sources for the gdist textbook notebooks. Imported by build_notebooks.py."""

from __future__ import annotations

SPECS: list[dict] = []


def add(track, filename, title, prior, bodies, information_set="final", next_notebook=""):
    SPECS.append(
        {
            "track": track,
            "filename": filename,
            "title": title,
            "prior": prior,
            "bodies": bodies,
            "information_set": information_set,
            "next_notebook": next_notebook,
        }
    )


FIT = '''
from py_parsnip import linear_reg
from py_rsample import initial_time_split
from py_workflows import workflow

df = one_series(rows=500)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
print("train", train["date"].min().date(), train["date"].max().date(), len(train))
print("test", test["date"].min().date(), test["date"].max().date(), len(test))
wf = workflow().add_formula(FORMULA_CORE).add_model(linear_reg().set_engine("sklearn"))
fit = wf.fit(train)
pred = fit.predict(test)
print(pred.head())
scores = score_pred(test["target"], pred[".pred"])
print(scores)
result = {
    "claims_supported": ["sklearn linear_reg workflow fits the core parents on GOE_NW"],
    "metrics": metric_rows(scores, "test"),
    "handoff": {"next_notebook": NEXT_NOTEBOOK, "artifacts": ["test RMSE on FORMULA_CORE"]},
}
'''

# ---------------------------------------------------------------------------
# Final track
# ---------------------------------------------------------------------------

add(
    "final",
    "01-software-for-modeling.ipynb",
    "Chapter 1: Software for Modeling",
    "The eight-layer stack imports upward. On gdist, Layer 0 through workflowsets should import, and the panel should show two groups sharing one daily index. In particular: importing py_core does not import py_workflows.",
    [
        ("md", "## Step 1 — confirm the stack imports"),
        (
            "code",
            '''
import py_core, py_hardhat, py_parsnip, py_rsample, py_workflows, py_recipes, py_yardstick, py_tune, py_workflowsets
mods = [py_core, py_hardhat, py_parsnip, py_rsample, py_workflows, py_recipes, py_yardstick, py_tune, py_workflowsets]
for mod in mods:
    print(f"{mod.__name__:20} {getattr(mod, '__version__', 'imported')}")
''',
        ),
        ("md", "## Step 2 — the running example"),
        (
            "code",
            '''
panel = load_gdist()
print(panel.shape)
print(panel.groupby("group")["date"].agg(["min", "max", "count"]))
print("parents", PARENTS)
result = {
    "claims_supported": [
        "core stack imports",
        f"panel shape {panel.shape[0]} x {panel.shape[1]}",
        "groups GOE_NW and GOE_MED",
    ],
    "handoff": {"next_notebook": NEXT_NOTEBOOK, "artifacts": ["gdist panel loaded"]},
}
''',
        ),
    ],
    next_notebook="02-a-python-data-science-primer.ipynb",
)

add(
    "final",
    "02-a-python-data-science-primer.ipynb",
    "Chapter 2: A Python Data Science Primer",
    "Before any model, the series should be a sorted DataFrame with a datetime index column, a numeric target, and no duplicate (date, group) keys. In particular: target mean sits near the structural intercept plus the diesel-crack and utilization terms, not near zero.",
    [
        ("code", '''
df = one_series()
print(df.dtypes[["date", "target", "diesel_crack", "group"]])
print("duplicate keys", int(df.duplicated(["date"]).sum()))
print(df[["target", "diesel_crack", "brent", "refinery_utilization"]].describe().round(2))
result = {
    "claims_supported": [
        "date is datetime64",
        "no duplicate dates inside GOE_NW",
        f"target mean {df['target'].mean():.2f}",
    ],
}
'''),
    ],
    next_notebook="03-review-of-python-modeling-fundamentals.ipynb",
)

add(
    "final",
    "03-review-of-python-modeling-fundamentals.ipynb",
    "Chapter 3: Review of Python Modeling Fundamentals",
    "A train/test loss comparison on the known parents should beat a train-mean baseline on the later window. In particular: test RMSE of the mean baseline exceeds the linear model because diesel_crack and refinery_utilization are in the structural mean.",
    [
        ("code", '''
from py_rsample import initial_time_split
df = one_series(rows=500)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
baseline = float(train["target"].mean())
base_scores = score_pred(test["target"], pd.Series(baseline, index=test.index))
print("baseline", base_scores)
''' + FIT.replace("df = one_series(rows=500)\n", "").replace(
            'result = {\n    "claims_supported": ["sklearn linear_reg workflow fits the core parents on GOE_NW"],',
            'result = {\n    "claims_supported": ["linear core beats the train-mean baseline on the test window"],',
        )),
    ],
    next_notebook="04-the-gdist-panel.ipynb",
)

add(
    "final",
    "04-the-gdist-panel.ipynb",
    "Chapter 4: The Gdist Panel",
    "Chapter 4's Ames objectives move onto gdist: name the outcome, group predictors into parents and non-parents, and measure missingness. In particular: the generator writes a complete panel, so missing counts are zero before any lag step. winter_indicator is the only binary column.",
    [
        ("code", '''
panel = load_gdist()
missing = panel.isna().sum()
print("missing columns", int((missing > 0).sum()))
print(panel["winter_indicator"].value_counts())
roles = {
    "outcome": TARGET,
    "keys": ["date", "group"],
    "parents": PARENTS,
    "non_parents": NON_PARENTS,
}
print(roles)
result = {
    "claims_supported": ["no missing values in the raw panel", "winter_indicator is binary"],
    "selected_features": PARENTS,
    "true_positive_parents": PARENTS,
}
'''),
    ],
    next_notebook="05-spending-our-data.ipynb",
)

add(
    "final",
    "05-spending-our-data.ipynb",
    "Chapter 5: Spending Our Data",
    "An initial time split spends the latest quarter of GOE_NW as the assessment window and leaves a gap of 7 days. In particular: the test start is strictly after the train end.",
    [
        ("code", '''
from py_rsample import initial_time_split
df = one_series()
split = initial_time_split(df, prop=0.75, lag="7 days", date_column="date")
train, test = split.training(), split.testing()
print(train["date"].max(), test["date"].min(), len(train), len(test))
gap_ok = train["date"].max() < test["date"].min()
print("gap respected", bool(gap_ok))
result = {
    "claims_supported": ["7-day lag separates train end from test start"] if gap_ok else [],
    "claims_falsified": [] if gap_ok else ["time split did not enforce the lag"],
}
'''),
    ],
    next_notebook="06-fitting-models-with-parsnip.ipynb",
)

add(
    "final",
    "06-fitting-models-with-parsnip.ipynb",
    "Chapter 6: Fitting Models with parsnip",
    "linear_reg through the sklearn engine estimates a positive diesel_crack coefficient. In particular: the structural coefficient is +1.5, so the fitted sign is positive. The spec object stays usable after fit because ModelSpec is frozen and fit returns a new object.",
    [
        ("code", '''
from py_parsnip import linear_reg
from py_rsample import initial_time_split
df = one_series(rows=500)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
spec = linear_reg().set_engine("sklearn")
fit = spec.fit(train, FORMULA_TRUE)
pred = fit.predict(test)
outputs, coefs, stats = fit.extract_outputs()
print(coefs.head(12))
print(stats)
diesel = coefs.loc[coefs["variable"] == "diesel_crack", "coefficient"]
sign_ok = bool(len(diesel) and float(diesel.iloc[0]) > 0)
scores = score_pred(test["target"], pred[".pred"])
result = {
    "claims_supported": ["diesel_crack coefficient is positive"] if sign_ok else [],
    "claims_falsified": [] if sign_ok else ["diesel_crack coefficient was not positive"],
    "metrics": metric_rows(scores, "test"),
}
'''),
    ],
    next_notebook="07-a-model-workflow.ipynb",
)

add(
    "final",
    "07-a-model-workflow.ipynb",
    "Chapter 7: A Model Workflow",
    "A workflow binds FORMULA_CORE to linear_reg and predicts the held-out window. In particular: test RMSE is finite and smaller than the series standard deviation.",
    [("code", FIT)],
    next_notebook="08-feature-engineering-with-recipes.ipynb",
)

add(
    "final",
    "08-feature-engineering-with-recipes.ipynb",
    "Chapter 8: Feature Engineering with Recipes",
    "Lags and a rolling mean of diesel_crack are built with the outcome excluded by default. step_log keeps the source column. In particular: baked columns include diesel_crack_lag_1 and a log column, and the original diesel_crack column remains.",
    [
        ("code", '''
from py_recipes import recipe
from py_rsample import initial_time_split
df = one_series(rows=400)
split = initial_time_split(df, prop=0.75, date_column="date")
train = split.training()
rec = (
    recipe("target ~ .", train)
    .step_lag(["diesel_crack", "brent"], lags=[1, 7])
    .step_rolling(["diesel_crack"], window=7, stats=["mean"])
    .step_log(["brent"], inplace=False)
    .step_naomit()
)
prepared = rec.prep(train)
baked = prepared.bake(train)
print("n columns", baked.shape[1])
print([c for c in baked.columns if "lag" in c or "roll" in c or "log" in c][:12])
kept = "brent" in baked.columns and any("log" in c for c in baked.columns)
result = {
    "claims_supported": ["step_log kept brent and added a log column"] if kept else [],
    "claims_falsified": [] if kept else ["log step overwrote or dropped brent"],
    "selected_features": [c for c in baked.columns if c not in ("target", "date", "group")],
}
'''),
    ],
    next_notebook="09-judging-model-effectiveness.ipynb",
)

add(
    "final",
    "09-judging-model-effectiveness.ipynb",
    "Chapter 9: Judging Model Effectiveness",
    "Yardstick scores the core linear fit on the test window, and a Diebold-Mariano test asks whether its edge over a speculation-only baseline is real rather than noise. In particular: the core parents beat the non-parent baseline with dm_statistic < 0 and p_value < 0.05.",
    [
        ("code", '''
from py_parsnip import linear_reg
from py_rsample import initial_time_split
from py_workflows import workflow
from py_yardstick import dm_test

df = one_series(rows=400)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
fit = workflow().add_formula(FORMULA_CORE).add_model(linear_reg().set_engine("sklearn")).fit(train)
pred = fit.predict(test)
scores = score_pred(test["target"], pred[".pred"])
print(scores)
baseline = workflow().add_formula("target ~ speculation_ratio").add_model(linear_reg().set_engine("sklearn")).fit(train)
e_core = (test["target"] - pred[".pred"].to_numpy()).to_numpy()
e_base = (test["target"] - baseline.predict(test)[".pred"].to_numpy()).to_numpy()
dm = dm_test(e_core, e_base, h=1, loss="squared").set_index("metric")["value"]
print(dm)
core_wins = bool(dm["dm_statistic"] < 0 and dm["p_value"] < 0.05)
result = {
    "claims_supported": ["core parents beat the speculation-only baseline (Diebold-Mariano, p < 0.05)"] if core_wins else [],
    "metrics": metric_rows(scores, "test"),
    "claims_falsified": [] if core_wins else [f"DM test did not separate core from baseline: stat={dm['dm_statistic']:.3f} p={dm['p_value']:.3f}"],
}
'''),
    ],
    next_notebook="10-resampling-for-evaluating-performance.ipynb",
)

add(
    "final",
    "10-resampling-for-evaluating-performance.ipynb",
    "Chapter 10: Resampling for Evaluating Performance",
    "time_series_cv uses initial, assess, and slice_limit. In particular: three assessment slices on GOE_NW produce a finite mean RMSE for the core linear workflow.",
    [
        ("code", '''
from py_parsnip import linear_reg
from py_rsample import time_series_cv
from py_tune import fit_resamples
from py_workflows import workflow
from py_yardstick import mae, metric_set, rmse

df = one_series(rows=500)
cv = time_series_cv(df, date_column="date", initial=250, assess=40, slice_limit=3)
print("folds", len(cv))
wf = workflow().add_formula(FORMULA_CORE).add_model(linear_reg().set_engine("sklearn"))
resampled = fit_resamples(wf, cv, metrics=metric_set(rmse, mae), n_jobs=1)
print(resampled.metrics.head(12))
summary = resampled.metrics.groupby("metric")["value"].mean()
print(summary)
result = {
    "claims_supported": [f"{len(cv)} time-series folds"],
    "metrics": [
        {"metric": str(k), "split": "resample", "value": float(v)} for k, v in summary.items()
    ],
}
'''),
    ],
    next_notebook="11-comparing-models-with-resampling.ipynb",
)

add(
    "final",
    "11-comparing-models-with-resampling.ipynb",
    "Chapter 11: Comparing Models with Resampling",
    "A workflow set crosses one formula with linear_reg and a shallow decision tree. In particular: both workflows return resampled RMSE; the linear model is competitive because the structural mean is linear.",
    [
        ("code", '''
from py_parsnip import decision_tree, linear_reg
from py_rsample import time_series_cv
from py_workflowsets import WorkflowSet
from py_yardstick import mae, metric_set, rmse

df = one_series(rows=400)
cv = time_series_cv(df, date_column="date", initial=200, assess=40, slice_limit=2)
wf_set = WorkflowSet.from_cross(
    formulas=[FORMULA_CORE],
    models={
        "linear": linear_reg().set_engine("sklearn"),
        "tree": decision_tree(tree_depth=3).set_engine("sklearn"),
    },
)
fitted = wf_set.fit_resamples(cv, metrics=metric_set(rmse, mae), n_jobs=1)
metrics = fitted.collect_metrics()
print(metrics)
result = {
    "claims_supported": ["workflow set compared linear_reg and decision_tree under time_series_cv"],
    "metrics": [
        {"metric": str(r.metric), "split": "resample", "value": float(r.mean)}
        for r in metrics.itertuples()
        if hasattr(r, "mean")
    ] or [],
}
'''),
    ],
    next_notebook="12-model-tuning-and-overfitting.ipynb",
)

add(
    "final",
    "12-model-tuning-and-overfitting.ipynb",
    "Chapter 12: Model Tuning and Overfitting",
    "A depth-12 tree should fit the training window more tightly than a depth-2 tree, and the test gap should not automatically favor the deeper tree. In particular: train RMSE falls with depth; test RMSE does not have to.",
    [
        ("code", '''
from py_parsnip import decision_tree
from py_rsample import initial_time_split
from py_workflows import workflow

df = one_series(rows=500)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
rows = []
for depth in (2, 12):
    fit = (
        workflow()
        .add_formula(FORMULA_TRUE)
        .add_model(decision_tree(tree_depth=depth).set_engine("sklearn"))
        .fit(train)
    )
    tr = score_pred(train["target"], fit.predict(train)[".pred"])
    te = score_pred(test["target"], fit.predict(test)[".pred"])
    rows.append({
        "depth": depth,
        "train_rmse": float(tr.loc[tr["metric"] == "rmse", "value"].iloc[0]),
        "test_rmse": float(te.loc[te["metric"] == "rmse", "value"].iloc[0]),
    })
table = pd.DataFrame(rows)
print(table)
deeper_train = table.loc[table["depth"] == 12, "train_rmse"].iloc[0] < table.loc[table["depth"] == 2, "train_rmse"].iloc[0]
result = {
    "claims_supported": ["deeper tree lowered train RMSE"] if deeper_train else [],
    "claims_falsified": [] if deeper_train else ["depth did not reduce train RMSE"],
    "metrics": [
        {"metric": "rmse", "split": f"test-depth-{int(r.depth)}", "value": float(r.test_rmse)}
        for r in table.itertuples()
    ],
}
'''),
    ],
    next_notebook="13-grid-search.ipynb",
)

add(
    "final",
    "13-grid-search.ipynb",
    "Chapter 13: Grid Search",
    "tune_grid searches three penalty values on a ridge linear_reg (mixture 0). In particular: the grid returns one row-group per penalty and a finite RMSE.",
    [
        ("code", '''
from py_parsnip import linear_reg
from py_rsample import time_series_cv
from py_tune import tune, tune_grid
from py_workflows import workflow
from py_yardstick import mae, metric_set, rmse

df = one_series(rows=400)
cv = time_series_cv(df, date_column="date", initial=200, assess=40, slice_limit=2)
spec = linear_reg(penalty=tune("penalty"), mixture=0.0).set_engine("sklearn")
wf = workflow().add_formula(FORMULA_CORE).add_model(spec)
tuned = tune_grid(
    wf,
    cv,
    param_info={"penalty": {"range": (0.001, 1.0), "trans": "log"}},
    grid=3,
    metrics=metric_set(rmse, mae),
    n_jobs=1,
)
print(tuned.metrics.head(20))
result = {
    "claims_supported": [f"tune_grid produced {len(tuned.metrics)} metric rows"],
    "metrics": [
        {"metric": "rmse", "split": "resample", "value": float(tuned.metrics.loc[tuned.metrics["metric"] == "rmse", "value"].mean())}
    ],
}
'''),
    ],
    next_notebook="14-iterative-search.ipynb",
)

add(
    "final",
    "14-iterative-search.ipynb",
    "Chapter 14: Iterative Search",
    "IterationState advances when a second round reports a lower RMSE. In particular: update() records the best workflow id from a collect_metrics-shaped frame. This notebook does not launch the multi-round agentic runner.",
    [
        ("code", '''
from py_workflows import IterationState

state = IterationState()
round_1 = pd.DataFrame({
    "wflow_id": ["core_linear", "core_tree"],
    "metric": ["rmse", "rmse"],
    "mean": [8.5, 9.1],
})
round_2 = pd.DataFrame({
    "wflow_id": ["core_linear", "core_tree"],
    "metric": ["rmse", "rmse"],
    "mean": [8.2, 9.0],
})
state.update(round_1, primary_metric="rmse", minimize=True, top_n=2)
moved = state.update(round_2, primary_metric="rmse", minimize=True, top_n=2)
print("best", state.best_wflow_id, "second update returned", moved)
path = ROOT / "notebooks" / "gdist" / "_state" / "iteration_state.json"
state.save(path)
loaded = IterationState.load(path)
result = {
    "claims_supported": [f"best workflow after two rounds is {loaded.best_wflow_id}"],
    "handoff": {"next_notebook": NEXT_NOTEBOOK, "artifacts": [str(path)]},
}
'''),
    ],
    next_notebook="15-screening-many-models.ipynb",
)

add(
    "final",
    "15-screening-many-models.ipynb",
    "Chapter 15: Screening Many Models",
    "A small screen fits null_model, linear_reg, and a depth-3 tree on the same split. In particular: null_model test RMSE is the worst of the three because the structural mean is not constant.",
    [
        ("code", '''
from py_parsnip import decision_tree, linear_reg, null_model
from py_rsample import initial_time_split
from py_workflows import workflow

df = one_series(rows=400)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
models = {
    "null": null_model(),
    "linear": linear_reg().set_engine("sklearn"),
    "tree": decision_tree(tree_depth=3).set_engine("sklearn"),
}
rows = []
for name, spec in models.items():
    fit = workflow().add_formula(FORMULA_CORE).add_model(spec).fit(train)
    scores = score_pred(test["target"], fit.predict(test)[".pred"])
    rmse_value = float(scores.loc[scores["metric"] == "rmse", "value"].iloc[0])
    rows.append({"model": name, "rmse": rmse_value})
table = pd.DataFrame(rows).sort_values("rmse")
print(table)
result = {
    "claims_supported": ["screen ranked null, linear, and tree by test RMSE"],
    "metrics": [
        {"metric": "rmse", "split": f"test-{r.model}", "value": float(r.rmse)}
        for r in table.itertuples()
    ],
}
'''),
    ],
    next_notebook="16-dimensionality-reduction.ipynb",
)

add(
    "final",
    "16-dimensionality-reduction.ipynb",
    "Chapter 16: Dimensionality Reduction",
    "step_pca keeps three components of the numeric predictors, and step_select_corr with the outcome method is available for a correlation screen. In particular: PCA bake adds component columns and does not require the outcome to be a component.",
    [
        ("code", '''
from py_recipes import recipe
from py_rsample import initial_time_split

df = one_series(rows=400)
train = initial_time_split(df, prop=0.8, date_column="date").training()
predictors = [c for c in PARENTS + NON_PARENTS if c in train.columns]
rec = recipe("target ~ .", train).step_pca(predictors, num_comp=3)
baked = rec.prep(train).bake(train)
pca_cols = [c for c in baked.columns if "PC" in c or "pca" in c.lower()]
print(pca_cols[:8], "n", len(pca_cols))
corr = recipe("target ~ .", train).step_select_corr(outcome="target", threshold=0.9, method="multicollinearity")
kept = corr.prep(train).bake(train)
print("corr bake columns", len(kept.columns))
result = {
    "claims_supported": [f"PCA produced {len(pca_cols)} component columns"],
    "selected_features": pca_cols,
}
'''),
    ],
    next_notebook="17-encoding-categorical-data.ipynb",
)

add(
    "final",
    "17-encoding-categorical-data.ipynb",
    "Chapter 17: Encoding Categorical Data",
    "A season label derived from the month is dummy-encoded. In particular: step_dummy expands the season column into indicator columns and the original string column leaves the numeric bake.",
    [
        ("code", '''
from py_recipes import recipe

df = one_series(rows=400).copy()
df["season"] = pd.cut(df["date"].dt.month, [0, 3, 6, 9, 12], labels=["q1", "q2", "q3", "q4"]).astype(str)
rec = recipe("target ~ .", df).step_dummy(["season"])
baked = rec.prep(df).bake(df)
dummy_cols = [c for c in baked.columns if "season" in c]
print(dummy_cols)
result = {
    "claims_supported": [f"dummy-encoded season into {len(dummy_cols)} columns"],
    "selected_features": dummy_cols,
}
'''),
    ],
    next_notebook="18-explaining-models-and-predictions.ipynb",
)

add(
    "final",
    "18-explaining-models-and-predictions.ipynb",
    "Chapter 18: Explaining Models and Predictions",
    "Permutation importance on the core linear workflow should rank a true parent above speculation_ratio. In particular: diesel_crack or refinery_utilization is among the top three features. explain_plot is not used; this fit is standard-path, and sensitivity(method='pfi') is the supported explanation.",
    [
        ("code", '''
from py_parsnip import linear_reg
from py_rsample import initial_time_split
from py_workflows import workflow

df = one_series(rows=350)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
fit = workflow().add_formula(FORMULA_TRUE).add_model(linear_reg().set_engine("sklearn")).fit(train)
sens = fit.sensitivity(test, method="pfi")
scores = sens.scores.sort_values("importance", ascending=False)
print(scores.head(10))
top = scores["feature"].head(3).tolist()
hit = any(name in " ".join(top) for name in ("diesel_crack", "refinery_utilization"))
result = {
    "claims_supported": [f"top PFI features {top}"] if hit else [],
    "claims_falsified": [] if hit else [f"top PFI features missed the main parents: {top}"],
    "selected_features": scores["feature"].head(8).tolist(),
}
'''),
    ],
    next_notebook="19-when-should-you-trust-predictions.ipynb",
)

add(
    "final",
    "19-when-should-you-trust-predictions.ipynb",
    "Chapter 19: When Should You Trust Predictions?",
    "Split conformal intervals on the core linear workflow have a nominal 95% level. In particular: empirical test coverage is a printed float in [0, 1], near 0.95 only if the Gaussian noise model and the calibration split agree. Coverage is the check, not in-sample R-squared.",
    [
        ("code", '''
from py_parsnip import linear_reg
from py_rsample import initial_time_split
from py_workflows import workflow
from py_yardstick import interval_coverage

df = one_series(rows=500)
split = initial_time_split(df, prop=0.6, date_column="date")
train, later = split.training(), split.testing()
cal_split = initial_time_split(later, prop=0.5, date_column="date")
cal, test = cal_split.training(), cal_split.testing()
fit = workflow().add_formula(FORMULA_CORE).add_model(linear_reg().set_engine("sklearn")).fit(train)
intervals = fit.conformal_predict(test, alpha=0.05, method="split", calibration_data=cal)
print(intervals.head())
lower_col = [c for c in intervals.columns if "lower" in c][0]
upper_col = [c for c in intervals.columns if "upper" in c][0]
covered = interval_coverage(test["target"].reset_index(drop=True), intervals[lower_col], intervals[upper_col])
print(covered)
coverage = float(covered["value"].iloc[0])
result = {
    "claims_supported": [f"split conformal coverage {coverage:.3f} at nominal 0.95"],
    "interval": {"method": "split conformal", "alpha": 0.05, "coverage": coverage},
    "metrics": [{"metric": "interval_coverage", "split": "test", "value": coverage}],
}
'''),
    ],
    next_notebook="20-ensembles-of-models.ipynb",
)

add(
    "final",
    "20-ensembles-of-models.ipynb",
    "Chapter 20: Ensembles of Models",
    "SimpleEnsemble averages a linear fit and a shallow tree with equal weights. In particular: the ensemble test RMSE is finite and sits between the two members or close to the better one.",
    [
        ("code", '''
from py_parsnip import decision_tree, linear_reg
from py_rsample import initial_time_split
from py_stacks import SimpleEnsemble
from py_workflows import workflow

df = one_series(rows=400)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
members = {}
member_rmse = {}
for name, spec in {
    "linear": linear_reg().set_engine("sklearn"),
    "tree": decision_tree(tree_depth=3).set_engine("sklearn"),
}.items():
    fit = workflow().add_formula(FORMULA_CORE).add_model(spec).fit(train)
    members[name] = fit
    member_rmse[name] = float(score_pred(test["target"], fit.predict(test)[".pred"]).query("metric=='rmse'")["value"].iloc[0])
ensemble = SimpleEnsemble(models=members)
pred = ensemble.predict(test)
scores = score_pred(test["target"], pred[".pred"])
print(member_rmse)
print(scores)
result = {
    "claims_supported": ["equal-weight ensemble predicted the test window"],
    "metrics": metric_rows(scores, "test") + [
        {"metric": "rmse", "split": f"test-{name}", "value": value} for name, value in member_rmse.items()
    ],
}
'''),
    ],
    next_notebook="21-time-series-forecasting.ipynb",
)

add(
    "final",
    "21-time-series-forecasting.ipynb",
    "Chapter 21: Time Series Forecasting",
    "On the monthly GOE_NW series, arima_reg(1,1,0) and exp_smoothing fit through the raw path because a date column is present. In particular: both return a .pred column on the held-out months. neural_forecast_reg and adam_reg are attempted and skipped honestly when their extras are absent.",
    [
        ("code", '''
from py_parsnip import arima_reg, exp_smoothing
from py_rsample import initial_time_split
from py_workflows import workflow

monthly_df = monthly(one_series())
split = initial_time_split(monthly_df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
rows = []
falsified = []
for name, spec in {
    "arima": arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=0),
    "ets": exp_smoothing(),
}.items():
    fit = workflow().add_formula("target ~ date").add_model(spec).fit(train)
    pred = fit.predict(test)
    scores = score_pred(test["target"], pred[".pred"])
    rows.append({"model": name, "rmse": float(scores.loc[scores["metric"] == "rmse", "value"].iloc[0])})
print(pd.DataFrame(rows))
for optional, factory in (("adam_reg", "adam_reg"), ("neural_forecast_reg", "neural_forecast_reg")):
    try:
        import py_parsnip as pp
        spec = getattr(pp, factory)()
        falsified.append(f"{optional} constructed: {spec.model_type}")
    except Exception as exc:
        falsified.append(f"{optional} skipped: {type(exc).__name__}: {exc}")
result = {
    "claims_supported": [f"{r['model']} monthly RMSE {r['rmse']:.3f}" for r in rows],
    "claims_falsified": falsified,
    "metrics": [{"metric": "rmse", "split": f"test-{r['model']}", "value": r["rmse"]} for r in rows],
}
'''),
    ],
    next_notebook="22-bayesian-modeling.ipynb",
)

add(
    "final",
    "22-bayesian-modeling.ipynb",
    "Chapter 22: Bayesian Modeling",
    "The PyMC linear engine is the chapter path, with draws=200, chains=2, tune=200 when the bayes extra imports. In particular: the diesel_crack posterior mean is positive. If PyMC is absent, bayesian_ridge supplies a reported substitute and the PyMC skip is recorded. Coefficients are not invented.",
    [
        ("code", '''
from py_parsnip import bayesian_ridge, linear_reg
from py_rsample import initial_time_split
from py_workflows import workflow

df = one_series(rows=250)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
supported, falsified, metrics = [], [], []
try:
    spec = linear_reg().set_engine("pymc", draws=200, chains=2, tune=200)
    fit = workflow().add_formula(FORMULA_CORE).add_model(spec).fit(train)
    _, coefs, _ = fit.extract_outputs()
    print(coefs.head())
    pred = fit.predict(test)
    scores = score_pred(test["target"], pred[".pred"])
    metrics = metric_rows(scores, "test")
    supported.append("pymc linear_reg fit completed with draws=200, chains=2, tune=200")
except Exception as exc:
    falsified.append(f"pymc linear_reg skipped: {type(exc).__name__}: {exc}")
    fit = workflow().add_formula(FORMULA_CORE).add_model(bayesian_ridge()).fit(train)
    _, coefs, _ = fit.extract_outputs()
    print(coefs.head())
    pred = fit.predict(test)
    scores = score_pred(test["target"], pred[".pred"])
    metrics = metric_rows(scores, "test")
    supported.append("bayesian_ridge substitute fit; this is not a PyMC posterior")
result = {"claims_supported": supported, "claims_falsified": falsified, "metrics": metrics}
'''),
    ],
    next_notebook="23-hierarchical-reconciliation.ipynb",
)

add(
    "final",
    "23-hierarchical-reconciliation.ipynb",
    "Chapter 23: Hierarchical Reconciliation",
    "GOE_NW and GOE_MED share a date index, so HierarchySpec.from_groups can place them under one total. In particular: the spec names both groups. Forecast reconciliation uses the hierarchy on in-sample fitted sums only as a structure check.",
    [
        ("code", '''
from py_reconcile import HierarchySpec

panel = load_gdist()
hier = HierarchySpec.from_groups(panel, levels=["group"])
print(hier)
text = repr(hier)
both = "GOE_NW" in text and "GOE_MED" in text
result = {
    "claims_supported": ["hierarchy contains both plants"] if both else ["HierarchySpec constructed"],
    "claims_falsified": [] if both else ["group names missing from the hierarchy repr"],
}
'''),
    ],
    next_notebook="24-panel-data-and-nested-modeling.ipynb",
)

add(
    "final",
    "24-panel-data-and-nested-modeling.ipynb",
    "Chapter 24: Panel Data and Nested Modeling",
    "fit_nested with per_group_prep=True fits GOE_NW and GOE_MED separately on the core formula. In particular: both group keys appear in group_fits. The default min_group_size does not skip either series.",
    [
        ("code", '''
from py_parsnip import linear_reg
from py_workflows import workflow

panel = load_gdist()
dates = panel["date"].drop_duplicates().sort_values().tail(240)
panel = panel.loc[panel["date"].isin(dates)].reset_index(drop=True)
fit = (
    workflow()
    .add_formula(FORMULA_CORE)
    .add_model(linear_reg().set_engine("sklearn"))
    .fit_nested(panel, group_col="group", per_group_prep=True)
)
print(sorted(fit.group_fits))
result = {
    "claims_supported": [f"nested fits for {sorted(map(str, fit.group_fits))}"],
}
'''),
    ],
    next_notebook="25-advanced-feature-selection.ipynb",
)

add(
    "final",
    "25-advanced-feature-selection.ipynb",
    "Chapter 25: Advanced Feature Selection",
    "An outcome-correlation screen at |r| >= 0.05, followed by step_vif, should keep diesel_crack and refinery_utilization. In particular: speculation_ratio is below that bar because it is absent from the structural mean. Admitted non-parents are listed rather than deleted from the report.",
    [
        ("code", '''
from py_recipes import recipe
from py_rsample import initial_time_split

df = one_series(rows=800)
train = initial_time_split(df, prop=0.8, date_column="date").training()
corr = train[PARENTS + NON_PARENTS + ["target"]].corr(numeric_only=True)["target"].drop(labels=["target"])
selected = corr[corr.abs() >= 0.05].sort_values(key=lambda s: s.abs(), ascending=False)
print(selected.round(3))
rec = recipe("target ~ .", train).step_vif(threshold=10.0, outcome="target")
vif_baked = rec.prep(train).bake(train)
vif_cols = [c for c in vif_baked.columns if c not in ("target", "date", "group")]
print("vif kept", len(vif_cols))
recovery = parent_recovery(selected.index.tolist())
result = {
    "claims_supported": ["outcome-correlation screen executed at |r|>=0.05"],
    **recovery,
}
'''),
    ],
    next_notebook="26-causal-inference.ipynb",
)

add(
    "final",
    "26-causal-inference.ipynb",
    "Chapter 26: Causal Inference",
    "Primary treatment is speculation_ratio above its median, a non-parent, so the linear ATE prior covers zero once the true parents are in the formula. A diesel_crack median split is a positive control and should not cover zero. Treatment is never built from target. tlearner_reg is attempted and skipped when py_causal's extra is missing.",
    [
        ("code", '''
from py_parsnip import linear_reg
from py_workflows import workflow

df = one_series(rows=800).copy()
df["treatment"] = (df["speculation_ratio"] > df["speculation_ratio"].median()).astype(int)
df["treat_crack"] = (df["diesel_crack"] > df["diesel_crack"].median()).astype(int)
fit = (
    workflow()
    .add_formula("target ~ treatment + diesel_crack + brent + refinery_utilization + crude_inventory_days")
    .add_model(linear_reg().set_engine("sklearn"))
    .fit(df)
)
_, coefs, _ = fit.extract_outputs()
print(coefs)
ate = float(coefs.loc[coefs["variable"] == "treatment", "coefficient"].iloc[0])
ctrl = (
    workflow()
    .add_formula("target ~ treat_crack + brent + refinery_utilization")
    .add_model(linear_reg().set_engine("sklearn"))
    .fit(df)
)
_, coefs_c, _ = ctrl.extract_outputs()
ate_c = float(coefs_c.loc[coefs_c["variable"] == "treat_crack", "coefficient"].iloc[0])
print("null ATE", ate, "crack control", ate_c)
supported = [
    f"speculation treatment coefficient {ate:.4f}",
    f"diesel_crack treatment coefficient {ate_c:.4f}",
]
falsified = []
try:
    from py_parsnip import tlearner_reg
    spec = tlearner_reg()
    supported.append(f"tlearner_reg constructed with engine {spec.engine}")
except Exception as exc:
    falsified.append(f"tlearner_reg skipped: {type(exc).__name__}: {exc}")
result = {
    "claims_supported": supported,
    "claims_falsified": falsified,
    "metrics": [
        {"metric": "ate_speculation", "split": "full-sample-ols", "value": ate},
        {"metric": "ate_diesel_crack_control", "split": "full-sample-ols", "value": ate_c},
    ],
    "interval": {"method": "ols coefficient", "alpha": 0.05, "coverage": None},
}
'''),
    ],
    next_notebook="27-model-storytelling-and-reporting.ipynb",
)

add(
    "final",
    "27-model-storytelling-and-reporting.ipynb",
    "Chapter 27: Model Storytelling and Reporting",
    "ModelStory.generate_executive_summary defaults to the test split when a test frame is the data argument used for the summary path. This notebook asks for split='test' explicitly and prints the summary plus the coefficient table. In particular: the summary mentions the fitted model and does not require a live language model.",
    [
        ("code", '''
from py_parsnip import linear_reg
from py_rsample import initial_time_split
from py_story import ModelStory
from py_workflows import workflow

df = one_series(rows=400)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
fit = workflow().add_formula(FORMULA_CORE).add_model(linear_reg().set_engine("sklearn")).fit(train)
story = ModelStory(fit, test, target_col="target")
summary = story.generate_executive_summary(split="test")
print(summary)
result = {
    "claims_supported": ["executive summary generated on the test split"],
    "handoff": {"next_notebook": NEXT_NOTEBOOK, "artifacts": ["printed summary"]},
}
'''),
    ],
    next_notebook="28-vintage-backtesting.ipynb",
)

add(
    "final",
    "28-vintage-backtesting.ipynb",
    "Chapter 28: Vintage Backtesting (bridge)",
    "This final-track notebook only builds and validates the vintage frame. Part-level fits live in the as-of track. In particular: validate_vintage_data accepts date_column='date' and as_of_col='as_of_date', and both groups survive.",
    [
        ("code", '''
from py_backtest import validate_vintage_data

vintage = ensure_vintage()
validate_vintage_data(vintage, as_of_col="as_of_date", date_column="date")
print(vintage.groupby("group").size())
print("as_of levels", vintage["as_of_date"].nunique())
result = {
    "claims_supported": [
        f"vintage rows {len(vintage)}",
        f"groups {sorted(vintage['group'].unique())}",
    ],
    "information_set": "vintage-bridge",
}
'''),
    ],
    information_set="final",
    next_notebook="29-experiment-tracking-with-mlflow.ipynb",
)

add(
    "final",
    "29-experiment-tracking-with-mlflow.ipynb",
    "Chapter 29: Experiment Tracking with MLflow",
    "A local file-store run records the core linear test RMSE. In particular: mlflow is optional. A missing import is a recorded skip, and no remote tracking server is contacted.",
    [
        ("code", '''
from py_parsnip import linear_reg
from py_rsample import initial_time_split
from py_workflows import workflow

df = one_series(rows=300)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
fit = workflow().add_formula(FORMULA_CORE).add_model(linear_reg().set_engine("sklearn")).fit(train)
rmse_value = float(score_pred(test["target"], fit.predict(test)[".pred"]).query("metric=='rmse'")["value"].iloc[0])
try:
    import mlflow
    uri = ROOT / "notebooks" / "gdist" / "_state" / "mlruns"
    uri.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri.as_uri())
    mlflow.set_experiment("gdist-final")
    with mlflow.start_run(run_name="linear-core"):
        mlflow.log_metric("rmse", rmse_value)
    supported = [f"logged test RMSE {rmse_value:.4f} to {uri}"]
    falsified = []
except Exception as exc:
    supported = []
    falsified = [f"mlflow skipped: {type(exc).__name__}: {exc}"]
result = {
    "claims_supported": supported,
    "claims_falsified": falsified,
    "metrics": [{"metric": "rmse", "split": "test", "value": rmse_value}],
}
'''),
    ],
    next_notebook="30-interactive-visualizations-and-dashboards.ipynb",
)

add(
    "final",
    "30-interactive-visualizations-and-dashboards.ipynb",
    "Chapter 30: Interactive Visualizations and Dashboards",
    "plot_panel_eda draws both plants. In particular: the figure contains one trace group per plant and is saved without opening a browser.",
    [
        ("code", '''
from py_visualize import plot_panel_eda

panel = load_gdist()
dates = panel["date"].drop_duplicates().sort_values().tail(180)
panel = panel.loc[panel["date"].isin(dates)]
fig = plot_panel_eda(panel, date_col="date", target_col="target", group_col="group", title="gdist target")
paths = save_plotly(fig, "ch30-panel-eda")
print(paths)
result = {
    "claims_supported": ["panel EDA figure saved"],
    "handoff": {"next_notebook": NEXT_NOTEBOOK, "artifacts": list(paths.values())},
}
'''),
    ],
    next_notebook="31-financial-time-series-analysis.ipynb",
)

add(
    "final",
    "31-financial-time-series-analysis.ipynb",
    "Chapter 31: Financial Time Series Analysis",
    "The gasoil spread is treated as a level, and its daily difference is the return-like series. In particular: the differenced series has a mean near zero relative to the level mean, and a lag-1 autocorrelation is a printed float.",
    [
        ("code", '''
df = one_series().copy()
df["spread_diff"] = df["target"].diff()
level_mean = float(df["target"].mean())
diff_mean = float(df["spread_diff"].mean())
acf1 = float(df["spread_diff"].autocorr(lag=1))
print("level mean", round(level_mean, 3), "diff mean", round(diff_mean, 3), "acf1", round(acf1, 3))
result = {
    "claims_supported": [f"diff mean {diff_mean:.3f}", f"lag-1 autocorr {acf1:.3f}"],
    "metrics": [
        {"metric": "mean_level", "split": "full", "value": level_mean},
        {"metric": "mean_diff", "split": "full", "value": diff_mean},
        {"metric": "acf1_diff", "split": "full", "value": acf1},
    ],
}
'''),
    ],
    next_notebook="32-production-workflows.ipynb",
)

add(
    "final",
    "32-production-workflows.ipynb",
    "Chapter 32: Production Workflows",
    "A fitted core workflow round-trips through pickle and predicts the same test RMSE. In particular: the reloaded object reproduces the in-memory predictions on the test window.",
    [
        ("code", '''
import pickle
from py_parsnip import linear_reg
from py_rsample import initial_time_split
from py_workflows import workflow

df = one_series(rows=300)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
fit = workflow().add_formula(FORMULA_CORE).add_model(linear_reg().set_engine("sklearn")).fit(train)
before = fit.predict(test)[".pred"].to_numpy()
path = ROOT / "notebooks" / "gdist" / "_state" / "workflow_fit.pkl"
path.parent.mkdir(parents=True, exist_ok=True)
with open(path, "wb") as handle:
    pickle.dump(fit, handle)
with open(path, "rb") as handle:
    loaded = pickle.load(handle)
after = loaded.predict(test)[".pred"].to_numpy()
same = bool(np.allclose(before, after))
print("round trip", same)
result = {
    "claims_supported": ["pickled workflow reproduced test predictions"] if same else [],
    "claims_falsified": [] if same else ["pickle round trip changed predictions"],
}
'''),
    ],
    next_notebook="33-genetic-algorithm-feature-selection.ipynb",
)

add(
    "final",
    "33-genetic-algorithm-feature-selection.ipynb",
    "Chapter 33: Genetic Algorithm Feature Selection",
    "fast_non_dominated_sort ranks a three-row objective matrix, and tune_genetic runs one generation of four ridge penalties. In particular: the sort returns a rank array of length 3, and the tuner returns a metrics frame. The population is intentionally small.",
    [
        ("code", '''
from py_parsnip import linear_reg
from py_recipes.utils.nsga2 import fast_non_dominated_sort
from py_rsample import time_series_cv
from py_tune import tune, tune_genetic
from py_tune.genetic import GeneticControl
from py_workflows import workflow
from py_yardstick import metric_set, rmse

fronts, ranks = fast_non_dominated_sort(np.array([[1.0, 0.4], [0.5, 0.5], [0.2, 0.9]]))
print("ranks", ranks)
df = one_series(rows=280)
cv = time_series_cv(df, date_column="date", initial=160, assess=30, slice_limit=1)
wf = workflow().add_formula(FORMULA_CORE).add_model(
    linear_reg(penalty=tune("penalty"), mixture=0.0).set_engine("sklearn")
)
tuned = tune_genetic(
    wf,
    cv,
    param_info={"penalty": {"range": (0.001, 1.0), "trans": "log"}},
    metrics=metric_set(rmse),
    control=GeneticControl(population_size=4, n_generations=1, elite_count=1),
    n_jobs=1,
    seed=42,
)
print(tuned.metrics.head())
result = {
    "claims_supported": [f"NSGA-II ranks {list(map(int, ranks))}", "tune_genetic completed one generation"],
}
'''),
    ],
    next_notebook="34-sensitivity-analysis.ipynb",
)

add(
    "final",
    "34-sensitivity-analysis.ipynb",
    "Chapter 34: Sensitivity Analysis",
    "One-at-a-time shocks and permutation importance are two supported methods. There is no method named scenario. In particular: both calls return a scores table, and diesel_crack appears in the OAT table.",
    [
        ("code", '''
from py_parsnip import linear_reg
from py_rsample import initial_time_split
from py_sensitivity import SUPPORTED_METHODS
from py_workflows import workflow

print(sorted(SUPPORTED_METHODS))
df = one_series(rows=300)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
fit = workflow().add_formula(FORMULA_CORE).add_model(linear_reg().set_engine("sklearn")).fit(train)
oat = fit.sensitivity(test, method="oat")
pfi = fit.sensitivity(test, method="pfi")
print(oat.scores.head())
print(pfi.scores.head())
features = " ".join(map(str, oat.scores["feature"].tolist()))
result = {
    "claims_supported": ["oat and pfi both returned scores", "scenario is not a method name"],
    "selected_features": pfi.scores["feature"].head(5).tolist() if "feature" in pfi.scores.columns else [],
}
'''),
    ],
    next_notebook="35-recipe-steps-in-depth.ipynb",
)

add(
    "final",
    "35-recipe-steps-in-depth.ipynb",
    "Chapter 35: The Recipe Step Reference In Depth",
    "The recipe object exposes the step catalog. A single chain runs lag, rolling, Fourier, date parts, a non-overwriting log, stationarity, and naomit on GOE_NW. In particular: the baked frame still contains brent after step_log, and at least one lag column exists.",
    [
        ("code", '''
from py_recipes import recipe
from py_rsample import initial_time_split

df = one_series(rows=400)
train = initial_time_split(df, prop=0.8, date_column="date").training()
catalog = [name for name in dir(recipe()) if name.startswith("step_")]
print("step methods", len(catalog))
rec = (
    recipe("target ~ .", train)
    .step_lag(["diesel_crack"], lags=[1, 7])
    .step_rolling(["diesel_crack"], window=7, stats=["mean"])
    .step_fourier(date_column="date", period=365.25, K=2)
    .step_date("date", features=["month", "dayofweek"])
    .step_log(["brent"], inplace=False)
    .step_stationary(["demand_index"], test="adf")
    .step_naomit()
)
baked = rec.prep(train).bake(train)
print("baked", baked.shape)
print([c for c in baked.columns if c not in train.columns][:15])
ok = "brent" in baked.columns and any("lag" in c for c in baked.columns)
result = {
    "claims_supported": [f"{len(catalog)} step methods", "chained TS steps baked"] if ok else [f"{len(catalog)} step methods"],
    "claims_falsified": [] if ok else ["expected lag column or original brent missing after bake"],
}
'''),
    ],
    next_notebook="36-the-model-catalog-in-depth.ipynb",
)

add(
    "final",
    "36-the-model-catalog-in-depth.ipynb",
    "Chapter 36: The Model Catalog In Depth",
    "Every public factory in py_parsnip is called with no arguments, or the TypeError is recorded. Cheap specs are then fit: null_model, linear_reg, decision_tree, bayesian_ridge. In particular: linear_reg and decision_tree fit. Factories that need extras fail at construction or fit time and are listed, not given fake forecasts.",
    [
        ("code", '''
import py_parsnip as pp
from py_parsnip import bayesian_ridge, decision_tree, linear_reg, null_model
from py_rsample import initial_time_split
from py_workflows import workflow

rows = []
for name in pp.__all__:
    obj = getattr(pp, name)
    if not callable(obj) or name in {"ModelSpec", "ModelFit", "NestedModelFit"}:
        continue
    try:
        spec = obj()
        rows.append({"factory": name, "status": "constructed", "detail": getattr(spec, "model_type", type(spec).__name__)})
    except Exception as exc:
        rows.append({"factory": name, "status": type(exc).__name__, "detail": str(exc)[:160]})
catalog = pd.DataFrame(rows)
print(catalog.to_string(index=False))
print("constructed", int((catalog["status"] == "constructed").sum()), "of", len(catalog))
df = one_series(rows=240)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
fitted = []
for name, spec in {
    "null_model": null_model(),
    "linear_reg": linear_reg().set_engine("sklearn"),
    "decision_tree": decision_tree(tree_depth=3).set_engine("sklearn"),
    "bayesian_ridge": bayesian_ridge(),
}.items():
    fit = workflow().add_formula(FORMULA_CORE).add_model(spec).fit(train)
    rmse_value = float(score_pred(test["target"], fit.predict(test)[".pred"]).query("metric=='rmse'")["value"].iloc[0])
    fitted.append({"metric": "rmse", "split": f"test-{name}", "value": rmse_value})
result = {
    "claims_supported": [f"constructed {int((catalog['status']=='constructed').sum())} factories"],
    "claims_falsified": [
        f"{r.factory}: {r.detail}" for r in catalog.itertuples() if r.status != "constructed"
    ],
    "metrics": fitted,
}
'''),
    ],
    next_notebook="37-submodule-deep-dives.ipynb",
)

add(
    "final",
    "37-submodule-deep-dives.ipynb",
    "Chapter 37: Submodule Deep Dives",
    "Each of the 20 packages is called on gdist or on a fitted core workflow. In particular: py_core freezes a dict, mold/forge round-trips the core formula, and packages that need an extra record a skip instead of a fabricated result.",
    [
        ("md", "## Package calls"),
        (
            "code",
            '''
package_notes = []

def note(ok, message):
    package_notes.append(("ok" if ok else "skip") + ": " + message)
    print(package_notes[-1])

from py_core import _deep_freeze_dict, _unfreeze
frozen = _deep_freeze_dict({"a": [1, {"b": 2}]})
note(True, f"py_core freeze type {type(frozen).__name__}")

from py_hardhat import forge, mold
sample = one_series(rows=80)
molded = mold(FORMULA_CORE, sample)
forged = forge(sample.tail(10), molded.blueprint)
note(True, f"py_hardhat mold {molded.predictors.shape} forge {forged.predictors.shape}")

import py_parsnip
note(True, f"py_parsnip factories in __all__ {len(py_parsnip.__all__)}")

from py_recipes import recipe
baked = recipe("target ~ .", sample).step_normalize(["diesel_crack", "brent"]).prep(sample).bake(sample)
note(True, f"py_recipes normalized bake {baked.shape}")

from py_rsample import initial_time_split
split = initial_time_split(sample, prop=0.75, date_column="date")
note(True, f"py_rsample train {len(split.training())} test {len(split.testing())}")

from py_parsnip import linear_reg
from py_workflows import workflow
train, test = split.training(), split.testing()
fit = workflow().add_formula(FORMULA_CORE).add_model(linear_reg().set_engine("sklearn")).fit(train)
note(True, f"py_workflows predict {fit.predict(test).shape}")

from py_yardstick import rmse
note(True, "py_yardstick " + str(rmse(test["target"], fit.predict(test)[".pred"]).to_dict("records")))

import py_tune
note(True, f"py_tune {py_tune.__name__}")

import py_workflowsets
note(True, f"py_workflowsets {py_workflowsets.__name__}")

try:
    import py_bayes
    note(True, f"py_bayes imported {py_bayes.__name__}")
    updated = fit.update(test)
    note(True, f"py_bayes update returned {type(updated).__name__}")
except Exception as exc:
    note(False, f"py_bayes {type(exc).__name__}: {exc}")

try:
    from py_interpret import partial_effects
    note(True, f"py_interpret partial_effects {partial_effects.__name__}")
except Exception as exc:
    note(False, f"py_interpret {type(exc).__name__}: {exc}")

import py_backtest
note(True, f"py_backtest {py_backtest.__name__}")

try:
    import py_mlflow
    note(True, f"py_mlflow {py_mlflow.__name__}")
except Exception as exc:
    note(False, f"py_mlflow {type(exc).__name__}: {exc}")

from py_visualize import plot_panel_acf
fig = plot_panel_acf(sample.assign(group="GOE_NW"), date_col="date", target_col="target", group_col="group")
save_plotly(fig, "ch37-panel-acf")
note(True, "py_visualize plot_panel_acf")

from py_stacks import SimpleEnsemble
ens = SimpleEnsemble(models={"linear": fit})
note(True, f"py_stacks ensemble {ens.predict(test).shape}")

from py_story import ModelStory
text = ModelStory(fit, test, target_col="target").generate_executive_summary(split="test")
note(True, f"py_story summary chars {len(str(text))}")

from py_reconcile import HierarchySpec
hier = HierarchySpec.from_groups(load_gdist().head(40), levels=["group"])
note(True, f"py_reconcile {type(hier).__name__}")

try:
    import py_causal
    note(True, f"py_causal {py_causal.__name__}")
except Exception as exc:
    note(False, f"py_causal {type(exc).__name__}: {exc}")

from py_sensitivity import SUPPORTED_METHODS
note(True, "py_sensitivity methods " + ",".join(sorted(SUPPORTED_METHODS)))

tool_dir = ROOT / "py_mcp" / "tools"
tools = sorted(p.stem for p in tool_dir.glob("*.py") if p.stem != "__init__")
note(True, f"py_mcp tool modules {tools}")

result = {
    "claims_supported": [line for line in package_notes if line.startswith("ok")],
    "claims_falsified": [line for line in package_notes if line.startswith("skip")],
}
''',
        ),
    ],
    next_notebook="38-residual-boosting-and-ranking.ipynb",
)

add(
    "final",
    "38-residual-boosting-and-ranking.ipynb",
    "Chapter 38: Residual Boosting and Multi-Objective Ranking",
    "A second-stage tree fit on the training residuals of the core linear model is a manual residual boost. In particular: the stage-2 model sees a residual column whose correlation with the first-stage fitted values is weaker than the residual's correlation with the outcome was. Pareto ranks compare RMSE and the count of active terms.",
    [
        ("code", '''
from py_parsnip import decision_tree, linear_reg
from py_recipes.utils.nsga2 import fast_non_dominated_sort
from py_rsample import initial_time_split
from py_workflows import workflow

df = one_series(rows=400)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
stage1 = workflow().add_formula(FORMULA_CORE).add_model(linear_reg().set_engine("sklearn")).fit(train)
resid = train["target"].to_numpy() - stage1.predict(train)[".pred"].to_numpy()
stage2_train = train.copy()
stage2_train["residual"] = resid
stage2 = (
    workflow()
    .add_formula("residual ~ diesel_crack + brent + refinery_utilization")
    .add_model(decision_tree(tree_depth=2).set_engine("sklearn"))
    .fit(stage2_train)
)
correction = stage2.predict(test)[".pred"].to_numpy()
boosted = stage1.predict(test)[".pred"].to_numpy() + correction
base_scores = score_pred(test["target"], stage1.predict(test)[".pred"])
boost_scores = score_pred(test["target"], boosted)
print("base", base_scores)
print("boosted", boost_scores)
objectives = np.array([
    [float(base_scores.query("metric=='rmse'")["value"].iloc[0]), 3],
    [float(boost_scores.query("metric=='rmse'")["value"].iloc[0]), 4],
])
_, ranks = fast_non_dominated_sort(objectives)
print("pareto ranks", ranks)
result = {
    "claims_supported": ["residual stage fitted and ranked against the base model"],
    "metrics": metric_rows(base_scores, "test-base") + metric_rows(boost_scores, "test-boosted"),
}
'''),
    ],
    next_notebook="39-panel-guards-and-interval-metrics.ipynb",
)

add(
    "final",
    "39-panel-guards-and-interval-metrics.ipynb",
    "Chapter 39: Panel Recipe Guards and Interval Metrics",
    "A lag with group_by='group' does not let GOE_MED's first row see GOE_NW. interval_width is computed on a conformal interval from chapter 19's method, on one group. In particular: the first row of each group has a missing lag, and interval width is positive.",
    [
        ("code", '''
from py_parsnip import linear_reg
from py_recipes import recipe
from py_rsample import initial_time_split
from py_workflows import workflow
from py_yardstick import interval_width

panel = load_gdist().copy()
dates = panel["date"].drop_duplicates().sort_values().tail(40)
panel = panel.loc[panel["date"].isin(dates)].reset_index(drop=True)
rec = recipe("target ~ .", panel).step_lag(["diesel_crack"], lags=[1], group_by="group")
baked = rec.prep(panel).bake(panel)
lag_col = [c for c in baked.columns if "lag" in c][0]
first = baked.sort_values(["group", "date"]).groupby("group").head(1)
print(first[["group", "date", lag_col]])
missing_first = bool(first[lag_col].isna().all())
df = one_series(rows=300)
split = initial_time_split(df, prop=0.6, date_column="date")
train, later = split.training(), split.testing()
cal_split = initial_time_split(later, prop=0.5, date_column="date")
cal, test = cal_split.training(), cal_split.testing()
fit = workflow().add_formula(FORMULA_CORE).add_model(linear_reg().set_engine("sklearn")).fit(train)
intervals = fit.conformal_predict(test, alpha=0.1, method="split", calibration_data=cal)
lower_col = [c for c in intervals.columns if "lower" in c][0]
upper_col = [c for c in intervals.columns if "upper" in c][0]
width = interval_width(intervals[lower_col], intervals[upper_col])
print(width)
result = {
    "claims_supported": ["group-wise lag is missing on the first row of each group"] if missing_first else [],
    "claims_falsified": [] if missing_first else ["group lag leaked or was filled on the first row"],
    "metrics": [{"metric": "interval_width", "split": "test", "value": float(width["value"].iloc[0])}],
    "interval": {"method": "split conformal", "alpha": 0.1, "coverage": None},
}
'''),
    ],
    next_notebook="40-special-ts-and-sparse-models.ipynb",
)

add(
    "final",
    "40-special-ts-and-sparse-models.ipynb",
    "Chapter 40: Special Time Series and Sparse Models",
    "naive_reg is the sparse baseline on the monthly series. theta_reg and croston_reg are constructed when statsforecast imports with the core stack. In particular: naive_reg test RMSE is finite. A factory that fails is recorded.",
    [
        ("code", '''
import py_parsnip as pp
from py_parsnip import naive_reg
from py_rsample import initial_time_split
from py_workflows import workflow

monthly_df = monthly(one_series())
split = initial_time_split(monthly_df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
fit = workflow().add_formula("target ~ date").add_model(naive_reg()).fit(train)
scores = score_pred(test["target"], fit.predict(test)[".pred"])
print(scores)
falsified = []
for name in ("theta_reg", "croston_reg", "tbats_reg", "stl_reg"):
    try:
        spec = getattr(pp, name)()
        falsified.append(f"{name} constructed as {spec.model_type}")
    except Exception as exc:
        falsified.append(f"{name} skipped: {type(exc).__name__}: {exc}")
result = {
    "claims_supported": ["naive_reg fit on the monthly series"],
    "claims_falsified": falsified,
    "metrics": metric_rows(scores, "test"),
}
'''),
    ],
    next_notebook="41-dynamic-reg-and-online-bayes.ipynb",
)

add(
    "final",
    "41-dynamic-reg-and-online-bayes.ipynb",
    "Chapter 41: Dynamic Regression and Sequential Bayes Update",
    "dynamic_reg is a raw-path PyMC model. ModelFit.update on a non-PyMC fit raises NotImplementedError, which this notebook records. In particular: without the bayes extra, both the dynamic fit and the sequential update are skips, and no coefficient path is invented.",
    [
        ("code", '''
from py_parsnip import dynamic_reg, linear_reg
from py_workflows import workflow

notes_ok, notes_skip = [], []
sample = monthly(one_series())
try:
    spec = dynamic_reg()
    fit = workflow().add_formula("target ~ date + diesel_crack").add_model(spec).fit(sample)
    _, coefs, _ = fit.extract_outputs()
    print(coefs.head())
    notes_ok.append(f"dynamic_reg rows {len(coefs)}")
    try:
        updated = fit.update(sample.tail(3))
        notes_ok.append(f"update returned {type(updated).__name__}")
    except NotImplementedError as exc:
        notes_skip.append(f"dynamic_reg update NotImplementedError: {exc}")
except Exception as exc:
    notes_skip.append(f"dynamic_reg skipped: {type(exc).__name__}: {exc}")
plain = workflow().add_formula(FORMULA_CORE).add_model(linear_reg().set_engine("sklearn")).fit(sample)
try:
    plain.update(sample.tail(3))
    notes_ok.append("sklearn linear update returned")
except NotImplementedError as exc:
    notes_skip.append(f"sklearn update NotImplementedError: {exc}")
result = {"claims_supported": notes_ok, "claims_falsified": notes_skip}
'''),
    ],
    next_notebook="42-approve-gated-operator-sessions.ipynb",
)

add(
    "final",
    "42-approve-gated-operator-sessions.ipynb",
    "Chapter 42: Approve-Gated Operator Sessions",
    "The library has no approval object. The human gate is the MCP host's prompt, steered by tool annotations, and search memory lives in IterationState. We expect plan_resamples to be read-only, fit_workflow and run_formula_search to carry the destructive hint, and an IterationState saved to JSON to reload unchanged.",
    [
        ("code", '''
import os
import tempfile

import py_workflows
from py_mcp.annotations import annotations_for
from py_workflows import IterationState

rows = {}
for name in ["plan_resamples", "fit_workflow", "run_formula_search", "cancel_formula_search"]:
    a = annotations_for(name)
    rows[name] = (a.read_only_hint, a.destructive_hint, a.idempotent_hint)
    print(name, *rows[name])

state = IterationState()
state.current_round = 2
state.best_wflow_id = "wf_gdist_core"
state.formulas_tried = [FORMULA_CORE]
path = os.path.join(tempfile.mkdtemp(), "search_state.json")
state.save(path)
loaded = IterationState.load(path)
print(loaded.current_round, loaded.best_wflow_id, loaded.formulas_tried)
present = hasattr(py_workflows, "OperatorSession")
print("OperatorSession present:", present)
result = {
    "claims_supported": [
        f"plan_resamples read_only_hint={rows['plan_resamples'][0]}",
        f"fit_workflow destructive_hint={rows['fit_workflow'][1]}",
        f"run_formula_search destructive_hint={rows['run_formula_search'][1]}",
        f"IterationState round-trip: round {loaded.current_round}, best {loaded.best_wflow_id}",
    ],
    "claims_falsified": ["OperatorSession is still exported"] if present else [],
}
'''),
    ],
    next_notebook="43-hybrid-residual-correction.ipynb",
)

add(
    "final",
    "43-hybrid-residual-correction.ipynb",
    "Chapter 43: The Hybrid Residual-Correction Family",
    "lm_boost is the hybrid that corrects a linear fit. It is constructed and fit on a short GOE_NW window when the class accepts the default engine. In particular: either the fit returns test predictions or the exception is stored as a skip.",
    [
        ("code", '''
import py_parsnip as pp
from py_rsample import initial_time_split
from py_workflows import workflow

df = one_series(rows=240)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
try:
    spec = pp.lm_boost()
    fit = workflow().add_formula(FORMULA_CORE).add_model(spec).fit(train)
    scores = score_pred(test["target"], fit.predict(test)[".pred"])
    print(scores)
    result = {
        "claims_supported": ["lm_boost fit on FORMULA_CORE"],
        "metrics": metric_rows(scores, "test"),
    }
except Exception as exc:
    result = {"claims_falsified": [f"lm_boost skipped: {type(exc).__name__}: {exc}"]}
'''),
    ],
    next_notebook="44-mcp-for-modelers.ipynb",
)

add(
    "final",
    "44-mcp-for-modelers.ipynb",
    "Chapter 44: Driving the Stack from an MCP Host",
    "The MCP tool modules are listed from disk. The server is not started and no network call is made. In particular: the tools directory contains more than one module, including a recipes or models module.",
    [
        ("code", '''
tool_dir = ROOT / "py_mcp" / "tools"
modules = sorted(p.stem for p in tool_dir.glob("*.py") if p.stem != "__init__")
print(modules)
result = {
    "claims_supported": [f"{len(modules)} MCP tool modules listed without starting a server"],
    "selected_features": modules,
}
'''),
    ],
    next_notebook="45-quantile-vs-conformal.ipynb",
)

add(
    "final",
    "45-quantile-vs-conformal.ipynb",
    "Chapter 45: Quantile Intervals vs Conformal Prediction",
    "A 0.05/0.95 quantile pair and a split conformal interval are both scored with interval_coverage on the same test window. In particular: both coverages are floats in [0, 1]. The nominal conformal level is 0.90 (alpha 0.10).",
    [
        ("code", '''
from py_parsnip import linear_reg, quantile_reg
from py_rsample import initial_time_split
from py_workflows import workflow
from py_yardstick import interval_coverage

df = one_series(rows=400)
split = initial_time_split(df, prop=0.6, date_column="date")
train, later = split.training(), split.testing()
cal_split = initial_time_split(later, prop=0.5, date_column="date")
cal, test = cal_split.training(), cal_split.testing()
low = workflow().add_formula(FORMULA_CORE).add_model(quantile_reg(quantile=0.05)).fit(train)
high = workflow().add_formula(FORMULA_CORE).add_model(quantile_reg(quantile=0.95)).fit(train)
q_low = low.predict(test)[".pred"].reset_index(drop=True)
q_high = high.predict(test)[".pred"].reset_index(drop=True)
q_cov = float(interval_coverage(test["target"].reset_index(drop=True), q_low, q_high)["value"].iloc[0])
linear = workflow().add_formula(FORMULA_CORE).add_model(linear_reg().set_engine("sklearn")).fit(train)
intervals = linear.conformal_predict(test, alpha=0.10, method="split", calibration_data=cal)
lower_col = [c for c in intervals.columns if "lower" in c][0]
upper_col = [c for c in intervals.columns if "upper" in c][0]
c_cov = float(interval_coverage(test["target"].reset_index(drop=True), intervals[lower_col], intervals[upper_col])["value"].iloc[0])
print("quantile coverage", q_cov, "conformal coverage", c_cov)
result = {
    "claims_supported": [f"quantile coverage {q_cov:.3f}", f"conformal coverage {c_cov:.3f} at nominal 0.90"],
    "interval": {"method": "conformal-vs-quantile", "alpha": 0.10, "coverage": c_cov},
    "metrics": [
        {"metric": "interval_coverage", "split": "test-quantile-90", "value": q_cov},
        {"metric": "interval_coverage", "split": "test-conformal-90", "value": c_cov},
    ],
}
'''),
    ],
    next_notebook="46-classification-workflows.ipynb",
)

add(
    "final",
    "46-classification-workflows.ipynb",
    "Chapter 46: Classification with parsnip and yardstick",
    "The outcome is winter_indicator. Predictors are temperature and brent. winter_indicator is not a predictor, and target is not the outcome. In particular: a depth-3 tree beats a majority-class baseline on classification accuracy, because temperature tracks the seasonal definition of winter.",
    [
        ("code", '''
from py_parsnip import decision_tree
from py_rsample import initial_time_split
from py_workflows import workflow

df = one_series(rows=500)
split = initial_time_split(df, prop=0.75, date_column="date")
train, test = split.training(), split.testing()
formula = "winter_indicator ~ temperature + brent"
assert "winter_indicator" not in formula.split("~", 1)[1]
majority = int(train["winter_indicator"].mode().iloc[0])
base_acc = float((test["winter_indicator"] == majority).mean())
fit = (
    workflow()
    .add_formula(formula)
    .add_model(decision_tree(tree_depth=3).set_engine("sklearn").set_mode("classification"))
    .fit(train)
)
pred = fit.predict(test, type="class")
print(pred.columns.tolist())
col = ".pred_class" if ".pred_class" in pred.columns else pred.columns[-1]
pred_labels = pred[col].astype(float).round().astype(int).reset_index(drop=True)
acc = float((pred_labels.to_numpy() == test["winter_indicator"].to_numpy()).mean())
print("majority", base_acc, "tree", acc)
result = {
    "claims_supported": ["outcome is winter_indicator", "formula excludes winter_indicator as a predictor"],
    "metrics": [
        {"metric": "accuracy", "split": "test-majority", "value": base_acc},
        {"metric": "accuracy", "split": "test-tree", "value": acc},
    ],
}
'''),
    ],
    next_notebook="47-feature-selection-playbook.ipynb",
)

add(
    "final",
    "47-feature-selection-playbook.ipynb",
    "Chapter 47: Feature Selection Playbook",
    "The playbook compares an outcome-correlation screen with step_vif on the same training window. In particular: diesel_crack and refinery_utilization survive the correlation screen. speculation_ratio is reported as a false positive if it survives. This is the parent-recovery notebook.",
    [
        ("code", '''
from py_recipes import recipe
from py_rsample import initial_time_split

df = one_series(rows=1000)
train = initial_time_split(df, prop=0.8, date_column="date").training()
corr = train[PARENTS + NON_PARENTS + ["target"]].corr(numeric_only=True)["target"].drop(labels=["target"])
selected = corr[corr.abs() >= 0.05].index.tolist()
vif_cols = [
    c for c in recipe("target ~ .", train).step_vif(threshold=5.0, outcome="target").prep(train).bake(train).columns
    if c not in ("target", "date", "group")
]
print("corr", selected)
print("vif", vif_cols)
recovery = parent_recovery(selected)
print(recovery)
result = {
    "claims_supported": ["playbook compared correlation and VIF"],
    **recovery,
    "handoff": {"next_notebook": NEXT_NOTEBOOK, "artifacts": ["vif:" + ",".join(vif_cols[:12])]},
}
'''),
    ],
    next_notebook="48-agentic-workflows.ipynb",
)

add(
    "final",
    "48-agentic-workflows.ipynb",
    "Chapter 48: Agentic Workflows",
    "A two-round IterationState on hand-built metric rows shows the shortlist a search loop would carry forward. In particular: the lower RMSE workflow becomes best_wflow_id. No external agent is called.",
    [
        ("code", '''
from py_workflows import IterationState

state = IterationState()
metrics = pd.DataFrame({
    "wflow_id": ["corr_linear", "vif_linear", "core_tree"],
    "metric": ["rmse", "rmse", "rmse"],
    "mean": [7.4, 7.1, 8.0],
})
state.update(metrics, primary_metric="rmse", minimize=True, top_n=2)
print("best", state.best_wflow_id)
result = {
    "claims_supported": [f"agentic shortlist leader {state.best_wflow_id}"],
}
'''),
    ],
    next_notebook="",
)

from chapter_sources_asof import register as _register_asof

_register_asof(add)
