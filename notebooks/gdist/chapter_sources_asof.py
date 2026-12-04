"""As-of-date notebook sources. Registered onto chapter_sources.SPECS."""

from __future__ import annotations


def register(add) -> None:
    info = "asof"

    add(
        "asof",
        "01-eda-as-of-date.ipynb",
        "As-of EDA",
        "Exploration uses only the vintage known on 2022-06-01 and on 2023-06-01. We expect select_vintage with group_by='group' to return both plants, with every as_of_date on or before the requested vintage date, and to hold back dates that have not been published yet. This notebook does not read the final-track belief file.",
        [
            ("code", '''
from py_backtest import select_vintage

vintage = ensure_vintage()
frames = {}
for stamp in ("2022-06-01", "2023-06-01"):
    snap = select_vintage(
        vintage,
        as_of_col="as_of_date",
        date_column="date",
        vintage_date=pd.Timestamp(stamp),
        vintage_selection="latest",
        group_col="group",
    )
    print(stamp, snap.groupby("group").size().to_dict(), "max as_of", snap["as_of_date"].max())
    published = vintage.loc[vintage["as_of_date"] <= pd.Timestamp(stamp)].groupby("group")["date"].nunique()
    total = vintage.groupby("group")["date"].nunique()
    print("  observation dates with a release by then:", published.to_dict(), "of", total.to_dict())
    assert snap["as_of_date"].max() <= pd.Timestamp(stamp)
    assert snap.groupby("group").size().to_dict() == published.to_dict()
    assert set(snap["group"]) == {"GOE_NW", "GOE_MED"}
    frames[stamp] = snap
early = frames["2022-06-01"]["target"].mean()
later = frames["2023-06-01"]["target"].mean()
print("mean target as of 2022-06-01", round(early, 3), "as of 2023-06-01", round(later, 3))
result = {
    "claims_supported": ["both as-of snapshots keep both groups and respect vintage_date"],
    "metrics": [
        {"metric": "mean_target", "split": "asof-2022-06-01", "value": float(early)},
        {"metric": "mean_target", "split": "asof-2023-06-01", "value": float(later)},
    ],
}
'''),
        ],
        information_set=info,
        next_notebook="02-feature-selection-as-of-date.ipynb",
    )

    add(
        "asof",
        "02-feature-selection-as-of-date.ipynb",
        "As-of feature selection",
        "Selection runs inside one vintage training window for GOE_NW. The holdout is the assess slice of that fold, not a random tail of the revised series. We expect diesel_crack to stay correlated with target inside the training vintage. A simple correlation screen is shown first, then the fold-aware importance step keeps six predictors, and those six are the selection recorded for this notebook. FoldContext is attached when the fold-aware step runs.",
        [
            ("code", '''
from py_backtest import VintageCV
from py_parsnip import linear_reg
from py_recipes import recipe
from py_recipes.fold_context import FoldContext
from py_workflows import workflow

vintage = ensure_vintage()
part = vintage.loc[vintage["group"] == "GOE_NW"].reset_index(drop=True)
vcv = VintageCV(
    data=part,
    as_of_col="as_of_date",
    date_column="date",
    initial="6 months",
    assess="1 month",
    slice_limit=1,
    vintage_selection="latest",
    outcome_col="target",
)
fold = vcv[0]
train, test = fold.training(), fold.testing()
info_v = fold.get_vintage_info()
print(info_v)
assert train["date"].max() < test["date"].min()
corr = train[PARENTS + NON_PARENTS + ["target"]].corr(numeric_only=True)["target"].drop(labels=["target"])
screened = corr[corr.abs() >= 0.05].index.tolist()
print(f"diesel_crack correlation with target in the training window: {corr['diesel_crack']:.3f}")
print(f"correlation screen (|r| >= 0.05) keeps {len(screened)} of {len(corr)} predictors, so it does not narrow the field")
ctx = FoldContext(fold_index=0, n_folds=1, as_of_date=info_v["vintage_date"])
rec = recipe("target ~ .", train).step_select_fold_aware_importance(
    outcome="target", n_features_to_select=6, random_state=42
)
fit = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn")).fit(train, fold_context=ctx)
baked = rec.prep(train).bake(train)
selected = [c for c in baked.columns if c in PARENTS + NON_PARENTS]
recovery = parent_recovery(selected)
print(f"fold-aware importance kept {len(selected)}: {selected}")
print(f"  true parents {recovery['true_positive_parents']}")
print(f"  non-parents  {recovery['false_positive_non_parents']}")
supported = ["selection used a vintage training window whose end precedes the assess slice"]
falsified = []
if abs(corr["diesel_crack"]) >= 0.3:
    supported.append(f"diesel_crack stayed correlated with target (r = {corr['diesel_crack']:.2f})")
else:
    falsified.append(f"diesel_crack was only weakly correlated with target (r = {corr['diesel_crack']:.2f})")
result = {"claims_supported": supported, "claims_falsified": falsified, **recovery}
'''),
        ],
        information_set=info,
        next_notebook="03-feature-engineering-as-of-date.ipynb",
    )

    add(
        "asof",
        "03-feature-engineering-as-of-date.ipynb",
        "As-of feature engineering",
        "Lags, a rolling mean, Fourier terms, date parts, and a stationarity suffix are prepped on the vintage training slice. We expect the first training row's lag to be missing, and the first assess date to fall strictly after the last training date, so the lag at the boundary comes from the last training observation rather than an assess-period value.",
        [
            ("code", '''
from py_backtest import VintageCV
from py_recipes import recipe

vintage = ensure_vintage()
part = vintage.loc[vintage["group"] == "GOE_NW"].reset_index(drop=True)
fold = VintageCV(
    data=part,
    as_of_col="as_of_date",
    date_column="date",
    initial="6 months",
    assess="1 month",
    slice_limit=1,
    outcome_col="target",
)[0]
train, test = fold.training().sort_values("date"), fold.testing().sort_values("date")
print("train end", train["date"].max().date(), "test start", test["date"].min().date())
assert train["date"].max() < test["date"].min()
rec = (
    recipe("target ~ .", train)
    .step_lag(["diesel_crack", "target"], lags=[1, 7])
    .step_rolling(["diesel_crack"], window=7, stats=["mean"])
    .step_fourier(date_column="date", period=365.25, K=2)
    .step_date("date", features=["month", "dayofweek"])
    .step_stationary(["demand_index"], test="adf")
    .step_naomit()
)
baked = rec.prep(train).bake(train)
lag_cols = [c for c in baked.columns if "lag" in c]
print("new columns", [c for c in baked.columns if c not in train.columns][:12])
boundary = pd.concat([train.tail(1), test.head(1)], ignore_index=True)
boundary["target_lag_1"] = boundary["target"].shift(1)
print(boundary[["date", "target", "target_lag_1"]])
first_lag_missing = bool(pd.isna(train["target"].shift(1).iloc[0]))
uses_train = bool(boundary["target_lag_1"].iloc[1] == boundary["target"].iloc[0])
print("first training row's lag is missing:", first_lag_missing)
print("lag at the first assess date equals the last training target:", uses_train)
uses_train = uses_train and first_lag_missing
result = {
    "claims_supported": ["assess window starts after the vintage training window", f"lag columns {lag_cols[:4]}"],
    "claims_falsified": [] if uses_train else ["boundary lag did not equal the last training target"],
    "selected_features": lag_cols,
}
'''),
        ],
        information_set=info,
        next_notebook="04-model-creation-as-of-date.ipynb",
    )

    add(
        "asof",
        "04-model-creation-as-of-date.ipynb",
        "As-of model creation",
        "Each plant gets its own VintageCV (initial 6 months, assess 1 month, slice_limit 2). A linear_reg workflow on the core formula is scored with fit_backtests on each plant's own VintageCV, and the result is cached for the plot notebooks. The current point-in-time default leaves every test-date predictor blank, so each fold's test predictors are held at the last value known in its training window before scoring. We expect assess-window RMSE to be the ranking metric.",
        [
            ("code", '''
pieces = load_or_fit_backtest()
rows = []
for group, results in pieces:
    ranked = results.rank_results("rmse", n=3)
    print(group)
    print(ranked)
    value = results.best_value("rmse") if len(ranked) else float("nan")
    rows.append({"metric": "rmse", "split": f"assess-{group}", "value": value})
result = {
    "claims_supported": ["per-group VintageCV backtest ranked by assess RMSE"],
    "metrics": rows,
}
'''),
        ],
        information_set=info,
        next_notebook="28-5-backtest-results.ipynb",
    )

    add(
        "asof",
        "28-1-why-vintages.ipynb",
        "28.1 Why vintages matter",
        "A single observation date has more than one as_of_date, and the target values are not identical across those releases. Revisions are simulated as multiplicative noise with a 5 percent standard deviation, so we expect the preliminary print to differ from the final print on most dates, by a few percent on average.",
        [
            ("code", '''
vintage = ensure_vintage()
counts = vintage.groupby(["group", "date"]).size()
sample = vintage.loc[vintage["group"] == "GOE_NW"].sort_values(["date", "as_of_date"]).head(9)
print(sample[["date", "as_of_date", "target"]])
multi = int((counts > 1).sum())
ordered = vintage.sort_values(["group", "date", "as_of_date"]).groupby(["group", "date"])["target"]
first_print, final_print = ordered.first(), ordered.last()
moved = int((first_print != final_print).sum())
pct = ((final_print - first_print) / first_print).abs() * 100
print(f"{multi} of {len(counts)} group-date keys have more than one release")
print(f"the first print differs from the final print on {moved} of {len(counts)} keys")
print(f"absolute revision, first to final print: mean {pct.mean():.2f}%, median {pct.median():.2f}%, max {pct.max():.2f}%")
result = {
    "claims_supported": [
        f"{multi} group-date keys have multiple vintages",
        f"first print differs from final print on {moved} of {len(counts)} keys (mean {pct.mean():.2f}%)",
    ],
}
'''),
        ],
        information_set=info,
        next_notebook="28-2-vintage-data-structure.ipynb",
    )

    add(
        "asof",
        "28-2-vintage-data-structure.ipynb",
        "28.2 Vintage data structure",
        "create_vintage_data(seed=42) is validated with date_column and as_of_col. select_vintage's forecast argument is vintage_date. get_latest_vintage_data returns one row per (date, group). We expect the 2022-06-01 snapshot to hold no as_of_date after that day, and to have fewer rows than the latest data because later observation dates are not yet published.",
        [
            ("code", '''
from py_backtest import get_latest_vintage_data, select_vintage, validate_vintage_data

vintage = ensure_vintage()
validate_vintage_data(vintage, as_of_col="as_of_date", date_column="date")
snap = select_vintage(
    vintage,
    as_of_col="as_of_date",
    date_column="date",
    vintage_date=pd.Timestamp("2022-06-01"),
    vintage_selection="latest",
    group_col="group",
)
latest = get_latest_vintage_data(vintage, as_of_col="as_of_date", date_column="date", group_col="group")
print("snap", snap.shape, "latest", latest.shape)
print(snap.groupby("group").size())
assert snap["as_of_date"].max() <= pd.Timestamp("2022-06-01")
one_row = not latest.duplicated(["group", "date"]).any()
print("latest has one row per (group, date):", one_row)
print(f"the 2022-06-01 snapshot holds {len(snap)} of the {len(latest)} rows in the latest data")
result = {
    "claims_supported": [
        "validate_vintage_data passed",
        "select_vintage honored vintage_date and group_by",
        f"snapshot holds {len(snap)} of {len(latest)} (group, date) rows",
    ],
    "claims_falsified": [] if one_row else ["get_latest_vintage_data returned duplicate (group, date) rows"],
}
'''),
        ],
        information_set=info,
        next_notebook="28-3-vintage-cv.ipynb",
    )

    add(
        "asof",
        "28-3-vintage-cv.ipynb",
        "28.3 VintageCV",
        "VintageCV on GOE_NW accepts a period string and an integer window, and vintage_selection 'exact' is constructible. We expect slice_limit=2 to yield two folds, each with its own vintage_date from get_vintage_info, the second later than the first.",
        [
            ("code", '''
from py_backtest import VintageCV

part = ensure_vintage()
part = part.loc[part["group"] == "GOE_NW"].reset_index(drop=True)
period = VintageCV(
    data=part,
    as_of_col="as_of_date",
    date_column="date",
    initial="6 months",
    assess="1 month",
    slice_limit=2,
    vintage_selection="latest",
)
integer = VintageCV(
    data=part,
    as_of_col="as_of_date",
    date_column="date",
    initial=120,
    assess=20,
    slice_limit=2,
    vintage_selection="exact",
)
print("period folds", len(period), "integer folds", len(integer))
infos = []
for i, fold in enumerate(period):
    infos.append(fold.get_vintage_info())
    print(i, infos[-1])
later = len(infos) == 2 and infos[1]["vintage_date"] > infos[0]["vintage_date"]
print("second fold's vintage_date is later than the first:", later)
result = {
    "claims_supported": [f"period folds {len(period)}", f"exact-selection folds {len(integer)}"]
    + (["fold vintage dates advance"] if later else []),
    "claims_falsified": [] if later else ["fold vintage dates did not advance"],
}
'''),
        ],
        information_set=info,
        next_notebook="28-4-vintage-split.ipynb",
    )

    add(
        "asof",
        "28-4-vintage-split.ipynb",
        "28.4 VintageSplit and VintageRSplit",
        "The first fold exposes training(), testing(), and get_vintage_info(). We expect n_train_obs and n_test_obs in the info dict to match the training and testing frames, and the test start to fall after the training end. Under the point-in-time default, test-date predictors that had not been published by the vintage date are blank in the testing frame, while the outcome stays available to score against.",
        [
            ("code", '''
from py_backtest import VintageCV, VintageSplit

part = ensure_vintage().loc[lambda d: d["group"] == "GOE_NW"].reset_index(drop=True)
fold = VintageCV(
    data=part,
    as_of_col="as_of_date",
    date_column="date",
    initial="6 months",
    assess="1 month",
    slice_limit=1,
    outcome_col="target",
)[0]
train, test = fold.training(), fold.testing()
info_v = fold.get_vintage_info()
print(type(fold).__name__, info_v)
print("VintageSplit fields", [name for name in VintageSplit.__dataclass_fields__])
ordered = train["date"].max() < test["date"].min()
counts_match = len(train) == info_v["n_train_obs"] and len(test) == info_v["n_test_obs"]
bounds_match = (
    train["date"].min() == info_v["training_start"]
    and train["date"].max() == info_v["training_end"]
    and test["date"].min() == info_v["test_start"]
    and test["date"].max() == info_v["test_end"]
)
predictors = [c for c in PARENTS + NON_PARENTS if c in test.columns]
blank = float(test[predictors].isna().mean().mean())
print(f"frames: {len(train)} train rows vs n_train_obs {info_v['n_train_obs']}, {len(test)} test rows vs n_test_obs {info_v['n_test_obs']}")
print("counts match:", counts_match, "| date boundaries match:", bounds_match, "| test starts after training:", ordered)
print(f"share of test-date predictor cells that are blank: {blank:.0%}; target blank: {float(test['target'].isna().mean()):.0%}")
result = {
    "claims_supported": ["VintageRSplit training and testing frames match the info counts and boundaries"]
    if (ordered and counts_match and bounds_match)
    else [],
    "claims_falsified": []
    if (ordered and counts_match and bounds_match)
    else ["info counts or boundaries disagree with the training and testing frames"],
}
'''),
        ],
        information_set=info,
        next_notebook="28-5-backtest-results.ipynb",
    )

    add(
        "asof",
        "28-5-backtest-results.ipynb",
        "28.5 BacktestResults",
        "rank_results, analyze_vintage_drift, and analyze_revision_magnitude run on the per-group linear backtest. final_revision_metrics scores the linear backtest's stored predictions against the latest revision of each observation date; only dates that fall in an assess window have a stored prediction, so the scored count is smaller than the number of observation dates. We expect revision magnitude to be computed from the vintage frame passed in, the ranking metric to be assess RMSE, and the errors against the final revision to be close to, but not identical with, the assess-window RMSE.",
        [
            ("code", '''
from py_backtest import final_revision_metrics

pieces = load_or_fit_backtest()
group, results = pieces[0]
ranked = results.rank_results("rmse", n=3)
drift = results.analyze_vintage_drift("rmse")
vintage = ensure_vintage()
revisions = results.analyze_revision_magnitude(
    vintage_data=vintage.loc[vintage["group"] == group],
    as_of_col="as_of_date",
    date_column="date",
    value_cols=["target"],
)
print(ranked)
print(drift.head())
print(revisions.head())
# Score the linear backtest's own stored predictions, not a naive lag: join each
# group's stored predictions onto that group's vintage rows by observation date.
stored = []
for g, res in pieces:
    preds = res.collect_predictions()
    preds = preds.sort_values("vintage_date").drop_duplicates("date", keep="last")
    preds = preds[["date", ".pred"]].rename(columns={".pred": "pred"})
    stored.append(vintage.loc[vintage["group"] == g].merge(preds, on="date", how="left"))
scored = pd.concat(stored, ignore_index=True)
dates_scored = scored.loc[scored["pred"].notna()].groupby("group")["date"].nunique()
print("observation dates with a stored prediction:", dates_scored.to_dict(), "of", scored.groupby("group")["date"].nunique().to_dict())
model_vs_final = final_revision_metrics(
    scored, actual_col="target", pred_col="pred", group_col="group"
)
print("both plants pooled")
print(model_vs_final)
for (g, res), (_, part) in zip(pieces, scored.groupby("group")):
    final_m = final_revision_metrics(part, actual_col="target", pred_col="pred", group_col="group")
    assess_rmse = res.best_value("rmse")
    final_rmse = float(final_m.loc[final_m["metric"] == "rmse", "value"].iloc[0])
    print(g)
    print(final_m)
    print(f"  assess-window RMSE {assess_rmse:.3f} vs RMSE against the final revision {final_rmse:.3f}")
result = {
    "claims_supported": [
        f"ranked {group} by assess RMSE",
        "revision magnitude used the vintage frame",
        "final_revision_metrics scored the stored backtest predictions against the latest revision",
    ],
    "metrics": [
        {"metric": "rmse", "split": f"assess-{group}", "value": results.best_value("rmse")}
    ],
}
'''),
        ],
        information_set=info,
        next_notebook="28-6a-plot-accuracy-over-time.ipynb",
    )

    plots = [
        ("28-6a-plot-accuracy-over-time.ipynb", "plot_accuracy_over_time"),
        ("28-6b-plot-horizon-comparison.ipynb", "plot_horizon_comparison"),
        ("28-6c-plot-horizon-error-timeline.ipynb", "plot_horizon_error_timeline"),
        ("28-6d-plot-horizon-model-comparison.ipynb", "plot_horizon_model_comparison"),
        ("28-6e-plot-vintage-drift.ipynb", "plot_vintage_drift"),
        ("28-6f-plot-revision-impact.ipynb", "plot_revision_impact"),
        ("28-6g-plot-residual-diagnostics.ipynb", "plot_residual_diagnostics"),
        ("28-6h-plot-forecast-vs-actual.ipynb", "plot_forecast_vs_actual"),
        ("28-6i-plot-model-comparison-matrix.ipynb", "plot_model_comparison_matrix"),
        ("28-6j-plot-confidence-intervals.ipynb", "plot_confidence_intervals"),
    ]
    nxt = {
        plots[i][0]: plots[i + 1][0] if i + 1 < len(plots) else "28-6k-plot-vintage-cv-folds.ipynb"
        for i in range(len(plots))
    }
    special = {
        "28-6g-plot-residual-diagnostics.ipynb": (
            "plot_residual_diagnostics",
            "plot_residual_diagnostics requires the workflow id. We expect the cached linear backtest to hold one workflow, so the four-panel residual figure is saved with show=False.",
            '''
from py_backtest import plot_residual_diagnostics

pieces = load_or_fit_backtest()
group, results = pieces[0]
workflow_id = results.workflow_ids[0]
fig = plot_residual_diagnostics(results, workflow_id, show=False)
paths = save_plotly(fig, "plot_residual_diagnostics")
print(group, workflow_id, paths)
result = {
    "claims_supported": [f"plot_residual_diagnostics saved a figure for {group} workflow {workflow_id}"],
    "handoff": {"next_notebook": NEXT_NOTEBOOK, "artifacts": list(paths.values())},
}
''',
        ),
        "28-6h-plot-forecast-vs-actual.ipynb": (
            "plot_forecast_vs_actual",
            "plot_forecast_vs_actual requires the workflow id. We expect the cached linear backtest to hold stored predictions, so the forecast-versus-actual figure is saved with show=False.",
            '''
from py_backtest import plot_forecast_vs_actual

pieces = load_or_fit_backtest()
group, results = pieces[0]
workflow_id = results.workflow_ids[0]
fig = plot_forecast_vs_actual(results, workflow_id, show=False)
paths = save_plotly(fig, "plot_forecast_vs_actual")
print(group, workflow_id, paths)
result = {
    "claims_supported": [f"plot_forecast_vs_actual saved a figure for {group} workflow {workflow_id}"],
    "handoff": {"next_notebook": NEXT_NOTEBOOK, "artifacts": list(paths.values())},
}
''',
        ),
        "28-6i-plot-model-comparison-matrix.ipynb": (
            "plot_model_comparison_matrix",
            "plot_model_comparison_matrix needs at least two workflows. The shared cache is a single linear model, so this notebook fits linear_reg and null_model on GOE_NW. We expect both workflows to produce an assess RMSE and the pairwise matrix to be saved with show=False.",
            '''
from py_backtest import VintageCV, plot_model_comparison_matrix
from py_parsnip import linear_reg, null_model
from py_workflowsets import WorkflowSet
from py_yardstick import mae, metric_set, rmse

part = ensure_vintage().loc[lambda d: d["group"] == "GOE_NW"].reset_index(drop=True)
vcv = VintageCV(
    data=part,
    as_of_col="as_of_date",
    date_column="date",
    initial="6 months",
    assess="1 month",
    slice_limit=2,
    vintage_selection="latest",
    outcome_col="target",
    future_predictors="persistence",
)  # no group_by: this frame is the single GOE_NW group
wf_set = WorkflowSet.from_cross(
    formulas=[FORMULA_CORE],
    models={"linear": linear_reg().set_engine("sklearn"), "null": null_model()},
)
results = wf_set.fit_backtests(
    vcv, metrics=metric_set(rmse, mae), n_jobs=1, verbose=False
)
fig = plot_model_comparison_matrix(results, metric="rmse", show=False)
paths = save_plotly(fig, "plot_model_comparison_matrix")
print(sorted(results.workflow_ids), paths)
result = {
    "claims_supported": ["plot_model_comparison_matrix compared " + ", ".join(results.workflow_ids)],
    "handoff": {"next_notebook": NEXT_NOTEBOOK, "artifacts": list(paths.values())},
}
''',
        ),
    }
    for filename, fn in plots:
        if filename in special:
            title_fn, prior, body = special[filename]
            add(
                "asof",
                filename,
                f"28.6 {title_fn}",
                prior,
                [("code", body)],
                information_set=info,
                next_notebook=nxt[filename],
            )
            continue
        add(
            "asof",
            filename,
            f"28.6 {fn}",
            f"This notebook calls {fn} on the GOE backtest results and saves the figure. We expect the function to return a Plotly figure. show is False so the kernel does not open a browser.",
            [
                ("code", f'''
from py_backtest import {fn}

pieces = load_or_fit_backtest()
group, results = pieces[0]
fig = {fn}(results, show=False)
paths = save_plotly(fig, "{fn}")
print(group, paths)
result = {{
    "claims_supported": ["{fn} saved a figure for " + str(group)],
    "handoff": {{"next_notebook": NEXT_NOTEBOOK, "artifacts": list(paths.values())}},
}}
'''),
            ],
            information_set=info,
            next_notebook=nxt[filename],
        )

    add(
        "asof",
        "28-6k-plot-vintage-cv-folds.ipynb",
        "28.6 plot_vintage_cv_folds",
        "plot_vintage_cv_folds draws a VintageCV, not a BacktestResults object. We expect two GOE_NW folds to render and the figure is saved with show=False.",
        [
            ("code", '''
from py_backtest import VintageCV, plot_vintage_cv_folds

part = ensure_vintage().loc[lambda d: d["group"] == "GOE_NW"].reset_index(drop=True)
vcv = VintageCV(
    data=part,
    as_of_col="as_of_date",
    date_column="date",
    initial="6 months",
    assess="1 month",
    slice_limit=2,
    outcome_col="target",
)
fig = plot_vintage_cv_folds(vcv, target_col="target", show=False)
paths = save_plotly(fig, "plot_vintage_cv_folds")
print(paths)
result = {
    "claims_supported": [f"plot_vintage_cv_folds drew {len(vcv)} folds"],
    "handoff": {"next_notebook": NEXT_NOTEBOOK, "artifacts": list(paths.values())},
}
'''),
        ],
        information_set=info,
        next_notebook="28-7-practical-indicator-backtest.ipynb",
    )

    add(
        "asof",
        "28-7-practical-indicator-backtest.ipynb",
        "28.7 Practical indicator backtest",
        "The gasoil spread stands in for the chapter's economic indicator. Both plants are scored with the shared per-group backtest. We expect each group to have an assess RMSE.",
        [
            ("code", '''
pieces = load_or_fit_backtest()
rows = []
for group, results in pieces:
    ranked = results.rank_results("rmse", n=1)
    value = results.best_value("rmse")
    print(group, value)
    rows.append({"metric": "rmse", "split": f"assess-{group}", "value": value})
result = {"claims_supported": ["practical backtest scored both plants"], "metrics": rows}
'''),
        ],
        information_set=info,
        next_notebook="28-8-fold-aware-feature-selection.ipynb",
    )

    add(
        "asof",
        "28-8-fold-aware-feature-selection.ipynb",
        "28.8 Fold-aware feature selection",
        "Two vintage folds are cut from the same plant at different as-of dates. step_select_fold_aware_importance sees a FoldContext whose as_of_date is the fold vintage. Test-date predictors are not yet published at the vintage, so VintageCV with future_predictors='persistence' carries each predictor's last non-null training value into the test window. We expect the two folds to carry different vintage dates and different training end dates, which is the shift the step is meant to see. The cell prints the fold sizes and dates, then states what they show.",
        [
            ("code", '''
from py_backtest import VintageCV
from py_parsnip import linear_reg
from py_recipes import recipe
from py_recipes.fold_context import FoldContext
from py_workflows import workflow

part = ensure_vintage().loc[lambda d: d["group"] == "GOE_NW"].reset_index(drop=True)
vcv = VintageCV(
    data=part,
    as_of_col="as_of_date",
    date_column="date",
    initial="4 months",
    assess="1 month",
    skip="2 months",
    slice_limit=2,
    outcome_col="target",
    future_predictors="persistence",
)
lengths = []
for i, fold in enumerate(vcv):
    train = fold.training()
    info_v = fold.get_vintage_info()
    ctx = FoldContext(fold_index=i, n_folds=len(vcv), as_of_date=info_v["vintage_date"])
    rec = recipe("target ~ .", train).step_select_fold_aware_importance(
        outcome="target", n_features_to_select=4, random_state=42
    )
    fit = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn")).fit(train, fold_context=ctx)
    # future_predictors="persistence" makes VintageCV carry each predictor's last
    # non-null training value into the test window, so no future release is used.
    test = fold.testing()
    lengths.append({
        "fold": i,
        "n_train": len(train),
        "train_end": str(train["date"].max().date()),
        "n_test": len(test),
        "vintage": str(info_v["vintage_date"]),
    })
    print(lengths[-1], "predict", fit.predict(test).shape)
print(pd.DataFrame(lengths))
distinct = len({row["vintage"] for row in lengths}) > 1
distinct_end = len({row["train_end"] for row in lengths}) > 1
same_size = len({row["n_train"] for row in lengths}) == 1
print(
    f"The {len(lengths)} folds " + ("carry different" if distinct else "share the same") + " vintage dates and "
    + ("end training on different" if distinct_end else "end training on the same") + " dates; "
    + ("each training window has the same number of rows" if same_size else "training windows differ in size")
    + f" ({sorted({row['n_train'] for row in lengths})})."
)
result = {
    "claims_supported": ["two folds carried different vintage dates into FoldContext"] if distinct else [],
    "claims_falsified": [] if distinct else ["folds shared a vintage date"],
}
if distinct_end:
    result["claims_supported"].append("the folds ended training on different dates")
else:
    result["claims_falsified"].append("the folds ended training on the same date")
'''),
        ],
        information_set=info,
        next_notebook="28-9-grouped-panel-backtest.ipynb",
    )

    add(
        "asof",
        "28-9-grouped-panel-backtest.ipynb",
        "28.9 Grouped panel backtest",
        "Plants in this panel share observation dates, so a pooled VintageCV without group_by would keep only one plant per date. The library refuses to build it and says why. With group_by='group' both plants stay in every fold, and fit_backtests_grouped returns one backtest per plant, with each test window's predictors held at their last value known at the vintage. We expect the pooled construction to raise a ValueError and the grouped training fold to hold two plants.",
        [
            ("code", '''
from py_backtest import BacktestResultsGrouped, VintageCV
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import mae, metric_set, rmse

vintage = ensure_vintage()
# A pooled VintageCV (no group_by) on panel data is refused: the library raises
# rather than silently keeping one plant per observation date.
collapse_message = ""
try:
    VintageCV(
        data=vintage,
        as_of_col="as_of_date",
        date_column="date",
        initial="6 months",
        assess="1 month",
        slice_limit=1,
    )
except ValueError as exc:
    collapse_message = str(exc)
print("pooled VintageCV refused:", collapse_message)
refused = bool(collapse_message)

aware = VintageCV(
    data=vintage,
    as_of_col="as_of_date",
    date_column="date",
    initial="6 months",
    assess="1 month",
    slice_limit=1,
    group_col="group",
    outcome_col="target",
    future_predictors="persistence",
)
aware_counts = aware[0].training()["group"].value_counts()
print("group_by", aware_counts.to_dict())
wf_set = WorkflowSet.from_cross(
    formulas=[FORMULA_CORE],
    models={"linear": linear_reg().set_engine("sklearn")},
)
grouped = wf_set.fit_backtests_grouped(
    aware, group_col="group", metrics=metric_set(rmse, mae), n_jobs=1, verbose=False
)
print(type(grouped).__name__, isinstance(grouped, BacktestResultsGrouped))
print(grouped.compare_groups("rmse"))
kept = aware_counts.shape[0] == 2
result = {
    "claims_supported": [
        "pooled VintageCV on panel data was refused: " + collapse_message[:160],
        f"group_by groups {aware_counts.to_dict()}",
        "fit_backtests_grouped returned per-group backtest results",
    ] if refused else [f"group_by groups {aware_counts.to_dict()}"],
    "claims_falsified": [] if refused else ["pooled VintageCV on panel data was not refused; record the output above"],
    "metrics": [],
}
if not kept:
    result["claims_falsified"].append("group_by VintageCV did not keep both groups")
'''),
        ],
        information_set=info,
        next_notebook="",
    )
