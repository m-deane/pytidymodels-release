# Chapter 65: The Explain tab in the dashboard

The React dashboard gathers the tools of chapters 59, 60, 61 and 64 on one page, Explain, for one fitted model at a time. This chapter walks through that page: what each view computes, where its numbers come from, which empty states and caveats you will meet, and what the dashboard does not do. It is a reading of the page and of the code behind it. The captures are real screenshots of a local dashboard; there is none for a view that was not captured.

## Learning Objectives

- Open the Explain tab for a chosen model and group, and share a link to the same view
- Read the SHAP Summary and Temporal views and know how a model without SHAP values is handled
- Generate PDP, ICE and ALE curves in the Relationships view and read the caveat notes under them
- Know that the Interactions heatmap can be approximate, and how to tell
- Use the Story view, with its audience, SHAP and PDP switches, units and export

## Where it lives

Explain is a dashboard page at `/dashboard/explain` (the classic sidebar item "Explain"; in the Spatial Hub it is a station). It needs a finished run. With none loaded, the page shows an empty state that says it "shows SHAP values, PDP / ICE / ALE curves and a written story of the fitted models".

The top of the page has a **Selected Model** select and three buttons: SHAP, Relationships and Story (`features/explain/ExplainTab.tsx`). Everything on the page explains the model and group chosen in that select; a Story is written for that one model and never for the run's models together. The model, group and view are mirrored in the query string (`?model=&group=&view=`), so a reload or a copied link opens the same explanation.

The three views used to live under Model Details. The old addresses still resolve: `/dashboard/details/shap`, `/dashboard/details/relationships` and `/dashboard/details/story` go to the Explain tab (`PROMOTED_PANELS` in `routes.ts`, per the project notes).

The captures below come from the reference run in `.claude_plans/textbook-ledger/screenshot-catalog.md`: the `refinery_margins` dataset, one global model across 10 countries, target `brent_cracking_nw_europe`, with a random forest among the models and SHAP turned on.

## SHAP view

The view has three sub-tabs, set in `features/explain/ShapView.tsx`: **Summary**, **Temporal** and **Interactions**.

### Summary

Summary stacks a global importance chart, a waterfall for one observation and a dependence plot:

- The summary plot is mean absolute SHAP per feature, the quantity of chapter 59.
- The **Observation (by date)** select picks the row for the waterfall (a date, or "Obs N" for a row with none). The select lists only rows SHAP actually explained.
- The **Feature for Dependence Plot** select draws the dependence plot of chapter 61 for one feature.

![The dashboard Explain page, SHAP Summary view: horizontal bars of mean absolute SHAP per feature for a random forest on the refinery margins data. Country dummy columns appear as separate bars.](../images/dash/dash_explain_shap_summary.png)

Figure: SHAP Summary for the random forest of the reference run. The model sees `country` as dummy columns, so each country is its own bar and the share of "country" as a whole is split across them. The splitting of one signal across several columns is the same effect chapter 59 showed for a correlated copy.

### Temporal

Temporal draws SHAP values over time as a stacked area by feature.

![The dashboard Explain page, SHAP Temporal view: stacked areas over dates showing each feature's SHAP contribution.](../images/dash/dash_explain_shap_temporal.png)

Figure: SHAP over time for the same run. Each band is one feature's contribution on each date. The route's docstring calls it "temporal SHAP values for time series models" and says it shows how feature importance changes over time; that makes it a view for dated rows, and I have not tested it on a frame without dates.

### Interactions

Interactions draws a heatmap titled "SHAP Feature Interactions". The route (`POST /api/interpret/shap/interactions`) first looks for interaction values saved by the run. If the run saved none, it computes a stand-in from the existing SHAP values: the code comment says "interaction strength is approximated from existing SHAP values using pairwise correlation of SHAP magnitudes". The response carries an `approximate` flag, described in the source as "True when values are an approximation, not exact SHAP interactions", so the frontend can label it. Exact values are the `fit.explain_interactions()` of chapter 61, which are tree-only. When the flag is set, the page shows a warning note above the heatmap that begins "Approximate interactions — derived from SHAP-magnitude correlation" and ends "not exact SHAP interaction values" (`ShapView.tsx`). Read an approximate heatmap as a hint and confirm with the H-statistic.

No capture of the Interactions sub-tab was taken for the catalog, so none is shown.

### When there are no SHAP values

A model can show an empty state instead of charts. The page asks `POST /api/interpret/shap/status` first and never computes on its own. The states and their titles (from `shapStatus.ts`) are:

| State | Title shown | What you can do |
|---|---|---|
| `computable` | No SHAP values for this model yet | a button, "Compute SHAP for this model" |
| `unavailable` | SHAP is not available on this server | open Relationships or the Importance view |
| `unsupported` | SHAP cannot explain this model | same |
| `missing` | SHAP values cannot be computed for this run | run again with SHAP turned on |

Choosing the button calls `POST /api/interpret/shap/compute`. The project notes say it explains the run's saved fit on the run's own 100-row sample and saves the rows into the result file; it refuses with 503 (no shap package), 422 (a raw-path or PyMC model, or a failed computation), 404 (no saved fit or test rows) and 409 (another SHAP computation is running on the server). It is the same limit as `explain_plot` on raw-path time series engines (chapter 58): use PFI or PDP there.

## Relationships view

Pick a **Feature** (the model's coefficient or importance rows that are not parameters, such as an intercept or an ARIMA term), a **Plot Type** (PDP, ICE or ALE) and press **Generate**. The curve is computed on the server from the stored fitted model and the run's test rows: `GET /api/results/{job}/pdp/{model}?variable=&plot_type=&include_ice=&group=`.

![The dashboard Explain page, Relationships view, PDP of brent: a curve with a rug of observed values and two notes beneath it.](../images/dash/dash_explain_pdp_brent.png)

Figure: PDP of `brent` for the reference run. Two notes sit under the plot: one about the number of rows (38) and one about the correlation of `brent` with `dubai` and `wti`.

Reading the page:

- The **rug** under a PDP or ICE curve marks where the observed values of the feature lie. Ignore the curve where the rug is empty; that is extrapolation (chapter 60).
- The **notes** come from `py_sensitivity.sensitivity_caveats` through the route's `caveats` field, narrowed to the plotted feature. Their codes are the ones you met in chapters 59 and 60: `correlated_features` ("PDP/ICE vary one feature with the others fixed, which creates combinations that never occur in the data; prefer ALE", in my run of the library) and `small_sample`. When the PDP of a correlated feature carries that note, switch Plot Type to ALE.
- On a grouped run the page says which rows the curve used. A nested run uses that group's own fit; a pooled fit is scored on the group's test rows.
- A curve fitted for a linear model from coefficients only (a fallback when no fitted model or test data are available) is labelled as an approximation by the route (`approximation: true` and a `method` field in the response); approximated curves carry no rug or caveats.
- A run imported from a file has no live job on the server, so the view shows a notice that relationship plots need one.

The dashboard draws one feature at a time. The two-dimensional curves, H-statistic scan, Morris screening and scenario tools of chapters 137 to 139 are not in this view. The What-If page has a Sensitivity panel with PFI, PDP, OAT, tornado and elasticity (chapter 146); I have not captured it.

## Story view

The Story view wraps `ModelStory`. Its configuration bar offers:

- **Audience**: Executive, Analyst or Technical, with a tooltip that describes each as "high-level insights, business impact focus", "detailed statistical analysis, methodology" and "full technical details, model internals".
- **SHAP** and **PDP** checkboxes, to include those analyses.
- An **LLM** checkbox with a status icon. It is enabled by setting `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` on the backend, per the tooltip. Without a key the story is template text only (chapter 64). With a key, treat the rewritten text as a draft that has to be audited, as chapter 156 shows.
- A **Units** toggle that opens a "Feature Units" box taking comma-separated `feature:unit` pairs such as `temperature:degree, price:dollar`. This is the dashboard form of `feature_units` and has the same plural-unit wording quirk seen in chapter 64.
- **Generate**, then **Export** to HTML, PDF or PPTX.

After Generate, the page shows an Executive Summary, How the Model Works, Key Drivers, Feature Importance, expandable Feature Stories, Feature Interactions and causal labels. The `shape_type` names the page prints (Linear, Step Function, U-Shaped, Inverted U-Shape, S-Curve, Diminishing Returns, Accelerating, Complex Nonlinear) are the classifier of chapter 64. A U-shaped curve from a forest may print as Step Function, as it did there.

![The Story view after Generate: Executive Summary, Key Drivers with their shares, a Feature Importance bar chart and the Feature Interactions table](../images/dash/dash_explain_story.png)

The capture is a `linear_reg` on Algeria's rows of the refinery file, Executive audience, SHAP and PDP ticked, LLM off. Key Drivers lists `brent_cracking_nw_europe` (47.0%), `brent` (27.2%), `dubai` (18.0%) and `wti` (7.8%), and the interaction strengths are 0.01 or lower. Feature Stories stay empty until you press Generate Feature Stories; I did not press it.

Use the library, not the page, when you need to check the claims: build the same `ModelStory` in a notebook with `fit.evaluate(test)` first (chapter 64), and read the sentences against the numbers.

## What the tab does not do

| Need | Where instead |
|---|---|
| PFI with groups | What-If page, Sensitivity panel (chapter 146), or `fit.sensitivity(method="pfi", groups=...)` |
| H-statistic scan, 2-D PDP/ALE | `fit.sensitivity(method="h_statistic" / "pdp_2d" / "ale_2d")` (chapter 139) |
| Exact SHAP interactions for a tree model | `fit.explain_interactions()` (chapter 61) |
| A check that the story's words match the numbers | the audit of chapter 64 |
| A grouped SHAP importance for a correlated family | sum per row in code (chapter 59) |

## When to use the tab

Use it to look quickly across models of one run, to share a link with a colleague (`?model=&group=&view=`), and to export a first draft of a story. Use the library when you need a held-out check, a noise-column floor, grouped PFI or a custom audit. The tab explains what the fitted model does with its inputs. It does not test any claim about the world, and it says so in the "Causality not established" lines of the story.

## Summary

- One page, one model, three views. The model and view are in the URL.
- SHAP never computes silently: the status route decides between charts, a Compute button or an explanation of why not.
- Relationship notes under a curve are the library's caveats. Read them and switch to ALE when asked.
- The Interactions heatmap can be an approximation, and carries a flag when it is.
- The Story text is a draft. Audit it as in chapter 64.

## Exercises

1. Open Explain with a link that includes `?view=relationships`, then change the model. Does the view stay on Relationships?
2. Generate a PDP and an ALE for the same correlated feature and compare them with the note under the PDP.
3. Compute a story at Executive and at Technical audience and list three sentences that differ.
4. Use the Units box on a feature and look for the wording issue from chapter 64.
