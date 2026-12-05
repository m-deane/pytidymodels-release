# Chapter 117: Per-refinery decisions with nested fits

Three refineries share one data set. They buy from the same crude market and face the same crack spread, but they aren't the same plant. North gets more from a barrel of heavy crude than inland does, and a planner who sets one crude slate for all 3 sites leaves money on the table at some of them.

So the planner's question becomes "what slate should each refinery run?", with one answer per site and a way to read them side by side.

You fit one model per refinery with `fit_nested`, hand the whole nested fit to `optimize_inputs`, and get back a table with a row per refinery and lever. You can also search one refinery on its own with `group=`.

Two limits matter before you trust the output. Every refinery is searched from the same baseline row, and nothing in the call ties the refineries together.

If the 3 sites share a crude budget, `optimize_inputs` can't enforce it. The last two sections show a hand-built search and then `optimize_shared`, which does.

## Learning Objectives

- Fit one model per refinery with `fit_nested` and search all of them in one call
- Read `by_group`, group-keyed `best_inputs`, and the group columns on `history` and `sign_check`
- Explain why `predicted`, `baseline_predicted` and `improvement` on a stacked result are NaN, and read `by_group` instead
- Search one unit with `group=` and give each unit its own baseline and bounds with a `{group: value}` dict
- Recognise what a stacked `optimize_inputs` search does not do: no constraint across units and no system objective
- Cap a lever across all units with `optimize_shared`, read its `by_group` table, and find the shared mean it maximised in `history`, because its top line is NaN like any stacked result

## One decision per refinery

The data are the shared refinery scenario for this Part. They're **synthetic**: generated in code from a seeded random number generator so the method can be shown end to end. No number in this chapter describes a real refinery or a real market.

```python
# FENCE-60-01
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-01", globals())
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_optimize import optimize_inputs, optimize_desirability

rng = np.random.default_rng(2026)
n = 360
refinery = np.repeat(["north", "coast", "inland"], n // 3)
crack = rng.normal(18.0, 3.0, n)            # 3-2-1 crack spread, $/bbl (context)
diff = rng.normal(6.0, 1.5, n)              # light-heavy crude differential, $/bbl (context)
heavy_share = np.clip(0.30 - 0.03 * (crack - 18.0) + rng.normal(0, 0.05, n), 0.05, 0.55)
light_share = rng.uniform(0.20, 0.40, n)
throughput = rng.uniform(170.0, 240.0, n)   # kb/d through the crude unit
cargoes = rng.integers(2, 9, n)             # spot crude cargoes bought per month
unit_mode = rng.choice(["max_gasoline", "max_distillate"], n)
heavy_gain = pd.Series(refinery).map({"north": 4.0, "coast": 6.0, "inland": 1.5}).to_numpy()
distillate = (unit_mode == "max_distillate").astype(float)
margin = (2.0 + 0.55 * crack + 0.35 * diff * heavy_share / 0.3 + heavy_gain * heavy_share
          + 1.5 * light_share + 0.03 * throughput - 0.0015 * (throughput - 215.0) ** 2
          - 0.12 * cargoes + 0.8 * distillate + rng.normal(0, 0.4, n))   # $/bbl
sulphur = (6.0 + 28.0 * heavy_share + 0.015 * throughput + 1.5 * distillate
           + rng.normal(0, 0.5, n))                                     # ppm in diesel pool
refinery_data = pd.DataFrame({
    "refinery": refinery, "margin": margin, "sulphur": sulphur, "crack": crack,
    "diff": diff, "heavy_share": heavy_share, "light_share": light_share,
    "throughput": throughput, "cargoes": cargoes, "unit_mode": unit_mode})

formula = ("margin ~ crack + diff + heavy_share + light_share + throughput"
           " + cargoes + unit_mode")
margin_fit = workflow().add_formula(formula).add_model(linear_reg()).fit(refinery_data)
baseline = {"crack": 18.0, "diff": 6.0, "heavy_share": 0.30, "light_share": 0.30,
            "throughput": 200.0, "cargoes": 5, "unit_mode": "max_gasoline"}
print(refinery_data.shape)
print(round(margin_fit.predict(pd.DataFrame([baseline]))[".pred"].iloc[0], 3))
```

```text
(360, 10)
19.994
```

`margin_fit` is the pooled model from earlier chapters: one set of coefficients for all 360 rows, with no idea which refinery a row came from. It predicts 19.994 $/bbl for the baseline month.

The generator gives each site its own payoff from heavy crude through `heavy_gain`: 4.0 for north, 6.0 for coast and 1.5 for inland. A pooled fit averages those away. The rest of this chapter asks what a per-site fit says instead.

## Fitting by refinery

`fit_nested` splits the data on `group_col` and fits the same workflow once per group. The result is a `NestedWorkflowFit` that holds one ordinary `WorkflowFit` per refinery in `group_fits`.

```python
# FENCE-60-02
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-02", globals())
nested_fit = workflow().add_formula(formula).add_model(linear_reg()) \
    .fit_nested(refinery_data, group_col="refinery", per_group_prep=False)
print(type(nested_fit).__name__, nested_fit.group_col, nested_fit.group_names)
print(refinery_data.groupby("refinery").size().to_dict())
for g in nested_fit.group_names:
    c = nested_fit.group_fits[g].extract_outputs()[1].set_index("variable")["coefficient"]
    print(g, "heavy", round(c["heavy_share"], 3), "light", round(c["light_share"], 3),
          "throughput", round(c["throughput"], 4))
```

```text
NestedWorkflowFit refinery ['north', 'coast', 'inland']
{'coast': 120, 'inland': 120, 'north': 120}
north heavy 12.505 light 1.871 throughput 0.0635
coast heavy 11.284 light 2.881 throughput 0.0562
inland heavy 7.248 light 3.045 throughput 0.0588
```

Each site has 120 rows, well above the default `min_group_size` of 30, so no group is skipped.

The heavy-share slopes are where the sites part company. A 0.10 rise in heavy share adds about 1.25 $/bbl at north and about 0.72 $/bbl at inland.

The ranking only half matches the generator. Inland gets the least from heavy crude, as built.

But the generator gives coast about 2 $/bbl more per unit of heavy share than north, and the fits put north ahead. With 120 rows per site the standard errors on these slopes are 1.2 to 1.4, wide enough to swap 2 sites that close.

The figure below shows the three heavy-share slopes with their uncertainty.

![Bars for the fitted heavy share slope at north (12.51), coast (11.28) and inland (7.25), each with a 95 percent interval, and a dashed line for the pooled fit at 10.30. The intervals overlap, which is why the ranking of north and coast is not secure.](../images/ch60_site_heavy_slopes.png)

> **Note:** `per_group_prep=False` is there on purpose. The default is `True`, and with a formula (no recipe) the fit falls back to `False` anyway and emits a `UserWarning` saying so. Passing `False` says what actually happens and keeps the warning out of the way.

> **Coming from R?** This is the tidymodels nested pattern: `group_by(refinery) |> nest()` and a `map()` of `fit()` over the list column. Here the list column is the `group_fits` dictionary.

## Searching every unit

Hand the nested fit to `optimize_inputs` exactly as you would a single fit. With `group` left at its default of `None`, the library loops over every refinery, runs the full search on that refinery's own fit, and stacks the answers.

The levers are the crude slate and throughput from Chapter 112, with the same slate budget: heavy and light together at most 0.70 of intake. The heavy-share sign comes from Chapter 116.

```python
# FENCE-60-03
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-03", globals())
dv_slate = {"heavy_share": (0.05, 0.55), "light_share": (0.20, 0.40),
            "throughput": (170.0, 240.0)}
slate = {"coef": {"heavy_share": 1.0, "light_share": 1.0}, "ub": 0.70}
res = optimize_inputs(nested_fit, baseline, dv_slate, constraints=slate,
                      expected_signs={"heavy_share": 1})
print(res.method, res.n_evals, res.converged)
print(res.predicted, res.baseline_predicted, res.improvement)
print(res.by_group.round(3))
```

```text
linprog 6 True
nan nan nan
    group     variable  value  predicted  baseline_predicted  improvement
0   north  heavy_share    0.5     25.090              20.238        4.852
1   north  light_share    0.2     25.090              20.238        4.852
2   north   throughput  240.0     25.090              20.238        4.852
3   coast  heavy_share    0.5     24.858              20.641        4.217
4   coast  light_share    0.2     24.858              20.641        4.217
5   coast   throughput  240.0     24.858              20.641        4.217
6  inland  heavy_share    0.5     22.827              19.331        3.496
7  inland  light_share    0.2     22.827              19.331        3.496
8  inland   throughput  240.0     22.827              19.331        3.496
```

All 3 sites get the same slate. That's the linear algebra at work, and it's worth seeing why before you read anything into it.

Each per-site fit is a straight line in every lever, and every slope is positive, so each lever wants its upper end. The slate budget forces a choice between heavy and light.

At every site heavy's slope (12.505, 11.284, 7.248) beats light's (1.871, 2.881, 3.045). So heavy takes 0.50, light sits at its floor of 0.20, and throughput runs at 240.

The sites still differ in what that slate is worth: 25.090 $/bbl at north and 22.827 at inland. A per-site model earns its keep in 2 ways: it can change the decision, and it can change the value you put on it.

Here only the value moves. A later section shows a case where the decision moves too.

The top-line fields combine the per-site runs where a combination means something. The 3 value fields are left as NaN, and the result carries a warning that points you to `by_group`:

| Field | Stacked value | How it's built (`_stack_groups` in `py_optimize/optimize.py`) |
|---|---|---|
| `method` | `linprog` | the shared method, or `"mixed"` when sites differ |
| `n_evals` | 6 | sum over sites, 2 each |
| `converged` | `True` | `True` only if every site converged |
| `predicted` | NaN | left empty, because a mean of margins from different sites mixes units |
| `improvement` | NaN | left empty for the same reason |

## Reading by_group

`by_group` is a tidy frame: one row per site and lever, with that site's `predicted`, `baseline_predicted` and `improvement` repeated on each of its rows. It's long so it can be filtered and pivoted. The other fields carry the group too.

```python
# FENCE-60-04
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-04", globals())
print(res.best_inputs["inland"])
print(res.sign_check[["group", "variable", "recommended", "direction", "contradicts"]])
print(res.history.columns.tolist())
print(res.history.groupby("group", sort=False).size().to_dict())
print(res.warnings)
```

```text
{'heavy_share': 0.49999999999999994, 'light_share': 0.2, 'throughput': 240.0}
    group     variable  recommended  direction  contradicts
0   north  heavy_share          0.5          1        False
1   coast  heavy_share          0.5          1        False
2  inland  heavy_share          0.5          1        False
['group', 'eval', 'feasible', 'violation', 'predicted', 'objective', 'heavy_share', 'light_share', 'throughput']
{'north': 2, 'coast': 2, 'inland': 2}
["[north] The decision bounds for 'heavy_share' (0.05 to 0.55) reach outside the training range (0.05 to 0.494044), so predictions there extrapolate beyond the data the model saw.", "[inland] The decision bounds for 'heavy_share' (0.05 to 0.55) reach outside the training range (0.05 to 0.52311), so predictions there extrapolate beyond the data the model saw.", "predicted, baseline_predicted and improvement are NaN on a stacked group result, because a mean of per-group outcomes mixes units. Read by_group for each group's values, or pass group= for one group."]
```

Here's what each piece tells you:

- `best_inputs` is keyed by site, then by lever. `res.best_inputs["inland"]` is the dictionary you'd get from a single-fit search. The 0.49999999999999994 is the LP solver's floating-point answer for 0.50; `by_group` rounds it.
- `sign_check` gains a leading `group` column, one row per site and signed lever. No site contradicts the declared sign here, which fits: every site's heavy slope is positive.
- `history` gains a leading `group` column too. Each site logged 2 rows (the baseline and the LP answer), and `eval` restarts at 0 for each site.
- `warnings` carries the per-site notes, each prefixed with its site name such as `[north]`, and the note about the NaN top line. North and inland warn that the heavy share bound of 0.55 reaches past the 0.494 and 0.523 their training data covers, so the model extrapolates there. Coast's training data comes close enough to 0.55 that it stays under the warning threshold, which is 5% of a column's observed range. A message repeated word for word by another site is still listed once per site.

To get one row per site, drop the repeats:

```python
# FENCE-60-05
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-05", globals())
per_site = (res.by_group.drop_duplicates("group").set_index("group")
            [["predicted", "baseline_predicted", "improvement"]])
plan = res.by_group.pivot(index="group", columns="variable", values="value")
print(per_site.round(3))
print(plan.loc[nested_fit.group_names].round(2))
```

```text
        predicted  baseline_predicted  improvement
group                                             
north      25.090              20.238        4.852
coast      24.858              20.641        4.217
inland     22.827              19.331        3.496
variable  heavy_share  light_share  throughput
group                                         
north             0.5          0.2       240.0
coast             0.5          0.2       240.0
inland            0.5          0.2       240.0
```

The figure below shows the same slate paying different amounts at each site. The right panel weights each gain by barrels, in millions of dollars a day.

![Left: margin gain over baseline in dollars per barrel at north (+4.85), coast (+4.22) and inland (+3.50), with baseline and recommended margins printed inside each bar. Right: volume-weighted added margin of 1.974, 1.838 and 1.612 million dollars a day, 5.424 in total.](../images/ch60_site_margin_gain.png)

`pivot` sorts its index alphabetically, so the `.loc[nested_fit.group_names]` puts the sites back in fit order.

## Means and totals

The stacked `predicted` is NaN because a mean of 3 margins is the number a planner should be least tempted to quote.

A margin in $/bbl averages fine when every site runs the same volume. But the planning question is usually about money across the system, and money adds. So build the figure you mean from `by_group`, starting with the sum and the mean of the 3 site values:

```python
# FENCE-60-06
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-06", globals())
print(per_site.sum().round(3).to_dict())
print(per_site.mean().round(3).to_dict())
daily = 1000 * (per_site["predicted"] * 240.0 - per_site["baseline_predicted"] * 200.0)
print((daily / 1e6).round(3).to_dict(), round(daily.sum() / 1e6, 3))

pooled = optimize_inputs(margin_fit, baseline, dv_slate, constraints=slate)
print(pooled.method, round(pooled.predicted, 3), round(pooled.improvement, 3))
```

```text
{'predicted': 72.776, 'baseline_predicted': 60.21, 'improvement': 12.566}
{'predicted': 24.259, 'baseline_predicted': 20.07, 'improvement': 4.189}
{'north': 1.974, 'coast': 1.838, 'inland': 1.612} 5.424
linprog 24.11 4.116
```

The sum of 72.776 $/bbl has no physical meaning (you can't add margins earned on different barrels and call the result a margin). The `daily` line does: the recommended margin times the recommended 240 kb/d, minus the baseline margin times the baseline 200 kb/d, times 1,000 barrels per kb. In millions of dollars a day, that's 1.974 at north, 1.838 at coast and 1.612 at inland, or 5.424 across the system, if the fitted lines hold at the corner.

> **Warning:** the mean `improvement` of 4.189 $/bbl ignores volume twice over. It weights the 3 sites equally whatever they run, and it compares margins per barrel when the recommendation also adds 40 kb/d of barrels. Decide which quantity your report means before you sum or average anything.

The pooled fit lands near the mean of the site predictions: 24.110 $/bbl against 24.259, with the same slate. That's expected.

The pooled heavy slope (10.298, from `margin_fit`) sits inside the range of the 3 site slopes, so pooling gives roughly the average site. What pooling loses is the spread: the nested run says north gains 4.852 $/bbl and inland 3.496, a gap the pooled fit can't express.

## When the sites disagree

The linear fits sent every site to the same corner. A curved fit can send each one somewhere different.

The generator has margin peaking near 225 kb/d. Add a squared throughput term, fit it per site, and search throughput alone:

```python
# FENCE-60-07
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-07", globals())
quad_nested = workflow().add_formula(formula + " + I(throughput**2)") \
    .add_model(linear_reg()) \
    .fit_nested(refinery_data, group_col="refinery", per_group_prep=False)
qres = optimize_inputs(quad_nested, baseline, {"throughput": (170.0, 240.0)}, seed=1)
print(qres.method, qres.n_evals, qres.converged, len(qres.warnings))
print(qres.by_group.round(3))
for g in quad_nested.group_names:
    c = quad_nested.group_fits[g].extract_outputs()[1].set_index("variable")["coefficient"]
    print(g, "vertex", round(-c["throughput"] / (2 * c["I(throughput ** 2)"]), 3))
```

```text
differential_evolution+polish 389 True 7
    group    variable    value  predicted  baseline_predicted  improvement
0   north  throughput  222.390     21.673              20.859        0.814
1   coast  throughput  227.586     22.193              21.169        1.024
2  inland  throughput  224.445     20.863              19.931        0.931
north vertex 222.39
coast vertex 227.586
inland vertex 224.445
```

Now the sites disagree. North should run 222.4 kb/d, coast 227.6 and inland 224.4.

Each answer matches the vertex of that site's parabola, `-b / (2 * c)` from its own throughput coefficients, to 3 decimals. So the search found what the algebra says it should.

The figure below draws each site's curve and its optimum.

![Predicted margin against throughput for the three per-site quadratic fits. Stars mark each site's search answer: north at 222.4 kb/d, coast at 227.6 and inland at 224.4; dots mark the 200 kb/d baseline. The legend gives each site's gain over its baseline.](../images/ch60_site_throughput_optima.png)

A few things changed on the stacked result:

- `method` moved to `differential_evolution+polish` for all 3 sites, because a squared term breaks the straight-line check from Chapter 113.
- `n_evals` is 389, the sum of 3 separate searches. Each site gets the full `n_starts` and `max_evals` budget, and all 3 use the same `seed`.
- `converged` is `True` only because every site's search reported success. One failing site would turn it `False` for the stack.
- `warnings` has 7 entries: 2 messages (not affine, no signs) times 3 sites, each tagged with its site, plus the note that the top line is NaN.

The gaps between sites are small, about 5 kb/d at most. Whether 5 kb/d matters is a plant question, and the fitted curves are flat near their peaks: north gains only 0.814 $/bbl from moving off 200 kb/d at all. The useful output for the planner is the per-site table, read next to how flat each curve is.

> **Tip:** to see how flat a site's curve is, score a short throughput grid through `quad_nested.group_fits["north"].predict(...)`. Chapter 134 covers this kind of one-lever sweep in more depth.

## One refinery at a time

Pass `group=` to search one site. The library looks up that site's fit and returns a plain single-unit result.

```python
# FENCE-60-08
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-08", globals())
coast = optimize_inputs(nested_fit, baseline, dv_slate, constraints=slate, group="coast")
print(coast.method, coast.best_inputs, round(coast.predicted, 3), coast.by_group)

for fit, g in [(nested_fit, "gulf"), (margin_fit, "coast")]:
    try:
        optimize_inputs(fit, baseline, {"throughput": (170.0, 240.0)}, group=g)
    except ValueError as err:
        print("ValueError:", err)
```

```text
linprog {'heavy_share': 0.49999999999999994, 'light_share': 0.2, 'throughput': 240.0} 24.858 None
ValueError: group 'gulf' was not fitted. Available groups: ['north', 'coast', 'inland']
ValueError: group= was passed but the fit has no per-group models. Omit group for a single workflow fit.
```

Coast's answer and its 24.858 $/bbl match its row in the stacked `by_group`. With one site there's nothing to stack, so `by_group` is `None` and `best_inputs` is the flat dictionary you know from earlier chapters.

The 2 errors cover the 2 ways to get `group=` wrong. A site the nested fit never saw names the sites it did see. And `group=` on an ordinary `WorkflowFit` is refused, because a pooled fit has no per-site models to pick from.

The lookup also accepts a group passed as a different type with the same text (it compares `str(key)`), which helps when site codes were read from a file as strings.

## Different baselines and bounds per unit

A baseline row can be shared or keyed by site. Shared is the right call when the baseline is a planning month that all 3 sites share. It's wrong when each site sits in its own position: north sells into a stronger regional crack, coast already runs 220 kb/d, inland buys crude at a wider differential.

Pass a `{group: baseline}` dict that names every site and each one starts from its own row. `decision_vars` and `fixed` take the same shape, so each site can also search its own bounds. If coast's crude unit tops out at 230 kb/d, give coast `(170.0, 230.0)` and leave the others at 240:

```python
# FENCE-60-09
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-09", globals())
local = {"north": {"crack": 19.5},
         "coast": {"crack": 17.0, "throughput": 220.0},
         "inland": {"crack": 16.0, "diff": 7.5}}
site_baseline = {g: {**baseline, **override} for g, override in local.items()}
site_levers = {g: {"throughput": (170.0, 230.0 if g == "coast" else 240.0),
                   "cargoes": (2, 8, "integer")} for g in local}
local_res = optimize_inputs(nested_fit, site_baseline, site_levers)
site_plan = local_res.by_group.pivot(index="group", columns="variable", values="value")
gains = local_res.by_group.drop_duplicates("group").set_index("group")
site_plan["predicted"] = gains["predicted"].round(3)
site_plan["improvement"] = gains["improvement"].round(3)
print(local_res.method, local_res.converged)
print(site_plan.loc[nested_fit.group_names])
print(round(site_plan["improvement"].sum(), 3))
```

```text
milp True
variable  cargoes  throughput  predicted  improvement
group                                                
north         2.0       240.0     24.030        2.839
coast         2.0       230.0     22.269        1.008
inland        2.0       240.0     21.575        2.714
6.561
```

The figure below shows each site's gain from its own starting point, and its throughput against its ceiling.

![Left: margin gain over each site's own baseline, north +2.84, coast +1.01 and inland +2.71. Right: baseline and recommended throughput per site with dashed ceilings; coast stops at 230 kb/d while north and inland reach 240.](../images/ch60_site_baselines_gain.png)

Every site lands on its top throughput and the minimum 2 cargoes, solved by `milp` because cargoes is a whole number. Coast stops at its own 230 kb/d ceiling. The baselines still matter. Coast gains the least, because it already ran 220 kb/d and had less throughput left to add.

The result is still a stacked one, so its top line is NaN. `site_plan` is your own stacking: you chose its columns, and summing `improvement` there is a sum you built on purpose. The same volume caveat from the means section applies.

A dict that names only some of the sites raises `ValueError` and says which site is missing. A dict whose keys are not all site names is read as an ordinary baseline row or lever spec, so a column that happens to share a site's name can't be mistaken for one.

## What stacking does not do

Read the source of the stacked path (`_optimize_nested` in `py_optimize/optimize.py`) and the structure is a plain loop. For each site it calls the same single-fit search with that site's baseline, levers and fixed values, and the shared constraints, search budget and seed. Then it stacks the results.

So 2 things are out of reach of a single stacked `optimize_inputs` call:

1. **A constraint across sites.** Each site's constraints see only that site's row. There's no way to say "heavy crude across all 3 sites at most 216 kb/d".
2. **A system objective.** Each site maximises its own margin. Nothing combines the sites' values into a figure that steers the search.

The missing cross-site constraint bites in practice. Heavy crude often arrives on shared cargoes into one terminal, so the sites draw on one supply. Look at what the independent searches asked for:

```python
# FENCE-60-10
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-10", globals())
heavy = res.by_group.query("variable == 'heavy_share'").set_index("group")["value"]
print((heavy * 240.0).round(1).to_dict(), round((heavy * 240.0).sum(), 1))
```

```text
{'north': 120.0, 'coast': 120.0, 'inland': 120.0} 360.0
```

Each site asked for 120 kb/d of heavy crude, 360 kb/d in total. If the terminal can only land 216 kb/d, that plan can't be run, and no field on the result says so.

When the per-site fits are cheap to score, you can solve the shared limit yourself. Hold light share at its floor of 0.20 and throughput at 240, score a grid of heavy shares through each site's own fit, and search the combinations that fit under the cap:

```python
# FENCE-60-11
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-11", globals())
import itertools

grid = np.round(np.arange(0.05, 0.501, 0.05), 2)
site_scores = {}
for g in nested_fit.group_names:
    rows = pd.DataFrame([{**baseline, "heavy_share": h, "light_share": 0.20,
                          "throughput": 240.0} for h in grid])
    site_scores[g] = nested_fit.group_fits[g].predict(rows)[".pred"].to_numpy()

best_total, best_split = -np.inf, None
for idx in itertools.product(range(len(grid)), repeat=3):
    shares = grid[list(idx)]
    if shares.sum() * 240.0 > 216.0 + 1e-9:          # shared heavy crude cap, kb/d
        continue
    total = sum(site_scores[g][i] for g, i in zip(nested_fit.group_names, idx))
    if total > best_total:
        best_total = total
        best_split = {g: float(s) for g, s in zip(nested_fit.group_names, shares)}
print(len(grid) ** 3, round(best_total, 3), best_split)
print({g: round(s * 240.0, 1) for g, s in best_split.items()})
```

```text
1000 67.821 {'north': 0.5, 'coast': 0.35, 'inland': 0.05}
{'north': 120.0, 'coast': 84.0, 'inland': 12.0}
```

The capped plan sends heavy crude where its slope is steepest. North keeps its full 120 kb/d, coast gets 84 and inland drops to the 0.05 floor, 12 kb/d. That's the ordering of the heavy slopes from the start of the chapter (12.505, 11.284, 7.248), turned into an allocation.

The grid works here for 2 reasons that won't always hold. Only 1 lever per site moves, so 1,000 combinations cover it, and every site runs the same volume, so adding margins in $/bbl ranks plans the same way dollars would. With more levers or unequal volumes, weight each site's margin by its barrels and use a proper solver; the grid grows as (levels per lever) to the power of (levers times sites).

> **Note:** each grid row goes through that site's `predict()`, so the formula and any recipe are applied as they would be inside `optimize_inputs`. The cap check is yours, though. Nothing here passes through the library's constraint parser.

```mermaid
flowchart LR
    N["Nested fit, one model per refinery"] --> I["optimize_inputs"]
    N --> SH["optimize_shared"]
    I --> I1["One search per site, own limits"]
    I1 --> I2["Site answers can add up past a shared cap"]
    SH --> S1["shared_constraints summed across sites"]
    S1 --> S2["One joint search, mean of site predictions"]
    S2 --> S3["by_group table of per-site levers"]
```

*Independent searches ignore a cap that spans sites; `optimize_shared` builds it into one joint problem.*

## A shared budget with optimize_shared

`optimize_shared` is the same search with the cap built in. It takes the same arguments as `optimize_inputs` plus `shared_constraints`, linear dicts whose `coef` entries are summed across every site. It builds one joint problem over all 3 sites and scores each candidate as the unweighted mean of the site predictions.

Here's the capped heavy-crude question again. The sites share 216 kb/d of heavy crude. At 240 kb/d each, that's a total heavy share of 0.90, so the cap is `ub: 0.90` on `heavy_share`. Light share and throughput are held with `fixed`, as in the grid.

```python
# FENCE-60-12
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-12", globals())
from py_optimize import optimize_shared

capped = optimize_shared(
    nested_fit, baseline, {"heavy_share": (0.05, 0.50)},
    shared_constraints={"coef": {"heavy_share": 1.0}, "ub": 0.90},
    fixed={"light_share": 0.20, "throughput": 240.0}, seed=1)
print(capped.method, capped.n_evals, capped.converged)
print(capped.by_group.round(3))
print(round(sum(v["heavy_share"] for v in capped.best_inputs.values()) * 240.0, 1))
print(capped.predicted, capped.baseline_predicted, capped.improvement)
best = capped.history.loc[capped.history["feasible"], "predicted"].max()
print(round(best, 3))
```

```text
linprog 2 True
    group     variable  value  predicted  baseline_predicted  improvement
0   north  heavy_share   0.50     25.090              22.589        2.501
1   coast  heavy_share   0.35     23.165              22.601        0.564
2  inland  heavy_share   0.05     19.566              21.378       -1.812
216.0
nan nan nan
22.607
```

The figure below shows what the cap costs each site.

![Margin change against baseline under the shared 216 kb/d heavy crude cap: north +2.501 at heavy share 0.50, coast +0.564 at 0.35 and inland -1.812 at 0.05.](../images/ch60_shared_cap_site_cost.png)

The answer is the grid's: north 0.50, coast 0.35 and inland 0.05, which is 120, 84 and 12 kb/d. The solver is exact here. The 3 fits are straight lines in the one lever, so the joint problem is a linear program and logs 2 evaluations, where the grid compared 1,000 combinations. A curved fit would fall back to the search methods from Chapter 113.

Three things are different from the stacked `optimize_inputs` result:

- **The top line is NaN, as before.** The solver maximised the unweighted mean of the 3 site values, 22.607, and that scalar is the best feasible `predicted` in `history`. Their sum, 67.821, is the grid's best total. The mean is still an unweighted mean of $/bbl, so the result's own `predicted`, `baseline_predicted` and `improvement` stay NaN, and a warning says so. Build a volume-weighted figure from `by_group` if that's what you report.
- **`by_group` is the table to read.** It has the same columns as before, one row per site and lever. The `improvement` column shows who pays for the cap: inland loses 1.812 $/bbl against its baseline, because its heavy share falls from 0.30 to the floor.
- **There is no fairness rule.** The search maximises the mean, so the site with the steepest slope takes heavy crude first and the flattest site is pushed to its floor. If inland can't run at 0.05, say so with a higher lower bound in `decision_vars`.

The figure below sets the shared-cap answer beside what the three independent searches asked for.

![Grouped bars of heavy crude in kb/d for north, coast and inland. Independent searches ask for 120 each, 360 in total; optimize_shared under a 216 kb/d cap gives north 120, coast 84 and inland 12.](../images/ch60_shared_heavy_cap.png)

`optimize_shared` refuses a pooled fit, and its shared constraints must be linear dicts. A callable is refused because a callable can't be summed across sites:

```python
# FENCE-60-13
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-13", globals())
try:
    optimize_shared(margin_fit, baseline, {"heavy_share": (0.05, 0.50)},
                    shared_constraints={"coef": {"heavy_share": 1.0}, "ub": 0.90})
except ValueError as err:
    print("ValueError:", err)
```

```text
ValueError: optimize_shared requires a nested fit with per-group models. Pass a fit from workflow().fit_nested(...).
```

## Several responses for one refinery

A planner often cares about more than margin. Diesel sulphur has a limit, and a slate that earns the most may breach it. `optimize_desirability` scores the margin fit and a sulphur fit together, and it takes `group=` for the same reason `optimize_inputs` does: each refinery has its own fits, so each gets its own search.

The block fits a nested sulphur model, builds the two ramps and searches heavy share and throughput once per refinery. Margin should be high (18 to 28 $/bbl) and sulphur low (12 to 24 ppm).

```python
# FENCE-60-14
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-14", globals())
sulphur_formula = formula.replace("margin", "sulphur", 1)
nested_sulphur = workflow().add_formula(sulphur_formula).add_model(linear_reg()) \
    .fit_nested(refinery_data, group_col="refinery", per_group_prep=False)
nested_fits = {"margin": nested_fit, "sulphur": nested_sulphur}
ramps = {"margin": {"goal": "maximize", "low": 18.0, "high": 28.0},
         "sulphur": {"goal": "minimize", "low": 12.0, "high": 24.0}}
dv_two = {"heavy_share": (0.05, 0.55), "throughput": (170.0, 240.0)}
rows = []
for g in nested_fit.group_names:
    r = optimize_desirability(nested_fits, ramps, baseline, dv_two, group=g, seed=1)
    rows.append({"group": g, "heavy_share": round(r.best_inputs["heavy_share"], 3),
                 "throughput": r.best_inputs["throughput"], "desirability": round(r.predicted, 3),
                 "margin": round(r.responses["margin"], 2), "sulphur": round(r.responses["sulphur"], 2)})
print(pd.DataFrame(rows).to_string(index=False))
```

```text
 group  heavy_share  throughput  desirability  margin  sulphur
 north        0.216       240.0         0.509   21.73    15.67
 coast        0.199       240.0         0.527   21.75    15.09
inland        0.152       240.0         0.472   20.61    13.75
```

All 3 sites run at 240 kb/d and differ in how much heavy crude they take. North and coast take about 0.2, inland only 0.15, because inland earns the least from heavy crude and so has the least reason to accept its sulphur. Coast scores highest (0.527) and inland lowest (0.472). The scores are comparable across sites only because the ramps are the same; a ramp in $/bbl is not a volume-weighted total.

The call refuses to guess which site you mean. A nested fit without `group=` raises, since one composite over 3 sites would need a single decision vector for sites that each have their own. An unfitted group names the groups that exist.

```python
# FENCE-60-15
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-15", globals())
for kwargs in ({}, {"group": "gulf"}):
    try:
        optimize_desirability(nested_fits, ramps, baseline, dv_two, seed=1, **kwargs)
    except ValueError as err:
        print("ValueError:", str(err).split(". ")[0])
sulphur_fit = workflow().add_formula(sulphur_formula).add_model(linear_reg()).fit(refinery_data)
pooled = optimize_desirability({"margin": nested_fit, "sulphur": sulphur_fit}, ramps, baseline,
                               dv_two, group="coast", seed=1)
print(round(pooled.predicted, 3), {k: round(v, 2) for k, v in pooled.responses.items()})
```

```text
ValueError: optimize_desirability does not accept a nested fit without group= (response 'margin'): one composite over several groups would need one shared decision vector for groups that each have their own decision
ValueError: response 'margin': group 'gulf' was not fitted
0.527 {'margin': 21.68, 'sulphur': 14.96}
```

The last line shows that `fits` may mix kinds. The margin response is coast's own fit and the sulphur response is the pooled fit, which has no groups. The pooled fit is used unchanged, and the composite lands at 0.527. A pooled fit with `group=` and no nested fit anywhere is refused.

The horizon path takes `group=` as well. Here the horizon is 4 rows of coast's data, and `path_table()` reads like the one in Chapter 110.

```python
# FENCE-60-16
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-16", globals())
coast = refinery_data[refinery_data["refinery"] == "coast"].tail(4)
coast_hz = coast.drop(columns=["margin", "sulphur"]).reset_index(drop=True)
hres = optimize_desirability(nested_fits, ramps, decision_vars=dv_two, new_data=coast_hz,
                             group="coast", reduce="mean", seed=1)
print(hres.path_table().round(3))
print(round(hres.predicted, 3), {k: round(v, 2) for k, v in hres.responses.items()})
```

```text
   .step  heavy_share  throughput  .pred_margin  .pred_sulphur
0      0        0.103       240.0        21.829         12.439
1      1        0.050       240.0        21.879         11.118
2      2        0.211       240.0        22.081         15.279
3      3        0.050       240.0        24.992         12.525
0.661 {'margin': 22.7, 'sulphur': 12.84}
```

Coast keeps throughput at 240 and takes the heavy-share floor of 0.05 in 3 of the 4 months. Only step 2 takes more (0.211), which lifts that month's sulphur to 15.279 ppm. The composite scores the mean of each response over the horizon, so the search can spend its sulphur allowance in one month. As in Chapter 110 the path is not unique: the composite sees only the reduced values, so another seed can give a different path with a similar score.

`scorer=`, `roll_forward=` and `history=` apply on the horizon path with the same rules as `optimize_path`: `scorer` and `roll_forward` may be a single value or a `{response: value}` dictionary. Combinations that can't mean anything raise a `ValueError`.

```python
# FENCE-60-17
__import__("runpy").run_path("textbook/scripts/generate_part11_optim_figures.py")["replay_before"]("textbook/textbook/chapters/60-optimisation-nested-groups.md", "FENCE-60-17", globals())
for kwargs in ({"baseline": baseline, "scorer": "forecast"},
               {"new_data": coast_hz, "roll_forward": {"cost": True}},
               {"new_data": coast_hz, "history": refinery_data.tail(3)}):
    try:
        optimize_desirability(nested_fits, ramps, decision_vars=dv_two, group="coast", seed=1, **kwargs)
    except ValueError as err:
        print("ValueError:", str(err).split(". ")[0])
```

```text
ValueError: scorer='forecast' and roll_forward=True need new_data: a forecast/roll forward needs a horizon frame
ValueError: roll_forward names response(s) ['cost'] that are not in fits (responses: ['margin', 'sulphur'])
ValueError: history= is only used with roll_forward=True
```

A forecast needs a horizon, so `scorer="forecast"` with a `baseline` row is refused. A `roll_forward` dictionary that names a response the call doesn't have is refused, and so is `history=` when no response is rolled. Each message names what to change.

## Summary

- `fit_nested(data, group_col=...)` fits one workflow per site and stores each in `group_fits`. Pass `per_group_prep=False` with a formula workflow.
- `optimize_inputs` on a nested fit with `group=None` runs a full, independent search per site and stacks the results. `by_group` is the tidy table: one row per site and lever.
- `best_inputs` is keyed by site; `history` and `sign_check` gain a `group` column; warnings are tagged with the site name.
- The top-line `predicted`, `baseline_predicted` and `improvement` are NaN on a stacked result, because a mean of per-site margins mixes units. `n_evals` is a sum, `converged` needs every site, and `method` reads `"mixed"` when sites differ. Build totals yourself from `by_group`, weighted by volume.
- Linear per-site fits often agree on the decision and differ only in its value. Curved fits can move the decision itself, as the 3 throughput optima here show.
- `group="coast"` returns one site's plain result. Unknown sites and `group=` on a pooled fit raise `ValueError`.
- `baseline`, `decision_vars` and `fixed` take either one shared value or a `{group: value}` dict that names every site. `optimize_inputs` has no constraint across sites; use `optimize_shared` with a linear `shared_constraints` cap for a shared limit. Its top line is NaN like any stacked result, the unweighted mean it maximised is in `history`, and `by_group` shows who gives way.

Chapter 118 moves from one response to two: margin against diesel sulphur, combined with a desirability score. `optimize_desirability` refuses a nested fit unless you pass `group=` to pick one refinery, so that chapter works with one fit at a time; looping over sites with `group=` is the way to extend it to every refinery.

## Exercises

1. Refit `nested_fit` with `per_group_prep=True` (the default) and confirm from the warning that the formula workflow falls back. Do the per-site coefficients change?
2. Drop the slate constraint and search `dv_slate` on `nested_fit`. Which levers now differ between sites, and why does the slope table from the "Fitting by refinery" section predict the answer?
3. Pass a baseline that contains `"refinery": "north"` to the stacked search. Compare `by_group` with the run in this chapter and explain the result from the way `_optimize_one` drops the group column before it scores a row.
4. Change `site_levers` so inland's cargoes lever is `(3, 8, "integer")`. Which site's answer moves?
5. Extend the shared-cap search so each site also chooses light share from `[0.20, 0.30, 0.40]`, keeping the 0.70 slate budget per site. How many combinations does the brute force now score, and does the heavy allocation change?
6. Weight the shared-cap objective by volume: give north 240 kb/d, coast 200 kb/d and inland 180 kb/d, and maximise total dollars a day. Does the allocation of heavy crude change, and why?
