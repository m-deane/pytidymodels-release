# Chapter 142: Recipes, time series and the limits of sensitivity

The last 6 chapters ran sensitivity on 2 tidy formula fits. A desk's real crack model is rarely that clean. It lags distillate stocks, scales half its inputs and drops the weeks the lags can't fill, or it's an ARIMA forecast with stocks as an exogenous regressor.

Sensitivity still works on both, but you have to tell it which columns are inputs and which history to use. And whatever it prints, it describes the fitted model. Whether the market behaves the same way is a separate argument.

If you act on the result, here's the short version. Name the inputs you care about with `variables=` on any recipe or forecasting fit. A recipe fit already leaves the outcome and the date off its default list; an ARIMA fit doesn't, so name its regressors, pass `perturb="raw"`, and skip the 2-D methods.

Then read every number as "what this model does when this input moves and the others stay put". In a market where cold weather also moves demand and stocks, that can be a fifth of the real move.

If you build the model, the rest of the chapter goes through `PreprocessBridge` and `VariableBinding`, compares baked and raw perturbation on a lag recipe row by row, runs all 10 methods against an `arima_reg` fit, and checks the model's answers against the generator that made the data.

## Learning Objectives

- Resolve user-facing names to baked columns with `PreprocessBridge` and read each `VariableBinding`
- Contrast `perturb="baked"` and `perturb="raw"` on a lag recipe: which columns move, which rows get scored, where the history comes from
- Choose the variables in a sweep with `variables` and `exclude_features`, and read `UnresolvedVariableError`
- Run sensitivity on an `arima_reg` fit and say which methods work with `perturb="raw"` and which raise `IncompatibleMethodError`
- Explain why a sensitivity result describes the model, and use it as a check before a `py_optimize` search

## The scenario

The data are **synthetic**: generated in code from a seeded random number generator, so every number below can be rerun. Nothing here describes a real hub or a real market.

A gasoil crack spread ($/bbl) is modelled weekly at 3 hubs over 120 weeks, from air temperature (deg C), gasoil demand (kb/d), distillate stocks (days of cover), tanker freight ($/t) and Brent ($/bbl). Temp and demand move almost in lockstep (r = -0.974), and the generator adds a premium when stocks are tight and the weather is cold at the same time. The last 36 weeks of each hub are held out.

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg, boost_tree
from py_workflows import workflow

rng = np.random.default_rng(3412)
n_weeks = 120
hub = np.repeat(["nwe", "med", "usgc"], n_weeks)
week = np.tile(pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON"), 3)
season = np.tile(np.cos(2 * np.pi * np.arange(n_weeks) / 52.0), 3)   # 1 in early January
temp = 11.0 - 8.0 * season + rng.normal(0, 2.0, 3 * n_weeks)          # air temperature, deg C
demand = 640.0 - 18.0 * temp + rng.normal(0, 25.0, 3 * n_weeks)       # gasoil demand, kb/d
stocks = 34.0 - 0.012 * (demand - 440.0) + rng.normal(0, 4.0, 3 * n_weeks)  # days of cover
freight = rng.uniform(18.0, 42.0, 3 * n_weeks)                        # tanker freight, $/t
brent = np.tile(82.0 + 8.0 * np.sin(np.arange(n_weeks) / 9.0) + rng.normal(0, 2.0, n_weeks), 3)  # Brent, $/bbl
hub_gap = pd.Series(hub).map({"nwe": 0.0, "med": -1.5, "usgc": 1.0}).to_numpy()
crack = (4.0 + 0.025 * demand - 0.20 * (stocks - 34.0) + 0.06 * freight + 0.08 * brent
         + 0.08 * np.clip(34.0 - stocks, 0, None) * np.clip(12.0 - temp, 0, None)
         + hub_gap + rng.normal(0, 1.0, 3 * n_weeks))                   # gasoil crack, $/bbl
gasoil = pd.DataFrame({"hub": hub, "week": week, "crack": crack, "temp": temp,
                       "demand": demand, "stocks": stocks, "freight": freight, "brent": brent})

cutoff = pd.Timestamp("2024-08-12")                  # last 36 weeks of each hub held out
train, test = gasoil[gasoil["week"] < cutoff], gasoil[gasoil["week"] >= cutoff]
formula = "crack ~ temp + demand + stocks + freight + brent"
lin_fit = workflow().add_formula(formula).add_model(linear_reg()).fit(train)
gbm_fit = (workflow().add_formula(formula)
           .add_model(boost_tree(trees=300, tree_depth=3, learn_rate=0.05, seed=1)
                      .set_mode("regression")).fit(train))
print(gasoil.shape, len(train), len(test))
print(round(gasoil["temp"].corr(gasoil["demand"]), 3))
```

```text
(360, 8) 252 108
-0.974
```

Lags only make sense inside one series, so the recipe work uses the nwe hub alone: 84 training weeks and 36 test weeks.

## One name, several columns

A desk analyst thinks of "stocks" as one input. The model below sees 3 columns built from it: this week's stocks, last week's and the stocks 4 weeks back. It also sees temp, demand, freight and Brent as z-scores, because the recipe normalises them.

```python
from py_recipes import recipe

nwe = gasoil[gasoil["hub"] == "nwe"].drop(columns="hub").reset_index(drop=True)
nwe_train, nwe_test = nwe[nwe["week"] < cutoff], nwe[nwe["week"] >= cutoff]   # 84 / 36 rows
rec = (recipe("crack ~ temp + demand + stocks + freight + brent", nwe_train)
       .step_lag(["stocks"], lags=[1, 4])
       .step_normalize(["temp", "demand", "freight", "brent"])
       .step_naomit())
rfit = workflow().add_recipe(rec).add_model(linear_reg()).fit(nwe_train)
print(len(nwe_train), len(nwe_test))
print(rfit.extract_outputs()[1][["variable", "coefficient"]].round(3))
```

```text
84 36
       variable  coefficient
0     Intercept       37.946
1          temp        0.097
2        demand        3.577
3        stocks       -0.388
4       freight        0.666
5         brent        0.524
6  stocks_lag_1       -0.045
7  stocks_lag_4        0.029
```

The demand coefficient is 3.577 $/bbl per standard deviation of demand, and stocks is -0.388 $/bbl per day of cover. Mixed units like these are why a sensitivity tool can't just shuffle the model matrix and call the result "demand".

`PreprocessBridge` does the translation. It walks the prepared recipe steps and records, for each raw column, every baked column that descends from it. Each record is a `VariableBinding`:

```python
from py_sensitivity import PreprocessBridge, VariableBinding

bridge = PreprocessBridge(rfit)
for b in bridge.resolve_variables():
    print(f"{b.name:8s} {b.baked_columns} history={b.requires_history} steps={b.origin_steps}")
print(bridge.required_history(), bridge.is_time_series(), len(bridge.history_buffer))
print(isinstance(bridge.resolve_variables(["stocks"])[0], VariableBinding))
```

```text
temp     ('temp',) history=False steps=()
demand   ('demand',) history=False steps=()
stocks   ('stocks', 'stocks_lag_1', 'stocks_lag_4') history=True steps=('PreparedStepLag',)
freight  ('freight',) history=False steps=()
brent    ('brent',) history=False steps=()
4 False 84
True
```

Stocks owns 3 baked columns and needs history, because `step_lag` produced 2 of them. `required_history()` is 4, the longest lag. The fit is a regression with a lag recipe, so `is_time_series()` is False.

The history buffer is the 84 training rows the workflow kept. Raw perturbation prepends the last 4 of them to the evaluation rows, so the first test week has a lag to read.

The other fields are `primary_column` (the raw column that gets perturbed) and `is_deterministic` (True only when every descendant is a calendar feature, which `exclude_deterministic=True` drops by default).

The recipe was prepped on 7 columns, and the list has 5. `week` is the date and `crack` is the outcome, so the bridge leaves both out of the default list; you can still name either one with `variables=`. The `py_sensitivity` section of Chapter 157 covers the bridge's internals.

## Baked and raw perturbation

There are 2 ways to perturb an input that runs through a recipe. **Baked** perturbation bakes the evaluation rows once and works on the model matrix. **Raw** perturbation changes the raw column and sends the whole frame back through the recipe every time.

On a formula fit with no lags they give the same answer, which is why the library runs raw as baked there. On a lag recipe they ask different questions. Run PFI both ways:

```python
cols = ["feature", "baked_feature", "importance", "n_samples_used"]
pfi_baked = rfit.sensitivity(nwe_test, method="pfi")
pfi_raw = rfit.sensitivity(nwe_test, method="pfi", perturb="raw")
print(pfi_baked.perturb, pfi_raw.perturb)
print(pfi_baked.scores[cols].round(3).to_string(index=False))
print(pfi_raw.scores[cols].round(3).to_string(index=False))
```

```text
baked raw
feature                    baked_feature  importance  n_samples_used
 demand                           demand       0.889              32
 stocks stocks,stocks_lag_1,stocks_lag_4       0.503              32
freight                          freight       0.040              32
  brent                            brent      -0.001              32
   temp                             temp      -0.006              32
feature baked_feature  importance  n_samples_used
 demand        demand       1.038              36
 stocks        stocks       0.499              36
freight       freight       0.014              36
  brent         brent       0.005              36
   temp          temp      -0.002              36
```

The baked run applies one permutation to all 3 stocks columns at once, so each week's stocks triple travels together to another week. That breaks the link between stocks and crack and keeps each triple intact.

The raw run shuffles the stocks series and rebuilds the lags from the shuffled order. Week 10 gets some other week's stocks, and its `stocks_lag_1` becomes whatever landed in week 9. Both rank demand first and stocks second, and the stocks drop in R squared lands near 0.5 either way.

![Grouped bars of PFI importance for each input on the lag-recipe fit, baked perturbation on 32 weeks against raw perturbation on 36 weeks. Both rank demand first and stocks second, with stocks near 0.5 in each.](../images/ch69_pfi_baked_vs_raw.png)

The two paths agree on the order and on stocks; the demand bar differs by about 0.15.

The row counts need a closer look.

The baked run reports 32 rows because baking 36 test weeks on their own leaves the first 4 with empty lags, and `step_naomit` removes them. The raw run reports 36. Count what each path produces:

```python
print(bridge.bake(nwe_test).shape)
print(bridge.bake_with_history(nwe_test).shape)
print(rfit.predict(nwe_test).shape)
```

```text
(32, 9)
(36, 9)
(36, 1)
```

`rfit.predict` fills the first 4 lags from training history and returns all 36 weeks. `bake_with_history`, the call the raw path uses, does the same. It prepends 4 history rows, bakes, and keeps the rows that came from `nwe_test`. `step_naomit` removes the 4 history rows (their own lags are empty), and all 36 test weeks survive. So the raw PFI above scored every test week, as its `n_samples_used` column says.

You can also hand the bridge your own buffer with `history_buffer=`. It has to hold at least `required_history()` rows:

```python
from py_sensitivity import MissingHistoryBufferError

short = PreprocessBridge(rfit, history_buffer=nwe_train.tail(2))
try:
    short.bake_with_history(nwe_test)
except MissingHistoryBufferError as exc:
    print(short.required_history(), exc)
```

```text
4 history_buffer has 2 rows but this workflow's lag/rolling steps need at least 4.
```

A buffer of 2 rows against a 4-week lag raises before anything is baked, so a short buffer can't cost you test weeks without a sign.

Baked and raw differ most on effect curves. Raw PDP sets stocks to one value in every week, so the lags take that value too: a level of stocks held for a month. Baked PDP moves the `stocks` column with the lags left where they were.

```python
lag1 = rfit.sensitivity(nwe_test, method="pfi", variables=["stocks_lag_1"])
print(lag1.scores[["feature", "baked_feature", "importance"]].round(3).to_string(index=False))

def curve_slope(res):
    c = res.curves
    return round((c["effect"].iloc[-1] - c["effect"].iloc[0])
                 / (c["feature_value"].iloc[-1] - c["feature_value"].iloc[0]), 3)

for p in ("raw", "baked"):
    r = rfit.sensitivity(nwe_test, method="pdp", variables=["stocks"],
                         grid_resolution=6, perturb=p)
    print(p, r.scores["baked_feature"].iloc[0], round(r.scores["importance"].iloc[0], 3),
          curve_slope(r))
```

```text
     feature baked_feature  importance
stocks_lag_1  stocks_lag_1      -0.005
raw stocks 2.246 -0.406
baked stocks,stocks_lag_1,stocks_lag_4 0.803 -0.388
```

`variables=` also takes a baked column name directly. Last week's stocks on its own is worth nothing to this model (-0.005).

The raw curve falls 0.406 $/bbl per day of cover. For most weeks the slope is the sum of the 3 stocks coefficients (-0.388 - 0.045 + 0.029 = -0.404). The first 4 test weeks read some lags from the training buffer, which the sweep doesn't move, and for them the slope is a little different. The baked curve falls 0.388, the coefficient on `stocks` alone. Neither is wrong: one answers "stocks stay at this level for a month", the other "this week's stocks change, history doesn't".

The baked importance of 0.803 is harder to read. The PDP engine draws a separate one-column curve for each baked column, keeps only the `stocks` curve in `curves`, and averages the 3 curves' mean absolute effects into `importance`. That is not a joint partial dependence of the 3 columns moved together; the same is true for any variable that expands into several baked columns, such as dummies. The 2 flat lag curves pull the score down, so it can't be compared with the raw 2.246.

![Partial dependence of the crack on stocks over a 6-point grid for the lag-recipe fit, raw perturbation in blue and baked perturbation in orange; the raw curve falls slightly faster (slope -0.406 against -0.388 $/bbl per day of cover) because the lags move with stocks.](../images/ch69_pdp_raw_vs_baked.png)

> **Tip:** On a lag recipe, use raw perturbation for effect curves and shocks. It moves an input the way a desk thinks about it, in its own units, with its history.

## Choosing the variables

With the date and the outcome off the default list, the shock methods run with no variable arguments. Name a subset with `variables=` when you want one:

```python
shock_cols = ["feature", "importance", "sign_elasticity", "n_samples_used"]
tor = rfit.sensitivity(nwe_test, method="tornado")
print(tor.perturb, tor.metadata["excluded_features"])
print(tor.scores[shock_cols].round(3).to_string(index=False))
tor2 = rfit.sensitivity(nwe_test, method="tornado", variables=["stocks", "temp"])
print(tor2.scores[shock_cols].round(3).to_string(index=False))
```

```text
raw []
feature  importance  sign_elasticity  n_samples_used
 demand       3.021           15.103              36
 stocks       2.723          -13.616              36
  brent       1.386            6.931              36
freight       0.567            2.836              36
   temp       0.025            0.126              36
feature  importance  sign_elasticity  n_samples_used
 stocks       2.723          -13.616              36
   temp       0.025            0.126              36
```

Both work. The tornado shocks each raw column by 10% and rebuilds the baked frame, so a 10% stock draw includes 10% lower lags. Demand tops the tornado at 3.021 $/bbl between the low and high shocks; temp barely registers, because 10% of a deg C mean of 8.2 is under 1 degree.

![Horizontal bars of the tornado gap in $/bbl for each input on the lag-recipe fit: demand 3.02, stocks 2.72, Brent 1.39, freight 0.57 and temp 0.03.](../images/ch69_recipe_tornado.png)

Temp's bar is almost invisible because its 10% shock is a small move in degrees.

I prefer `variables=` on any recipe fit. It names what you meant, so a new column added to the recipe later doesn't slip into the sweep.

A typo raises an error that lists the names it could resolve:

```python
import warnings
from py_sensitivity import UnresolvedVariableError

try:
    rfit.sensitivity(nwe_test, method="pfi", variables=["stock"])
except UnresolvedVariableError as exc:
    print(exc)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    tb = rfit.sensitivity(nwe_test, method="tornado", variables=["demand", "temp"],
                          perturb="baked")
print(tb.perturb, tb.scores[["feature", "importance"]].round(3).values.tolist())
print([str(w.message).split(";")[0] for w in caught if "shock" in str(w.message)])
```

```text
Cannot resolve variable 'stock' to any raw or baked column. Resolvable raw names: ['brent', 'demand', 'freight', 'stocks', 'temp', 'week']
raw [['demand', 3.021], ['temp', 0.025]]
['tornado: shock methods always shock the raw input column and re-bake it through the recipe']
```

The second half of that block asks the tornado for `perturb="baked"`. The shock engines always shock the raw column and rebake it, so they can't honour that request on a recipe fit. They warn, run raw, and say so: the result reads `raw`, with the same 3.021 as before. If you need a shock on the model matrix, you'll have to build it by hand.

## A forecasting model

How the default `perturb` is picked for each kind of fit (the docstring of `sensitivity()` states these rules):

```mermaid
flowchart TD
    A["fit.sensitivity(method, perturb=?)"] --> B{"perturb passed?"}
    B -- yes --> C["that value wins"]
    B -- no --> D{"raw-path time-series fit?"}
    D -- yes --> E{"pdp_2d, ale_2d or h_statistic?"}
    E -- yes --> F["baked: IncompatibleMethodError"]
    E -- no --> G["raw"]
    D -- no --> H["method default: PFI baked"]
```

Now the other kind of model. An ARIMA with one autoregressive term, demand and stocks as exogenous regressors, and the week as its date. Chapter 35 (Time series forecasting) covers the model; here the question is what sensitivity does with it.

```python
import warnings
from py_parsnip import arima_reg
from py_sensitivity import is_time_series_fit, IncompatibleMethodError, SensitivityError

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    afit = (workflow().add_formula("crack ~ week + demand + stocks")
            .add_model(arima_reg(non_seasonal_ar=1, non_seasonal_differences=0,
                                 non_seasonal_ma=0))
            .fit(nwe_train))
abridge = PreprocessBridge(afit)
print(is_time_series_fit(afit), is_time_series_fit(rfit))
print([b.name for b in abridge.resolve_variables()], abridge.has_recipe)
default = afit.sensitivity(nwe_test, method="pfi")
print(default.perturb, default.scores["feature"].tolist())
try:
    afit.sensitivity(nwe_test, method="pfi", perturb="baked")
except SensitivityError as exc:
    print(str(exc).split(" [")[0])
```

```text
True False
['week', 'demand', 'stocks'] False
raw ['demand', 'stocks']
PFI baseline score failed: Cannot convert input
```

`is_time_series_fit` is True because the engine has a raw fitting path. The bridge reads the exogenous regressors and the date from the engine's blueprint, so `week` is on the variable list here.

A raw-path time-series fit defaults to `perturb="raw"` for every method except `pdp_2d`, `ale_2d` and `h_statistic`, so the plain call runs. It scores the 2 exogenous regressors and leaves the week alone, because a datetime column is never a default variable on a fit with no recipe.

Ask for `perturb="baked"` explicitly and it fails. Baked hands the estimator a matrix where the week has become a number, the ARIMA engine can't turn that number back into a date, and the baseline score fails before any shuffle. (The full message also prints the matrix; the block keeps the first line.)

Name the 2 regressors and every raw method runs. The block below passes `perturb="raw"` so the call reads the same on any version, and 8 of the 10 methods run:

```python
rows = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for m in ["pfi", "oat", "tornado", "elasticity", "pdp", "ice", "ale", "morris"]:
        r = afit.sensitivity(nwe_test, method=m, variables=["demand", "stocks"], perturb="raw")
        s = r.scores.set_index("feature")
        rows.append({"method": m, "perturb": r.perturb,
                     "demand": round(s.loc["demand", "importance"], 3),
                     "stocks": round(s.loc["stocks", "importance"], 3),
                     "n_used": int(s["n_samples_used"].iloc[0])})
print(pd.DataFrame(rows).to_string(index=False))
```

```text
    method perturb  demand  stocks  n_used
       pfi     raw   0.892   0.504      36
       oat     raw   2.753   2.727      36
   tornado     raw   2.753   2.727      36
elasticity     raw   0.534   0.529      36
       pdp     raw   2.227   1.666      36
       ice     raw   2.242   1.688      36
       ale     raw   2.171   1.592      36
    morris     raw   8.352   8.815      30
```

Each method perturbs the raw demand or stocks columns of the 36 test weeks and asks the ARIMA for a fresh forecast over the same dates. The importances read the same way as on a regression: PFI in R squared, the shock methods and curves in $/bbl, elasticity unit-free, Morris `mu_star` in $/bbl over each input's full min-to-max range. For Morris, `n_used` is the 30 design points (10 trajectories times 3) rather than rows.

Demand leads on every method except Morris, where stocks edges ahead across the full min-to-max box. Chapter 138 (Screening every input with Morris elementary effects) explains why the box can disagree with methods that stay near the data.

The 2-D methods don't run:

```python
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for m in ["pdp_2d", "ale_2d"]:
        try:
            afit.sensitivity(nwe_test, method=m, pairs=[("demand", "stocks")],
                             variables=["demand", "stocks"])
        except IncompatibleMethodError as exc:
            print(m, type(exc).__name__, str(exc).split(" (")[0])
    base = afit.predict(nwe_test)[".pred"]
    shocked = afit.predict(nwe_test.assign(stocks=nwe_test["stocks"] * 1.1))[".pred"]
print(len(base), round(base.mean(), 3), round((shocked - base).mean(), 3))
```

```text
pdp_2d IncompatibleMethodError pdp_2d needs the baked model matrix, which a raw-path time-series engine cannot predict from
ale_2d IncompatibleMethodError ale_2d needs the baked model matrix, which a raw-path time-series engine cannot predict from
36 25.765 -1.364
```

Both work on the baked matrix, and the ARIMA engine can't predict from one. They raise `IncompatibleMethodError` before any grid is built, and the message says to build the grid by hand.

The last line is the check that the forecast responds at all. Raise stocks 10% across the test window and the mean forecast drops 1.364 $/bbl from 25.765. That's the tornado's high side, built by hand.

![Eight small bar panels, one per method, comparing the demand and stocks scores of the ARIMA fit under raw perturbation; demand leads in every panel except morris, where stocks edges ahead (8.82 against 8.35). Units differ by panel.](../images/ch69_arima_eight_methods.png)

> **Note:** For an interaction on a forecasting fit, build the grid yourself: set demand and stocks to each pair of values on a copy of the test frame, call `afit.predict`, and pivot the means. That's the surface `pdp_2d` builds in Chapter 139 (Finding interactions: 2-D PDP, 2-D ALE and the H-statistic), moved onto the raw path.

Chapter 58 (Explaining models and predictions) mentions that SHAP refuses raw-path engines. The refusal message in `py_interpret/shap_engine.py` points to the call that works here: `fit.sensitivity(test_data, method='pfi', perturb='raw', variables=[...])`, with the regressors named.

![Left: mean crack as temp is set to 4 levels on every test week, for the noise-free generator (black) and the two fits; the fits are close at 0 and 6 deg C and miss the generator's flat top. Right: a 5 deg C drop with other inputs held versus a cold snap where demand and stocks move with temp.](../images/ch69_held_vs_linked.png)

## Sensitivity describes the model

Every number in this Part so far answers one question: what does the fitted model predict when one input moves and the others stay where the data put them? That's a question about a function. With real data, it's the only one you can answer from a sensitivity run.

With synthetic data you can ask the generator too. Set temp to 4 levels on every test week, leave demand and stocks as observed, and compare the noise-free generator mean with both fits:

```python
def generator_mean(df):
    """Noise-free crack from the scenario generator, averaged over rows (hub gap 0)."""
    return (4.0 + 0.025 * df["demand"] - 0.20 * (df["stocks"] - 34.0) + 0.06 * df["freight"]
            + 0.08 * df["brent"]
            + 0.08 * np.clip(34.0 - df["stocks"], 0, None) * np.clip(12.0 - df["temp"], 0, None)
            ).mean()

for t in (0.0, 6.0, 12.0, 18.0):
    d = test.assign(temp=t)
    print(t, round(generator_mean(d), 3), round(lin_fit.predict(d)[".pred"].mean(), 3),
          round(gbm_fit.predict(d)[".pred"].mean(), 3))
```

```text
0.0 26.525 26.791 26.412
6.0 25.504 25.839 25.712
12.0 24.484 24.886 24.32
18.0 24.484 23.933 24.053
```

Columns are temp, generator, linear, boosted.

The generator falls 2.041 $/bbl from 0 to 12 deg C, all of it through the cold-and-tight-stocks premium, then goes flat above 12. The boosted fit stays within 0.21 of it up to 12 deg C and is 0.431 under it at 18. The linear fit draws a straight line and keeps falling another 0.953 above 12, where the generator has nothing.

That's a good result for the boosted fit. But it answers "temp moves, demand doesn't", and in this market demand moves 18 kb/d for every degree. A desk asking "what does a cold week do?" wants both to move:

```python
cold = test.assign(temp=test["temp"] - 5.0)
snap = cold.assign(demand=cold["demand"] + 18.0 * 5.0,
                   stocks=cold["stocks"] - 0.012 * 18.0 * 5.0)
print("generator", round(generator_mean(cold) - generator_mean(test), 3),
      round(generator_mean(snap) - generator_mean(test), 3))
for name, f in (("linear", lin_fit), ("boosted", gbm_fit)):
    p0 = f.predict(test)[".pred"].mean()
    print(name, round(f.predict(cold)[".pred"].mean() - p0, 3),
          round(f.predict(snap)[".pred"].mean() - p0, 3))
print(int((snap["demand"] > train["demand"].max()).sum()), round(train["demand"].max(), 1),
      round(snap["demand"].max(), 1))
```

```text
generator 0.774 3.77
linear 0.794 3.018
boosted 0.458 2.298
38 636.2 767.8
```

A 5-degree drop with everything else held adds 0.774 $/bbl in the generator. The cold snap, with demand up 90 kb/d and stocks down 1.08 days as the generator links them, adds 3.77. Any one-input sensitivity method reports something like the first number; the market delivers the second.

The fits miss the second number by different amounts and for different reasons.

The linear fit gets 3.018: its straight-line slopes on demand, stocks and temp add up to most of the move. The boosted fit gets 2.298 because 38 of the 108 shifted weeks push demand past the training maximum of 636.2 kb/d, and trees go flat outside their data. That's the extrapolation problem from Chapter 119 (Refusals, extrapolation and what an optimum means), arriving through a scenario.

The formula decides what any sensitivity method can say. Drop temp and its share moves to demand:

```python
short_fit = (workflow().add_formula("crack ~ demand + stocks + freight + brent")
             .add_model(linear_reg()).fit(train))
for name, f in (("with temp", lin_fit), ("without temp", short_fit)):
    s = f.sensitivity(test, method="pfi").scores
    print(name, s[["feature", "importance"]].round(3).values.tolist())
```

```text
with temp [['demand', 0.432], ['stocks', 0.389], ['temp', 0.091], ['freight', 0.01], ['brent', 0.006]]
without temp [['demand', 0.802], ['stocks', 0.384], ['freight', 0.01], ['brent', 0.005]]
```

Demand's importance nearly doubles, from 0.432 to 0.802. Each number correctly describes its own model, and Chapter 141 (Comparing sensitivity across models, workflow sets and groups) runs the same comparison across a workflow set.

> **Coming from R?** The same point runs through the interpretable machine learning literature (Molnar's book says it plainly): PDP, ALE and permutation importance explain the model's behaviour, and causal readings need a causal argument. `DALEX` and `iml` make no causal claim either.

## Using sensitivity before py_optimize

Part XI searched fitted models for the best inputs. Chapter 110 (Choosing inputs for a fitted model) set up the search, and Chapter 119 made the case that prediction is not intervention. Sensitivity sits between the 2: run it on the fit before you hand the fit to `optimize_inputs`.

| Before a search, check | Method | What a bad answer looks like |
|---|---|---|
| The lever matters in the fit | PFI with `variables=` | importance near 0, as `stocks_lag_1` was |
| Its curve is the shape you expect | PDP or ALE, raw on lag recipes | a straight line where the physics bends |
| The response is the same across rows | ICE spread | wide spread means one recommendation won't fit every week |
| The bounds stay near the data | Morris box vs training range | corners no training week visited |
| The lever moves alone in the market | your own argument | the cold snap: 0.774 held, 3.77 linked |

`optimize_inputs` refuses raw-path forecast fits like `afit` outright. Sensitivity runs on them with `variables=` and `perturb="raw"`, so on a forecasting desk it's the main tool for reading the model, and a scenario forecast built by hand is the way to test a plan.

The last row of the table has no function, the same as in Chapter 119. Sensitivity shows how the model responds. Whether the market responds the same way needs knowledge of the market.

## Summary

- `PreprocessBridge(fit)` maps each raw name to a `VariableBinding`: its `baked_columns`, `primary_column`, `requires_history` and `origin_steps`. On the nwe lag recipe, stocks owns 3 columns and `required_history()` is 4.
- Baked PFI shuffles a binding's baked columns with one permutation; raw PFI shuffles the raw series and rebuilds the lags. Both rank demand then stocks here (0.889 and 0.503 baked, 1.038 and 0.499 raw).
- On a lag-then-`step_naomit` recipe, raw perturbation scores all 36 weeks and baked scores 32, and `n_samples_used` reports each count. A `history_buffer` shorter than `required_history()` raises `MissingHistoryBufferError`.
- Raw PDP on stocks has slope -0.406 (close to the sum of all 3 stocks coefficients); baked has -0.388 (this week only), and baked `importance` averages per-column curves. The shock methods always shock the raw column, and on a recipe fit they report `raw` even when you ask for `baked`.
- The default variable list leaves out the recipe outcome and the date; name a subset with `variables=` so a column added to the recipe later doesn't slip into the sweep.
- On `arima_reg`, name the regressors and pass `perturb="raw"`: pfi, oat, tornado, elasticity, pdp, ice, ale and morris run; pdp_2d and ale_2d raise `IncompatibleMethodError`.
- Sensitivity holds the other inputs where the data put them. A 5-degree drop adds 0.774 $/bbl in the generator; a cold snap that moves demand and stocks with it adds 3.77.

## Exercises

1. Add `step_rolling(["demand"], windows=[4], stats=["mean"])` to `rec` and print the bindings again. Which steps appear in `origin_steps` for demand, and what does `required_history()` return?
2. Remove `step_naomit()` from the recipe, refit, and compare `bridge.bake(nwe_test).shape` and `bridge.bake_with_history(nwe_test).shape` with the versions above. Which path now keeps weeks with empty lags? Read `bake_with_history` in `py_sensitivity/preprocess.py` to explain the answer.
3. Write the hand-built 2-D grid from the Note in the forecasting section: 5 values each of demand and stocks from the nwe test range, `afit.predict` on each copy, and a pivot of the mean forecasts. Is there an interaction in the ARIMA fit, and should there be?
4. Rerun the generator comparison with stocks instead of temp, setting stocks to 25, 30, 35 and 40 days of cover. Where do the linear and boosted fits differ most from the generator, and how does that relate to the 34-day threshold in the premium?
5. Build a "cold snap" tornado: a function that shocks temp by -5 and +5 deg C and moves demand and stocks with it, as in the `snap` frame. Compare its high-minus-low gap for both fits with the tornado importance for temp alone.
6. Fit the nested per-hub linear workflow from Chapter 141 and run elasticity on it with `variables=["demand", "stocks"]`. Which hub's numbers would you trust least for a `py_optimize` search, and why?
