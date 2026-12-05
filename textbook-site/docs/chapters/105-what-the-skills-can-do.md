# Chapter 186: What the skills can do, and when to use them

Chapter 188 described the skills repository, Chapter 185 showed how to install the skills and phrase a request, and Chapter 187 explained how the skills were checked. This chapter answers a different question: given a modelling task, which skill helps, what does it add that the library's own docstrings do not, and when is a skill the wrong tool? It maps all 28 skills to use cases, runs three requests through the traps the skills steer around, compares the skills with the three other kinds of help in and around py-tidymodels, and reads the measured evidence without stretching it.

Every code block below was run, and its output is printed underneath. The scenarios ran against library HEAD (`e3ab24d9b`), because the textbook tracks HEAD. Each was also run against the skills' pin, `4c363bf`, and the text says where the two differ.

## Learning Objectives

- Find the skill that covers a modelling task, from fitting a model to adding a metric to the library
- Say what a skill adds over the docstrings: traps that span several calls, the order of steps, and facts that hold only at one commit
- Recognise three traps the skills catch that Chapter 185 does not show: lags that cross series, a "univariate" ARIMA with a regressor in it, and permutation importances read in the wrong units
- Choose between calling the library directly, the in-repo `py_skills_ai` package, the standalone skills plugins, and the library repository's own `.claude/skills`
- Read the efficacy results exactly as recorded, and state what they do not show
- State the case against relying on the skills

## Capability map by use case

The skills are split into two plugins (Chapter 188): `pytidymodels-users`, 24 skills for people running models, and `pytidymodels-developers`, 4 skills for people extending the library. The table maps each one to the task it covers. The last column says what the skill adds that the docstring of the function you would call does not. Docstrings describe one function. Most traps live between functions: a split that the next step scores wrongly, a default that a later reader misreads, or a fact that changed between commits.

The entries in the third column come from each skill's Gotchas section. They are the skills' own claims, verified at the pin in the way each gotcha's note states (a signature, an example script, or a run). The three scenarios after the table run three of them here.

| Use case | Skill | What it adds over the docstrings |
|---|---|---|
| Fit a model and read its outputs | `core-workflow` | Data first in `fit(train, formula)`; the `stats` frame's `value` column is not numeric; the test set stays sealed until the user agrees |
| Choose a model type or engine | `model-catalog` | Real argument names across the 72 specs at the pin (`tree_depth`, not `max_depth`; `trees`, not `n_estimators`) and which predict types give intervals |
| Classify, or model time to event | `classification-workflows` | `fit_resamples` scores the default predict type, so `accuracy` came out 0.0 for `logistic_reg` on string labels; `roc_auc` needs probabilities and `positive_class` |
| Preprocess and build features | `recipes-feature-engineering` | `step_log` and other value-changing steps add `<col>_log` and keep the original; a recipe with no formula models the first numeric column; `step_lag` needs `group_by` on a panel |
| Choose predictors | `feature-selection` | Short names (`step_vif`, `step_boruta`) beside long ones (`step_select_*`); selection outside resampling inflates CV; in a seeded test `step_vif` dropped the true driver and kept its near-copy |
| Split and resample | `resampling` | `initial_split` is chronological and ignores `seed`; `lag` must cover the forecast horizon; `audit_resamples` checks it |
| Score and compare forecasts | `yardstick-metrics` | Columns are `metric`/`value`; `mase(train=)` against `rmsse(training_data=)`; `ljung_box` returns NaN at the pin with statsmodels 0.15 |
| Tune one model | `hyperparameter-tuning` | `tune_random(size=)`, with `n=` a deprecated alias; `select_best` returns a dict; the summary column of `show_best` is `mean` |
| Compare many workflows | `model-screening` | `rank_results(metric=)`; `select_best=True` keeps one workflow per model type; nested results have a different shape from `WorkflowSetResults` |
| Forecast one series | `time-series-forecasting` | `y ~ .` on a raw-path model turns every other column into a regressor; `forecast(conf_level=)` is ignored on raw-path models; `step_fourier` must come before `step_date` |
| Forecast many series | `panel-nested-forecasting` | `per_group_prep=True` needs a recipe; `allow_pooled_fallback=True` leaks other groups' rows; a group that fails is dropped from the forecast with one warning |
| Make forecasts add up | `hierarchical-reconciliation` | `HierarchySpec.from_groups(levels=)`, not `group_col=`; `reconcile` without `new_data` is in-sample |
| Backtest on revised data | `vintage-backtesting` | Under the default `future_predictors="unavailable"` the test predictors are blank, so `y ~ x` fails with 0 samples; `outcome_col=` is required |
| Bayesian models | `bayesian-modeling` | Priors are strings; `"half_cauchy(0, 2)"` is a zero-scale prior; `type="predictive"` returns draws, not a band |
| Stack or blend models | `model-ensembles` | `.row` is a position inside a fold and does not label a row of the data; candidates must share one set of folds or they blend wrongly with no error |
| Explain a fitted model | `model-interpretation` | SHAP raises `NotImplementedError` on raw-path time series; raw linear coefficients are per unit, so rank by per-SD coefficient or `|t_stat|` |
| Probe inputs and what-ifs | `sensitivity-analysis` | Default PFI importance is a drop in R squared, a unitless number; a percentage tornado on a 0/1 input to a tree scores it 0 |
| Estimate a treatment effect | `causal-inference` | Meta-learners take a scikit-learn `base_model` where other models take a spec; `causal_forest` needs a multiple of 4 trees; diff-in-diff and IV designs are out of scope |
| Choose input values | `prescriptive-optimisation` | A list in `decision_vars` is a set of levels and a tuple is an interval; the outcome cannot be a lever; raw-path fits are refused |
| Report to stakeholders | `model-storytelling` | The executive summary defaults to the test split, and without `evaluate()` it reports training metrics after a warning |
| Plot results | `visualization-dashboards` | `plot_residuals(split="test")` needs `evaluate()` first; `plot_tune_results` draws a linear axis for a log-scaled penalty |
| Track and register models | `experiment-tracking` | A `file://` store on MLflow 3.18 fails at the next call; registering an identical fit returns the existing version |
| Fair value against a forward curve | `forecast-signals` | A vintage dated after its observation raises `VintageIntegrityError`; `signal_ic`'s `n` counts rows, not independent cohorts |
| Drive the library through MCP | `mcp-server` | Use an absolute interpreter path; HTTP transport needs `MCP_AUTH_TOKEN`; which tools change state |
| Add a model type | `add-parsnip-model` | Edit `py_core/catalog.json` and run the generator; the factory name must equal `model_type`, or the model is skipped silently |
| Add an engine | `add-parsnip-engine` | `hasattr(engine, "fit_raw")` picks the path; `spec.args` is frozen |
| Add a recipe step | `add-recipe-step` | The default selector excludes the outcome; supervised steps declare `is_supervised`; value-changing steps do not overwrite |
| Add a metric | `add-yardstick-metric` | Return a one-row `metric`/`value` frame and keep `**kwargs`; without `register_metric_direction`, `py_tune` and `rank_results` rank a custom metric in opposite orders |

> **Tip:** Use the table as a lookup. When an agent's script uses a package, open the matching skill's Gotchas and check the script against the left side of each line, as Chapter 185 describes.

## Three requests, three traps

Each scenario gives the request a user might type, the skill whose description matches it, the call an agent writes from memory, and the call the skill gives instead. None of the three is among the five traps in Chapter 185.

### Lag features on a store panel

> "Add a one-day lag of sales to my store panel and fit a model on it."

The request names lags and a panel, which matches `recipes-feature-engineering` and `panel-nested-forecasting`. Both list the same gotcha: on stacked data, `step_lag` with no `group_by` shifts the whole frame, so the first row of each store gets the last value of the store above it.

```python
import warnings
import numpy as np
import pandas as pd
from py_recipes import recipe

rng = np.random.default_rng(7)
dates = pd.date_range("2024-01-01", periods=5, freq="D")
panel = pd.DataFrame({
    "date": np.tile(dates, 2),
    "store": np.repeat(["A", "B"], 5),
    "y": np.r_[100 + rng.normal(size=5).round(1), 10 + rng.normal(size=5).round(1)],
})
panel["x"] = rng.normal(size=10).round(2)

def lagged(**kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = recipe("y ~ x", panel).step_lag(["y"], lags=[1], **kw).prep(panel).bake(panel)
    return out["y_lag_1"], [str(w.message)[:60] for w in caught]

pooled, w_pooled = lagged()
grouped, w_grouped = lagged(group_by="store")
show = panel[["store", "y"]].assign(no_group_by=pooled, group_by_store=grouped)
print(show.iloc[3:7].to_string())
print("warnings without group_by:", w_pooled)
print("warnings with group_by:   ", w_grouped)
```

```text
  store     y  no_group_by  group_by_store
3     A  99.1         99.7            99.7
4     A  99.5         99.1            99.1
5     B   9.0         99.5             NaN
6     B  10.1          9.0             9.0
warnings without group_by: ["[step_lag] Datetime column 'date' is not monotonically incre"]
warnings with group_by:    []
```

Row 5 is store B's first day. Without `group_by`, its lag is 99.5, store A's last sales figure, on a series whose level is about 10. With `group_by="store"` it is NaN, which is correct: store B has no earlier day. A model fitted on the first version learns from a value that belongs to another series, and nothing raises.

The only signal is a warning that the date column is not sorted, which is true of any stacked panel. At HEAD that warning fires only for the call without `group_by`. At the pin, `4c363bf`, the same script prints the same table, but the warning fires for both calls, so it does not separate the leaking call from the safe one there. The fix is the same at both commits: pass `group_by`, and with `fit_global` too, where the skill says lags are also computed on the stacked frame.

### A "univariate" ARIMA that is not univariate

> "Fit a seasonal ARIMA to monthly sales and forecast the next six months."

The request names ARIMA and a forecast, which matches `time-series-forecasting`. The frame has a `promo` column beside `date` and `y`. An agent that writes `y ~ .` because it means "the series on its own" gets a regression with ARIMA errors instead. The skill's gotcha says every non-outcome, non-date column becomes a regressor, and that `y ~ date` is the formula for none.

```python
import warnings
import numpy as np
import pandas as pd
from py_parsnip import arima_reg
from py_workflows import Workflow

warnings.filterwarnings("ignore")
rng = np.random.default_rng(3)
n = 96
t = np.arange(n)
df = pd.DataFrame({"date": pd.date_range("2018-01-01", periods=n, freq="MS"),
                   "promo": rng.integers(0, 2, size=n).astype(float)})
df["y"] = 50 + 0.3 * t + 6 * np.sin(2 * np.pi * t / 12) + 4 * df["promo"] + rng.normal(size=n)
train = df.iloc[:84]

spec = arima_reg(non_seasonal_ar=1, seasonal_period=12, seasonal_ar=1)
for formula in ("y ~ .", "y ~ date"):
    wf = Workflow().add_formula(formula).add_model(spec).fit(train)
    coefs = wf.extract_outputs()[1]["variable"].tolist()
    print(f"{formula:<9} exog_vars:", wf.extract_fit_parsnip().fit_data.get("exog_vars"), "| terms:", coefs)
    try:
        fc = wf.forecast(horizon=6)
        print(f"{formula:<9} forecast(horizon=6):", fc.columns.tolist(), len(fc), "rows")
    except ValueError as err:
        print(f"{formula:<9} forecast(horizon=6) ValueError:", str(err)[:90])

wf = Workflow().add_formula("y ~ .").add_model(spec).fit(train)
fc = wf.forecast(new_data=df.iloc[84:][["date", "promo"]])
print("y ~ .     forecast(new_data=future):", len(fc), "rows, first .pred", round(float(fc[".pred"].iloc[0]), 2))
```

```text
y ~ .     exog_vars: ['promo'] | terms: ['intercept', 'promo', 'ar.L1', 'ar.S.L12', 'sigma2']
y ~ .     forecast(horizon=6) ValueError: Exogenous variables ['promo'] not found in new_data. Required: ['promo']
y ~ date  exog_vars: [] | terms: ['intercept', 'ar.L1', 'ar.S.L12', 'sigma2']
y ~ date  forecast(horizon=6): ['date', '.pred'] 6 rows
y ~ .     forecast(new_data=future): 12 rows, first .pred 70.23
```

The fit itself gives no sign of the difference: with warnings recorded instead of ignored, both formulas emit the same single statsmodels frequency warning and nothing about `promo`. `y ~ .` puts `promo` in the coefficient table, and the forecast then needs future values of `promo` that a "next six months" request does not supply. The error at `forecast(horizon=6)` is the loud half of the trap. The quiet half is a model described to the user as univariate that is not. The skill gives both routes: `y ~ date` for a univariate model, or keep the regressor and pass `forecast(new_data=future)` with `date` and every column in `exog_vars`. The pin prints the same five lines.

### Permutation importance in the wrong units

> "Which inputs matter most for this sales model, and by how much?"

The request asks for input importance, which matches `sensitivity-analysis`. "By how much" invites an answer in sales units. The skill's first gotcha says that with `metric` omitted, PFI importance is the estimator's own score, R squared for a regressor: baseline R squared minus R squared after permuting a column. It has no units and can exceed 1.

```python
import warnings
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import Workflow

warnings.filterwarnings("ignore")
rng = np.random.default_rng(11)
n = 400
df = pd.DataFrame({"price": rng.normal(10, 2, n), "temp": rng.normal(20, 5, n),
                   "noise": rng.normal(size=n)})
df["sales"] = 200 - 6 * df["price"] + 1.5 * df["temp"] + rng.normal(0, 4, n)
train, valid = df.iloc[:300], df.iloc[300:]
fit = Workflow().add_formula("sales ~ price + temp + noise").add_model(linear_reg()).fit(train)

def pfi(metric):
    res = fit.sensitivity(valid, method="pfi", target="sales", metric=metric,
                          n_repeats=5, random_state=0)
    return res.scores.set_index("feature")["importance"].round(3).to_dict()

print("metric=None (default):              ", pfi(None))
print("metric='neg_root_mean_squared_error':", pfi("neg_root_mean_squared_error"))
try:
    print("metric='rmse':                       ", pfi("rmse"))
except ValueError as err:
    print("metric='rmse': ValueError:", str(err)[:60])
print("sd of sales in valid:", round(float(valid["sales"].std()), 2))
```

At HEAD:

```text
metric=None (default):               {'price': 1.368, 'temp': 0.491, 'noise': -0.0}
metric='neg_root_mean_squared_error': {'price': 15.387, 'temp': 8.124, 'noise': -0.015}
metric='rmse':                        {'price': 15.387, 'temp': 8.124, 'noise': -0.015}
sd of sales in valid: 16.07
```

At the pin, `4c363bf`, the same script prints:

```text
metric=None (default):               {'price': 1.23, 'temp': 0.425, 'noise': 0.0}
metric='neg_root_mean_squared_error': {'price': 14.451, 'temp': 7.401, 'noise': 0.011}
metric='rmse': ValueError: 'rmse' is not a valid scoring value. Use sklearn.metrics.get
sd of sales in valid: 16.07
```

Read as sales units, the default says that shuffling `price` costs 1.4 units of sales, on an outcome whose standard deviation is 16. It actually costs 15.4 units of RMSE at HEAD. The default number is a loss of R squared, and at 1.368 it is above 1, which only a unitless score can be. Both runs rank the inputs the same way, so the ranking is safe and the magnitude is not, unless `metric` is named.

![Two horizontal bar charts of permutation importance for price, temp and noise at HEAD. With the default metric the bars are 1.368, 0.491 and 0.000 as a drop in R squared. With neg_root_mean_squared_error they are 15.387, 8.124 and -0.015 as a rise in RMSE, next to a note that the standard deviation of sales is 16.07.](../images/ch105_pfi_two_units.png)

Figure: the same `pfi()` calls run at HEAD. The ranking is identical in both panels and the scales differ by a factor of about 11 for `price`.

Two facts differ between the commits. At the pin, `metric="rmse"` raises, because the name is handed to scikit-learn's scorer lookup. At HEAD it is accepted and gives the same numbers as `"neg_root_mean_squared_error"`. The skill records both: it gives the scikit-learn name, which works at both commits, and notes that later versions accept `"rmse"`. The importances themselves also differ between the commits at the same `random_state` (1.23 against 1.368 for `price` by the default metric). The skill does not claim they match, and a report that quotes them should name the commit.

> **Warning:** In all three scenarios the wrong call runs. The panel lag gives a plausible number, the ARIMA fits, and the importances rank correctly. A skill earns its place on traps like these, where nothing fails and the result is still wrong.

## Four kinds of help, and when each fits

There are four places an agent, or a person, can get help with py-tidymodels. They are easy to confuse because three of them are called "skills".

```mermaid
flowchart TD
    Q["What is the job?"] --> A{"One call you know well?"}
    A -- "yes" --> a1["(a) Call the library directly"]
    A -- "no" --> B{"Unattended path that must refuse a leaking split?"}
    B -- "yes" --> b1["(b) py_skills_ai in the library"]
    B -- "no" --> C{"Developing py-tidymodels itself?"}
    C -- "yes" --> d1["(d) Library repo .claude/skills"]
    C -- "no" --> c1["(c) Standalone skills plugins"]
```

The library repository's own `.claude/skills` is a set of process skills for working in that repository. A listing and a search show what is there:

```bash
cd py-tidymodels2/.claude/skills
ls -d */ | wc -l
grep -rlE "py_parsnip|py_recipes|py_rsample|time_series_cv|extract_outputs" . | wc -l
```

```text
92
0
```

There are 92 skill directories, and none of them names `py_parsnip`, `py_recipes`, `py_rsample`, `time_series_cv` or `extract_outputs`. Their descriptions show what they are for: `code-review` ("security, performance, architecture, and testing coverage"), `release` ("version bump, changelog, docs, tests, PR"), `debug-test-failure`, `housekeeping` and `sprint` ("orchestrate a parallel agent sprint with checkpoint persistence"). They are for developing the library and the tooling around it. They teach nothing about fitting a model.

The `py_skills_ai` package ships inside the library. Its README describes five skills, two workflows and three hooks, plus the eval cases that run in process. The next block calls each kind.

```python
from collections import Counter
import py_skills_ai

items = py_skills_ai.list_items()
print(Counter(i["kind"] for i in items))
print(py_skills_ai.run_hook("pit_leak", {"split": "random", "dated": True}))
try:
    py_skills_ai.run_workflow("recipe_tune", frame=None, outcome="y", grid=[{}], prep="full")
except ValueError as err:
    print("recipe_tune(prep='full'):", err)
res = py_skills_ai.run_evals()
print("evals passed/failed:", res["passed"], res["failed"])
```

```text
Counter({'eval': 20, 'skill': 5, 'hook': 3, 'workflow': 2})
{'allow': False, 'reason': 'a random fold on a dated series uses the future as if it were the past'}
recipe_tune(prep='full'): prep on the full frame, including the assessment rows, is refused
evals passed/failed: 20 0
```

The five skills are `vintage_pit_safety`, `mcp_host_usage`, `backtest_pit`, `story_safety` and `interpret_shap_guard`, read with `load_skill`. The workflows, `fit_forecast` and `recipe_tune`, fit `linear_reg` and refuse a random fold on a dated series or a recipe prepped on the full frame before anything is fitted. The hooks, `pit_leak`, `host_guard` and `prep_leak`, are Python functions that return `allow` and a `reason`. Nothing in the repository's `.claude/settings` registers them as Claude Code hooks. The package was not in the skills' first pin (`import py_skills_ai` raised `ModuleNotFoundError` at `4c363bf`); it is at the current pin, `023e909`, where the standalone skills repository's `agentic-search` skill covers it. `recipe_tune` fits one `linear_reg(**config)` per grid config and reports each config's RMSE on the held-out rows in `scores`, with the lowest-RMSE config in `best`.

| | Who it is for | What it costs | What it cannot do |
|---|---|---|---|
| (a) Call py-tidymodels directly | Anyone who knows the library, and any custom or new work | Nothing to install beyond the library; you carry the traps in your head | Warn you about a trap that spans calls; docstrings describe one function at a time |
| (b) `py_skills_ai` in the library | Code or a host that wants a guarded default path: a dated split, a recipe prepped on training rows, a bounded MCP call | Ships with the library at HEAD; runs in process, with no network | Cover more than the five skills, two workflows and three hooks it ships; it is absent at the pin, and Claude Code does not discover it on its own |
| (c) The standalone skills plugins | People asking Claude Code for modelling work (`pytidymodels-users`) or for library extensions (`pytidymodels-developers`) | A plugin install, the library at the pin, and more context per request: the plugin arm's median cost per task was higher (next section) | Run code, enforce anything, or know what changed after the pin |
| (d) The library repo's `.claude/skills` | People developing py-tidymodels itself: reviews, releases, sprints, debugging tests | Nothing beyond a clone of the library repository | Tell you anything about the modelling API; 0 of 92 name the core packages |

Read the table by the job in front of you. For a one-off call you know well, use (a). For an unattended path that must refuse a leaking split, (b) is the only option that actually stops a call, and only for the cases it covers. For an agent writing a modelling script across several packages, (c) is the option built for it, and Chapter 185 shows how to use it. (d) is for when you are changing the library itself. You can use (c) and (d) together in the library repository: one covers what to write, the other how to ship it.

## Measured evidence

The skills repository records its efficacy run in `evals/skills/scores.json`. Each task in `evals/skills/tasks/` was run with no skills (baseline) and with the skills copied into the project (plugin). Chapter 188 explains how a task is checked. This snippet, run from the skills repository root, reads the file and computes the aggregates.

```python
import json
import statistics as st
from pathlib import Path

scores_path = Path("evals/skills/scores.json")
if not scores_path.is_file():
    print("scores.json lives in the skills repository root; this checkout has no evals/skills/scores.json")
    raise SystemExit(0)
s = json.loads(scores_path.read_text())
tasks = sorted(Path("evals/skills/tasks").glob("*.json"))
print("task files:", len(tasks))
for arm, d in s["versions"].items():
    rows = d["per_example"]
    runs = [r["runs"] for r in rows]
    passed = sum(r["pass_rate"] * r["runs"] for r in rows)
    print(f"{arm:<8} tasks={len(rows)} runs/task={set(runs)} total runs={sum(runs)} "
          f"passed={passed:.0f} | median of task medians: cost=${st.median(r['median_cost_usd'] for r in rows):.4f} "
          f"turns={st.median(r['median_turns'] for r in rows)} "
          f"duration={st.median(r['median_duration_ms'] for r in rows) / 1000:.1f}s "
          f"| sum of task-median costs=${sum(r['median_cost_usd'] for r in rows):.2f}")
lift = s["lift"]
print("pass rate baseline/plugin:", lift["baseline_pass_rate"], lift["plugin_pass_rate"])
for m in ("cost_usd", "turns", "duration_ms"):
    d = lift[m]
    print(f"{m:<12} plugin lower on {d['plugin_lower']}/{d['tasks_with_difference']} tasks that differ, "
          f"Wilcoxon p={d['wilcoxon_p']}, lift={d['lift']}")
print("rule:", lift["rule"])
```

```text
task files: 22
baseline tasks=22 runs/task={3} total runs=66 passed=66 | median of task medians: cost=$0.1336 turns=5.0 duration=39.6s | sum of task-median costs=$3.29
plugin   tasks=22 runs/task={3} total runs=66 passed=66 | median of task medians: cost=$0.1797 turns=5.0 duration=30.4s | sum of task-median costs=$4.06
pass rate baseline/plugin: 1.0 1.0
cost_usd     plugin lower on 4/22 tasks that differ, Wilcoxon p=0.006649, lift=False
turns        plugin lower on 6/14 tasks that differ, Wilcoxon p=0.74353, lift=False
duration_ms  plugin lower on 16/22 tasks that differ, Wilcoxon p=0.001262, lift=True
rule: plugin median lower on >=60% of tasks with a difference AND exact Wilcoxon p<0.05
```

Twenty-two tasks, three runs per task per arm, 66 runs per arm.

- **Pass rate: a tie.** Both arms passed all 66 runs. On these tasks the skills did not change whether the agent got the answer right.
- **Cost: the plugin arm cost more.** The median of the per-task median costs was $0.1797 against $0.1336, and the plugin arm was cheaper on only 4 of 22 tasks. Summed over the 22 task medians, that is $4.06 against $3.29. The file's lift rule is not met, and the Wilcoxon p of 0.0066 says the higher cost is not noise.
- **Turns: no difference.** The medians are both 5. Fourteen tasks differed, and the plugin arm used fewer turns on 6 of them, with p = 0.74.
- **Duration: the plugin arm was faster.** The median was 30.4 seconds against 39.6, lower on 16 of 22 tasks, p = 0.0013. This is the only metric that meets the rule.

That supports one sentence: on 22 tasks, agents with the skills were as correct, faster, and more expensive. It does not support "the skills make agents more accurate", because the baseline arm left no room to improve. It does not say how the arms would compare on harder tasks, on more tasks per skill, or with other models.

> **Note:** The per-skill evals in each skill's `evals/evals.json` (84 in all, Chapter 188) are not graded by any script. They are not part of these numbers.

## The case against

The skills have costs and limits, and they are worth stating plainly.

**They describe one commit, and the library has moved on.**

```bash
cd py-tidymodels2
git rev-list --count 4c363bf..HEAD
git merge-base --is-ancestor 4c363bf HEAD; echo "exit=$?"
```

```text
233
exit=1
```

Git counts 233 commits on HEAD that are not in the pin, and the pin is not an ancestor of HEAD. Two of the three scenarios above changed between the commits: the panel-lag warning, and `metric="rmse"` together with the importance values. A skill marks a claim "at 4c363bf" when it knows a claim is stale at HEAD. It cannot mark a change that no one has checked. If you install the library at HEAD, the skills are a guide to an older library.

**The agent still has to run the code.** A skill changes what the agent writes first. It does not execute anything, and it cannot see your data. The trap in the first scenario shows up only in the baked frame, and the one in the third only if someone compares the number with the outcome's spread. Every skill's Workflow ends by asking the agent to run the script and show the output. If that step is skipped, the skill has done half its job.

**The eval is small.** Twenty-two tasks, three runs each, one tie on correctness. The tasks are within reach of an agent without help, so they cannot show a correctness gain. The cost result is the firmest finding, and it runs against the skills.

**Skills are guidance, not enforcement.** Nothing stops an agent from ignoring a gotcha, and nothing checks the code it writes against one. The plugin cannot refuse a leaking split. Of the four options above, only `py_skills_ai`'s workflows refuse a call, and only for the few cases they cover. If a leak would be expensive, check for it in code (`audit_resamples`, a test, a hook you register), and do not rely on the agent having read a line of Markdown.

## Where to go next

- **Chapter 188** describes the skills repository: its layout, the pin, the static checks, and the two kinds of eval.
- **Chapter 185** covers installing the skills, phrasing a request, and five more traps, with output.
- **Chapter 187** explains how the skills were built and verified, including the triage of 415 gaps and the rebuild of the library's notebooks from the skills alone.
- **The showcase notebooks**, in `notebooks/showcase/` in the skills repository, are executed notebooks that together exercise all 28 skills. Each one starts from a plain request, names the skill that loads, shows one gotcha with real output, and ends with a "when to use this skill" table.
- **The skills repository's documentation site** publishes those notebooks on its `showcase.html` page.

## Summary

- All 28 skills map to a use case, from `core-workflow` for a first fit to `add-yardstick-metric` for a new metric. What they add over the docstrings is the traps between calls, the order of steps, and facts tied to one commit.
- Three traps shown here, all of which run without an error: `step_lag` with no `group_by` copying one store's sales into the next store's first lag; `y ~ .` turning a "univariate" ARIMA into a regression on `promo`; and default PFI importances read as sales units when they are a loss of R squared.
- At HEAD, the panel-lag warning fires only for the leaking call, while at the pin it fires for both. `metric="rmse"` in PFI raises at the pin and works at HEAD, and the importance values differ between the commits at the same seed.
- The library repo's `.claude/skills` (92 directories) are process skills for developing the library. `py_skills_ai` (5 skills, 2 workflows, 3 hooks, 20 evals) is the in-library guard. It does not exist at the pin. The standalone plugins are the modelling guidance.
- On 22 tasks with 3 runs per arm, both arms passed every run. The plugin arm was faster (30.4 s against 39.6 s median) and more expensive ($0.1797 against $0.1336 median).
- The skills describe a commit 233 commits behind HEAD, need the agent to run its code, rest on a small eval, and enforce nothing.

## Exercises

1. Re-run the panel-lag scenario with the rows sorted by `date` and then `store`, instead of stacked by store. What does `step_lag` without `group_by` give for store B's first day, and does a warning fire?
2. In the ARIMA scenario, fit `y ~ date + promo` instead of `y ~ .`. Is the coefficient table the same as for `y ~ .`? Which formula would you show a reader, and why?
3. In the PFI scenario, set `metric="r2"` explicitly and compare it with the default. Then fit a `rand_forest` instead of `linear_reg`, and check whether the default still matches `"r2"`.
4. Pick a skill from the capability map whose third column you find surprising. Open its `examples/` folder and find the script that prints the fact.
5. Using `scores.json`, list the tasks where the plugin arm's median cost was lower than the baseline's. Do they have anything in common?
6. Write one `py_skills_ai.run_hook("pit_leak", ...)` event that is allowed and one that is refused, other than the random-fold case above.

7. Chapter 91 notes that `py_skills_ai.load_skill` is singular. Run `hasattr(py_skills_ai, "load_skills")` and confirm the answer.

Runnable deep dives for the in-library pieces: [Chapter 91](160-in-repo-skills-files.md) (skills files), [Chapter 92](161-workflows-and-hooks.md) (workflows and hooks), [Chapter 93](162-evals-and-gen-ai-integration.md) (evals and the narrative guard).
