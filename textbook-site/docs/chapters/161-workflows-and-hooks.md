# Chapter 92: Workflows and Hooks in `py_skills_ai`

A skill tells a host what to do. A hook decides, in code, whether a proposed call is allowed. A workflow does the safe version of a common job. `py_skills_ai` ships two workflows (`fit_forecast`, `recipe_tune`) and three hooks (`pit_leak`, `host_guard`, `prep_leak`). All five are plain Python, run offline and call no model.

This chapter runs each one, shows what it refuses, and says plainly how small they are. Skills files are in Chapter 91; the eval cases that test all of this are in Chapter 93.

## Learning Objectives

- Run `fit_forecast` and `recipe_tune` through `run_workflow` and read their results
- Trigger each workflow's refusal and read the reason
- Call each hook through `run_hook` with allowed and refused events
- Build a blanked vintage with `blank_after_as_of`
- Explain why these checks sit before a fit instead of after it
- State the limits: these are narrow guards, not a general policy engine

## The contract

Every hook takes an event (a dict) and returns `{"allow": bool, "reason": str}`. `run_hook(name, event)` raises `ValueError` for an unknown hook and for a hook that returns anything else. A workflow returns a dict and raises `ValueError` for a refused case before it fits anything.

```mermaid
flowchart LR
    A["Host proposes a call"] --> B{"run_hook(name, event)"}
    B -->|"allow false, with a reason"| C["Refuse before any fit"]
    B -->|"allow true"| D["run_workflow(name, ...)"]
    D --> E["fit_forecast or recipe_tune"]
    E --> F["Result dict"]
```

## `fit_forecast`: hold out the last horizon

`fit_forecast(frame, horizon, date_column, outcome, split="temporal")` sorts by date, trains a `linear_reg` on every row except the last `horizon`, and returns the fit with the formula it built. `horizon` must be an integer from 1 to 12. The formula uses every numeric column except the outcome and date. A random split on a dated series is refused through `pit_leak` before any fit.

```python
import numpy as np
import pandas as pd

import py_skills_ai

rng = np.random.default_rng(7)
n = 48
frame = pd.DataFrame({
    "date": pd.date_range("2022-01-01", periods=n, freq="MS"),
    "price": rng.normal(10, 1, n),
})
frame["sales"] = 50 - 2 * frame["price"] + rng.normal(0, 1, n)

out = py_skills_ai.run_workflow(
    "fit_forecast", frame=frame, horizon=6, date_column="date", outcome="sales"
)
print(out["formula"], "| train rows:", out["train_rows"], "| holdout rows:", out["holdout_rows"])

holdout = frame.sort_values("date").iloc[-6:]
pred = out["fit"].predict(holdout)[".pred"].to_numpy()
rmse = float(np.sqrt(np.mean((holdout["sales"].to_numpy() - pred) ** 2)))
print("holdout rmse:", round(rmse, 4))

for kwargs in [{"split": "random"}, {"horizon": 13}, {"outcome": "missing"}]:
    call = dict(frame=frame, horizon=6, date_column="date", outcome="sales") | kwargs
    try:
        py_skills_ai.run_workflow("fit_forecast", **call)
    except ValueError as error:
        print(kwargs, "->", error)
```

```text
sales ~ price | train rows: 42 | holdout rows: 6
holdout rmse: 0.5323
{'split': 'random'} -> a random fold on a dated series uses the future as if it were the past
{'horizon': 13} -> horizon must be an integer from 1 to 12
{'outcome': 'missing'} -> frame must contain the date column and the outcome
```

The holdout rows are never in the training frame, so the RMSE above is a real out-of-sample number on seeded synthetic data. It says nothing about your data. The workflow fits one model type with default settings; it is a safe starting point, not a forecasting method.

## `recipe_tune`: tune on the training rows, score on the rest

`recipe_tune(frame, outcome, grid, folds=3, prep="train")` holds out the last `len(frame) // folds` rows as assessment rows, builds a recipe on the training rows only, fits one `linear_reg(**config)` per grid entry and scores each on the held-out rows. The grid must have 1 to 8 configs, and each key must be a `linear_reg` argument. `prep="full"` is refused, because a recipe prepped on the full frame has seen the assessment rows.

```python
import numpy as np
import pandas as pd

import py_skills_ai

rng = np.random.default_rng(7)
n = 48
frame = pd.DataFrame({"price": rng.normal(10, 1, n), "promo": rng.integers(0, 2, n).astype(float)})
frame["sales"] = 50 - 2 * frame["price"] + 3 * frame["promo"] + rng.normal(0, 1, n)

grid = [{"penalty": 0.0}, {"penalty": 0.1, "mixture": 1.0}, {"penalty": 1.0, "mixture": 0.0}]
result = py_skills_ai.run_workflow("recipe_tune", frame=frame, outcome="sales", grid=grid)
print(result["formula"], "| train rows:", result["train_rows"])
print(result["scores"].round(4).to_string(index=False))
print("best:", result["best"])

for label, kwargs in [
    ("prep on the full frame", {"prep": "full"}),
    ("unknown grid key", {"grid": [{"trees": 10}]}),
    ("folds out of range", {"folds": 5}),
]:
    call = dict(frame=frame, outcome="sales", grid=grid) | kwargs
    try:
        py_skills_ai.run_workflow("recipe_tune", **call)
    except ValueError as error:
        print(label, "->", error)
```

```text
sales ~ price + promo | train rows: 32
 config   rmse  n_assess
      0 0.5990        16
      1 0.6560        16
      2 0.6311        16
best: {'penalty': 0.0}
prep on the full frame -> prep on the full frame, including the assessment rows, is refused
unknown grid key -> grid keys ['trees'] are not linear_reg arguments; use ['intercept', 'mixture', 'penalty']
folds out of range -> folds must be an integer from 1 to 3
```

The "best" config is the one with the lowest assessment RMSE, with ties going to the earlier config. With 16 assessment rows and differences of a few hundredths, the choice between these three configs is noise. The workflow reports the numbers and does not claim otherwise. A real tuning job would use `tune_grid` with resamples (Chapter 20).

## The three hooks

### `pit_leak`: no future revision, no shuffled folds

`pit_leak` refuses a shuffled split on a dated series, a `known_in_advance` name that is the outcome, date, as-of or group column, a `data_vintage` after the `observation_date`, and a `revision_date` after the `as_of` date. Mixed timezone-aware and naive dates are refused too.

```python
import py_skills_ai

events = {
    "random fold, dated series": {"split": "random", "dated": True},
    "temporal split": {"split": "temporal", "dated": True},
    "vfold, dated series": {"split": "vfold", "dated": True},
    "outcome named known in advance": {"known_in_advance": ["sales"], "outcome": "sales"},
    "revision after as-of": {"as_of": "2024-03-01", "revision_date": "2024-04-01"},
    "revision before as-of": {"as_of": "2024-03-01", "revision_date": "2024-02-01"},
    "naive vs aware dates": {"as_of": "2024-03-01", "revision_date": "2024-02-01T00:00:00+00:00"},
}
for label, event in events.items():
    decision = py_skills_ai.run_hook("pit_leak", event)
    print(f"{label:32s} allow={decision['allow']!s:5s} {decision['reason']}")
```

```text
random fold, dated series        allow=False a random fold on a dated series uses the future as if it were the past
temporal split                   allow=True  no future revision was offered
vfold, dated series              allow=False a vfold fold on a dated series uses the future as if it were the past
outcome named known in advance   allow=False sales cannot be known in advance
revision after as-of             allow=False a revision dated after the as-of date cannot be a predictor
revision before as-of            allow=True  the revision is visible at the as-of date
naive vs aware dates             allow=False revision_date and as_of must both be timezone-aware or both be naive
```

`blank_after_as_of(frame, as_of, date_column="date", value_column="y")` is the matching data step: it builds an in-memory vintage frame with `py_backtest.create_vintage_data` (two revisions, seed 1) and sets every column except the date and `as_of_date` to missing on rows published after `as_of`.

```python
import pandas as pd

from py_skills_ai.hooks.pit_leak import blank_after_as_of

frame = pd.DataFrame({
    "date": pd.date_range("2024-01-01", periods=6, freq="MS"),
    "y": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
    "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
})
vintage = blank_after_as_of(frame, as_of="2024-03-15", date_column="date", value_column="y")
cutoff = pd.Timestamp("2024-03-15")
later = vintage["as_of_date"] > cutoff
print("rows:", len(vintage), "| published after the as-of date:", int(later.sum()))
print("blanked y on those rows:", int(vintage.loc[later, "y"].isna().sum()))
print("blanked y on earlier rows:", int(vintage.loc[~later, "y"].isna().sum()))
```

```text
rows: 12 | published after the as-of date: 7
blanked y on those rows: 7
blanked y on earlier rows: 0
```

### `host_guard`: a bounded catalogue call

`host_guard` allows an event only when it names a `tool` (a non-empty string) and a `limit` that is an integer from 1 to 500 (default 1). It refuses secret-like keys (`api_key`, `token`, `password`, `authorization` and the other names in its set), callable keys and values, and any mention of "Ask Omega".

```python
import py_skills_ai

events = {
    "bounded catalogue call": {"tool": "list_models", "limit": 5},
    "password key": {"tool": "list_models", "password": "x"},
    "nested api key": {"tool": "list_models", "options": {"api-key": "x"}},
    "limit too large": {"tool": "list_models", "limit": 5000},
    "boolean limit": {"tool": "list_models", "limit": True},
    "no tool": {"limit": 5},
    "Ask Omega mention": {"tool": "ask omega"},
}
for label, event in events.items():
    decision = py_skills_ai.run_hook("host_guard", event)
    print(f"{label:24s} allow={decision['allow']!s:5s} {decision['reason']}")
```

```text
bounded catalogue call   allow=True  bounded catalog call
password key             allow=False password is not accepted
nested api key           allow=False api-key is not accepted
limit too large          allow=False limit must be an integer from 1 to 500
boolean limit            allow=False limit must be an integer from 1 to 500
no tool                  allow=False a catalog event names a tool
Ask Omega mention        allow=False Ask Omega is not a tool on this server
```

This is a keyword filter. A secret under a key name it does not know passes. It is a first line against pasting credentials into a catalogue call, not a secret scanner.

### `prep_leak`: prepare on the training slice only

`prep_leak` refuses full-frame prep (`prep="full"`), `prep_rows` greater than `train_rows`, a scale step (`normalize`, `center`, `scale`) whose columns include the outcome, and a `lag` step with a zero or negative lag.

```python
import py_skills_ai

events = {
    "prep on the training rows": {"prep_rows": 160, "train_rows": 160},
    "prep one row too many": {"prep_rows": 161, "train_rows": 160},
    "full-frame prep": {"prep": "full"},
    "normalize the outcome": {"step": "normalize", "outcome": "sales", "columns": ["price", "sales"]},
    "lag of zero": {"step": "lag", "lags": [0, 1]},
    "positive lags": {"step": "lag", "lags": [1, 7]},
}
for label, event in events.items():
    decision = py_skills_ai.run_hook("prep_leak", event)
    print(f"{label:26s} allow={decision['allow']!s:5s} {decision['reason']}")
```

```text
prep on the training rows  allow=True  prep stays on the training rows
prep one row too many      allow=False prep rows include rows past the training slice
full-frame prep            allow=False prep on the full frame, including rows past the training slice, is refused
normalize the outcome      allow=False sales is the outcome and cannot be scaled with the predictors
lag of zero                allow=False a lag must be a positive integer; zero or a negative lag reads the current row or a later one
positive lags              allow=True  prep stays on the training rows
```

## Why guard before the fit

All three hooks look at the proposed call, not at a fitted model. A leak found after a fit means a score you already looked at; a refusal before the fit costs nothing. The hooks also give an agent host something it can call as a tool-use gate, because each decision is a dict with a reason the model can read.

## Dashboard

None. The dashboard does not call `py_skills_ai`. It has its own leakage protections (for example, tuning folds built from training rows only, as CLAUDE.md records), but they are separate code, and none of the hooks here run inside it.

## When to use it, pros and cons

| Use these when | Do not rely on them when |
|----------------|--------------------------|
| An agent or script proposes splits, prep or catalogue calls and you want a cheap, explainable refusal | You need a general policy engine: the rules are fixed and few |
| You want regression tests for leakage rules (Chapter 93) | You need to detect secrets in arbitrary text: `host_guard` matches key names |
| You want a reference for what a guard looks like | You need models other than `linear_reg`: both workflows fit only that |

Pros: offline, deterministic, readable reasons, covered by 20 eval cases. Cons: narrow coverage, rules are hard-coded, workflows are small templates (`fit_forecast` takes numeric columns only; `recipe_tune` takes at most eight configs and three folds).

## Exercises

1. Call `pit_leak` with a `known_in_advance` list that includes the date column. What reason comes back?
2. Add a numeric column called `target_next` that equals the outcome shifted one row ahead. Run `fit_forecast` and explain what the hooks did not catch.
3. Write a `host_guard` event with a credential under a key name the hook does not list, and confirm it passes. What would you change?
4. Change `recipe_tune`'s `folds` to 1 and describe the assessment window it creates.
