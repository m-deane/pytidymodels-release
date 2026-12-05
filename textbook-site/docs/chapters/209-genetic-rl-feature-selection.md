# Chapter 79: Genetic Algorithm Feature Selection with a Learned Mutation Policy (`StepSelectGeneticRL`)

Chapter 78 selects features with a genetic algorithm (GA) whose mutation is a uniform random bit flip. `StepSelectGeneticRL` keeps that GA and replaces the bit flip with a small neural policy, trained with offline reinforcement learning on the transitions the GA records while it evolves. This chapter explains how the step works, how to run and inspect it, what it guards against, and what it did and did not do in the tests run for this page.

## Learning Objectives

- Describe how `StepSelectGeneticRL` composes a `StepSelectGeneticAlgorithm` with a policy network, a replay buffer and an offline trainer
- Run the step with `ga_config=` or a pre-built `ga_step=`, with and without training
- Read the fitted policy, replay buffer and feature-importance signal
- Choose between the `cql`, `iql` and `bc` trainers and know when training can change the selection
- Know the limits of the v1 implementation, so a result is not over-read
- Find the step in the React dashboard and know when it is not runnable

## What the step is

`StepSelectGeneticRL` is a composition wrapper. The source file (`py_recipes/steps/genetic_rl_selection.py`) describes the design:

1. It builds or clones a `StepSelectGeneticAlgorithm` (the GA from Chapter 78) and attaches a **mutation policy** to it through a post-init hook. Selection, crossover, elitism, constraints, cross-validated fitness and ensembling are unchanged.
2. While the GA evolves, a callback records each mutation as a **transition** in a `ReplayBuffer`.
3. A static **feature-importance vector** (permutation importance or mean absolute SHAP value on a quick `LinearRegression` surrogate) is computed once before evolution and given to the policy as an input.
4. After the GA finishes, an **offline trainer** (`cql`, `iql` or `bc`) updates the policy on the buffer.
5. Optionally (`rl_online_train=True`) the GA is run a second time with the trained policy.

The policy is `MLPPolicy` (`py_recipes/rl/policies/mlp.py`), a per-feature multilayer perceptron with weights shared across features. For each feature it reads six values: the current bit, the constraint penalty, the cached importance, generation progress, population diversity and the mutation rate. It returns a flip logit. Sharing weights makes the policy independent of the number of features.

The step is a normal recipe step (`recipe(...).step_select_genetic_rl(...)`), is supervised (it needs the outcome in `prep`), and exposes `prep` / `bake` plus three accessors: `get_selected_features()`, `get_policy()` and `get_replay_buffer()`.

## Requirements

| Need | Detail |
|---|---|
| PyTorch | Needed when `rl_offline_train=True` (the default) or `rl_online_train=True`. Install with `pip install "py-tidymodels[rl]"` or `pip install torch`. The code raises `ImportError` with that hint when torch is missing and training is requested. |
| No torch | Set both training flags to `False`. The source then falls back to the vanilla GA when torch is absent. |
| Outcome | Passed inside `ga_config` (or the pre-built GA step), not as a separate argument. `ga_config` must include `outcome` and `model`. |
| `n_jobs` | The wrapped GA must use `n_jobs=1` while RL training is on. |

The examples below ran with PyTorch 2.15 (CPU build). The blocks share one session and run in order.

## A first run

The data has twelve predictors. Only `x1`, `x2` and `x3` drive the outcome, so we know the right answer. The GA settings are deliberately small so the chapter runs in seconds; Chapter 78 covers realistic settings, and it also explains why a time-ordered series should use `cv_type="timeseries"` (the default) and not the shuffled `kfold` used here for independent rows.

```python
import warnings
warnings.filterwarnings("ignore")      # keep the page output readable
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes.steps.genetic_selection import StepSelectGeneticAlgorithm
from py_recipes.steps.genetic_rl_selection import StepSelectGeneticRL, step_select_genetic_rl

rng = np.random.default_rng(0)
n = 200
df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(1, 13)})
df["y"] = 2.0 * df["x1"] - 1.5 * df["x2"] + 1.0 * df["x3"] + rng.normal(scale=0.5, size=n)
truth = {"x1", "x2", "x3"}              # the only three predictors that drive y

def ga_config(seed):
    return dict(outcome="y", model=linear_reg(), population_size=16, generations=8,
                cv_folds=3, cv_type="kfold", random_state=seed)

print(df.shape, "columns:", list(df.columns))
```

Output:

```text
(200, 13) columns: ['x1', 'x2', 'x3', 'x4', 'x5', 'x6', 'x7', 'x8', 'x9', 'x10', 'x11', 'x12', 'y']
```


First the plain GA from Chapter 78, as the reference point:

```python
plain = StepSelectGeneticAlgorithm(**ga_config(0)).prep(df)
print("plain GA   :", plain.get_selected_features())
```

Output:

```text
plain GA   : ['x1', 'x2', 'x3', 'x4', 'x10', 'x11', 'x12']
```


Now the same GA with the learned mutation policy. `rl_offline_epochs=5` keeps the training short:

```python
rl = StepSelectGeneticRL(ga_config=ga_config(0), rl_offline_epochs=5).prep(df)
print("GA + RL    :", rl.get_selected_features())
print("baked cols :", rl.bake(df).columns.tolist())
```

Output:

```text
GA + RL    : ['x1', 'x2', 'x3', 'x10', 'x11', 'x12']
baked cols : ['y', 'x1', 'x2', 'x3', 'x10', 'x11', 'x12']
```


Both runs keep all three true predictors. The two selections are not identical: the RL step's mutation is not the same operator as the GA's uniform bit flip, so the search follows a different path even with the same seed. `bake` returns the outcome plus the selected columns.

## Reading the result

After `prep`, the fitted step keeps the policy, the replay buffer and the importance signal:

```python
print("policy        :", type(rl.get_policy()).__name__)
print("replay buffer :", len(rl.get_replay_buffer()), "transitions")
print("importance    :", {c: float(round(v, 2)) for c, v in zip([c for c in df.columns if c != "y"], rl._importance_vector)})
t = rl.get_replay_buffer()[0]
print("one transition:", sorted(t.state.keys()), "| reward =", t.reward)
```

Output:

```text
policy        : MLPPolicy
replay buffer : 128 transitions
importance    : {'x1': 1.0199999809265137, 'x2': 0.6299999952316284, 'x3': 0.2800000011920929, 'x4': -0.0, 'x5': 0.0, 'x6': -0.0, 'x7': 0.0, 'x8': -0.0, 'x9': 0.0, 'x10': 0.0, 'x11': 0.0, 'x12': 0.0}
one transition: ['chromosome', 'diversity_index', 'feature_importance', 'generation', 'generation_progress', 'mutation_rate', 'per_feature_penalties'] | reward = 0.0
```


- The buffer holds 128 transitions, one per recorded mutation. Each stores the parent chromosome, the mutation rate, the generation, the diversity index and the importance vector.
- **`reward = 0.0`.** In v1 the reward is not known at mutation time and is stored as `0.0` (the comment in the source says a later release could backfill it after fitness evaluation). The policy therefore learns regularities in which bits get flipped, not a signal of which flips improved fitness. Keep this in mind when reading any result.
- The importance vector is stored on the private attribute `_importance_vector`. There is no public accessor for it (the public accessors are the three listed above), so treat that attribute as an implementation detail that can change.
- The permutation importance ranks `x1 > x2 > x3` and puts roughly zero on the nine noise columns, which matches how the data were built.

## Parameters

`step_select_genetic_rl` takes only keyword arguments. Signature and defaults were read from the source.

| Parameter | Default | Meaning |
|---|---|---|
| `ga_step` | `None` | A pre-built `StepSelectGeneticAlgorithm`. Exclusive with `ga_config`. |
| `ga_config` | `{}` | Keyword arguments for `StepSelectGeneticAlgorithm`. Must include `outcome` and `model`. |
| `rl_policy_class` | `"MLPPolicy"` | The only value accepted in v1. |
| `rl_policy_config` | `{}` | Keyword arguments for `MLPPolicy` (default `hidden_dims=(32, 16)`). |
| `rl_offline_algorithm` | `"cql"` | `"cql"`, `"iql"` or `"bc"`. |
| `rl_offline_train` | `True` | Train the policy on the buffer after the GA finishes. |
| `rl_offline_epochs` | `50` | Offline training epochs. |
| `rl_offline_batch_size` | `32` | Offline training batch size. |
| `rl_replay_buffer_size` | `10_000` | Maximum transitions kept (first in, first out). |
| `rl_cql_alpha` | `1.0` | Conservative-Q penalty weight (CQL only). |
| `rl_iql_expectile`, `rl_iql_temperature` | `0.7`, `3.0` | IQL only. |
| `rl_online_train` | `False` | Re-run the GA with the trained policy after offline training. |
| `rl_importance_method` | `"permutation"` | `"permutation"`, `"shap"` or `"none"`. |
| `rl_importance_refresh_every` | `1` | Reserved. The source says it has no effect in v1: importance is always computed once. |
| `rl_seed` | `42` | Seed for the policy network's torch initialisation. |

Everything about the search itself (population, generations, CV, constraints, costs, NSGA-II) lives in the wrapped GA's configuration. The dashboard's catalogue lists 23 parameters on the plain GA step and 16 on this one.

## Offline algorithms and when training matters

```python
for algo in ("cql", "iql", "bc"):
    s = StepSelectGeneticRL(ga_config=ga_config(0), rl_offline_algorithm=algo,
                            rl_offline_epochs=5).prep(df)
    print(f"{algo:>3} offline only:", s.get_selected_features())
s = StepSelectGeneticRL(ga_config=ga_config(0), rl_offline_epochs=5, rl_online_train=True).prep(df)
print("cql + online re-run:", s.get_selected_features())
```

Output:

```text
cql offline only: ['x1', 'x2', 'x3', 'x10', 'x11', 'x12']
iql offline only: ['x1', 'x2', 'x3', 'x10', 'x11', 'x12']
 bc offline only: ['x1', 'x2', 'x3', 'x10', 'x11', 'x12']
cql + online re-run: ['x1', 'x2', 'x3', 'x10', 'x11', 'x12']
```


All four lines are identical, and the reason is in the order of operations. The GA runs first, with an untrained policy. Offline training happens afterwards, so it cannot change the selection the GA already produced. The trained policy only influences a result if `rl_online_train=True` re-runs the GA, and the trained policy is also available through `get_policy()` for reuse. In this run the online re-run reached the same subset.

Use `cql` (the default, conservative) unless you have a reason to compare `iql` (implicit Q-learning) or `bc` (behaviour cloning of the recorded actions). Because the recorded reward is `0.0`, the practical difference between the three on this data is a matter of training cost and not of the selection.

## Importance signal

```python
for m in ("none", "permutation", "shap"):
    s = StepSelectGeneticRL(ga_config=ga_config(0), rl_offline_epochs=2,
                            rl_importance_method=m).prep(df)
    v = s._importance_vector
    print(f"{m:>11}:", s.get_selected_features(),
          "| importance vector:", None if v is None else np.round(v[:4], 2).tolist(), "...")
```

Output:

```text
       none: ['x1', 'x2', 'x3', 'x10', 'x11', 'x12'] | importance vector: None ...
permutation: ['x1', 'x2', 'x3', 'x10', 'x11', 'x12'] | importance vector: [1.0199999809265137, 0.6299999952316284, 0.2800000011920929, -0.0] ...
       shap: ['x1', 'x2', 'x3', 'x10', 'x11', 'x12'] | importance vector: [1.5499999523162842, 1.2300000190734863, 0.8100000023841858, 0.009999999776482582] ...
```


The signal changes the policy's input but not the subset here. `"none"` skips the surrogate fit and feeds zeros. `"shap"` computes the mean absolute SHAP value, which uses the `shap` package (installed in the environment that ran this page). If the surrogate fit fails for any reason (fewer than 10 usable rows, a column mismatch) the step carries on with no importance rather than failing `prep`.

## A pre-built GA step

When you already have a tuned `StepSelectGeneticAlgorithm`, pass it as `ga_step=`. The wrapper clones it with `dataclasses.replace`, so your instance is not modified:

```python
ga = StepSelectGeneticAlgorithm(**ga_config(0))
s = StepSelectGeneticRL(ga_step=ga, rl_offline_epochs=2).prep(df)
print("selected          :", s.get_selected_features())
print("your ga_step hook :", ga._post_ga_init_hook)     # None: the wrapper cloned it
```

Output:

```text
selected          : ['x1', 'x2', 'x3', 'x10', 'x11', 'x12']
your ga_step hook : None
```


## Guards

```python
checks = [
    ("both ga_step and ga_config", dict(ga_step=ga, ga_config=ga_config(0))),
    ("neither",                    dict()),
    ("unknown algorithm",          dict(ga_config=ga_config(0), rl_offline_algorithm="ppo")),
    ("unknown policy class",       dict(ga_config=ga_config(0), rl_policy_class="CNN")),
]
for label, kw in checks:
    try:
        StepSelectGeneticRL(**kw)
    except ValueError as e:
        print(f"{label:<28} -> ValueError: {e}")

try:
    StepSelectGeneticRL(ga_config={**ga_config(0), "n_jobs": 2}).prep(df)
except ValueError as e:
    print("n_jobs=2 with training       -> ValueError:", str(e)[:78], "...")

try:
    StepSelectGeneticRL(ga_config=ga_config(0)).bake(df)
except RuntimeError as e:
    print("bake before prep             -> RuntimeError:", e)
```

Output:

```text
both ga_step and ga_config   -> ValueError: Pass either ga_step or ga_config, not both.
neither                      -> ValueError: Provide ga_step=StepSelectGeneticAlgorithm(...) or ga_config={...}.
unknown algorithm            -> ValueError: rl_offline_algorithm must be 'cql', 'iql', or 'bc'; got 'ppo'
unknown policy class         -> ValueError: rl_policy_class must be 'MLPPolicy' in v1; got 'CNN'
n_jobs=2 with training       -> ValueError: StepSelectGeneticRL does not support n_jobs > 1 while RL training is enabled ( ...
bake before prep             -> RuntimeError: Step must be prepared before baking
```


## In a recipe and workflow

The step is available as a recipe method, so it composes like any other selection step:

```python
from py_recipes import recipe
rec = recipe("y ~ .", df).step_select_genetic_rl(ga_config=ga_config(0), rl_offline_epochs=2)
prepped = rec.prep(df)
print(prepped.bake(df).columns.tolist())
```

Output:

```text
['y', 'x1', 'x2', 'x3', 'x10', 'x11', 'x12']
```


Selection runs on the training data in `prep`, and `bake` applies the stored subset to new data. As with any supervised selection step, run it inside the resampling loop so held-out rows do not influence which features are kept. Chapter 68 is the feature selection playbook.

## Reproducibility and persistence

```python
import pickle
clone = pickle.loads(pickle.dumps(rl))
print("round-trip bake identical:", clone.bake(df).equals(rl.bake(df)))
a = StepSelectGeneticRL(ga_config=ga_config(1), rl_offline_epochs=3).prep(df).get_selected_features()
b = StepSelectGeneticRL(ga_config=ga_config(1), rl_offline_epochs=3).prep(df).get_selected_features()
print("same seeds, two runs identical:", a == b)
```

Output:

```text
round-trip bake identical: True
same seeds, two runs identical: True
```


The step pickles. The closure-bearing mutation hook cannot be pickled, so `__getstate__` removes it from the stored GA step and it is rebuilt on the next `prep`. Fixing `random_state` in the GA configuration and `rl_seed` gave identical selections on two runs here.

## Does the learned policy beat the plain GA?

On this problem, in this test, no. Five seeds, one data set and the same small GA budget:

```python
import time
def score(sel):
    s = set(sel)
    return len(s & truth) / 3, len(s & truth) / max(len(s), 1)

rows = []
for seed in range(5):
    t = time.time(); g = StepSelectGeneticAlgorithm(**ga_config(seed)).prep(df)
    rows.append(("plain_ga", seed, *score(g.get_selected_features()), len(g.get_selected_features()), time.time() - t))
    for algo in ("cql", "iql", "bc"):
        t = time.time()
        r = StepSelectGeneticRL(ga_config=ga_config(seed), rl_offline_algorithm=algo,
                                rl_offline_epochs=5, rl_seed=seed).prep(df)
        rows.append((f"rl_{algo}", seed, *score(r.get_selected_features()),
                     len(r.get_selected_features()), time.time() - t))
res = pd.DataFrame(rows, columns=["method", "seed", "recall", "precision", "n_selected", "seconds"])
print(res.groupby("method")[["recall", "precision", "n_selected", "seconds"]].mean().round(3))
```

Output:

```text
          recall  precision  n_selected  seconds
method                                          
plain_ga     1.0      0.601         5.6    0.208
rl_bc        1.0      0.545         5.8    1.595
rl_cql       1.0      0.545         5.8    1.847
rl_iql       1.0      0.545         5.8    1.543
```


Reading the table:

- Every method recovered all three true predictors (recall 1.0).
- The plain GA kept slightly fewer noise columns on average (precision 0.601 against 0.545; 5.6 columns kept against 5.8).
- The three offline algorithms are identical to each other, as explained above.
- The RL step cost roughly 7 to 9 times as much wall-clock time on this problem, because it builds the importance vector, records transitions and trains a network. Timings are from one machine and are indicative only.

The first generations of one seed show what the table averages away. Both runs below use seed 0 and the same budget (16 individuals, 8 generations after the initial one). The scale is the fourth decimal of RMSE: the plain GA finds a slightly better subset in generation 4 and the policy run does not. One seed is an anecdote, not a comparison.

![Line chart of best fitness per generation for the plain genetic algorithm and the genetic algorithm with a learned mutation policy, both flat near minus 0.4849 with a step of 0.0008 in the plain run at generation 4.](../images/ch209_ga_history.png)

*Best fitness (negative RMSE) per generation, seed 0, on the 12-predictor synthetic frame of this chapter (200 rows, three true drivers).*

This is **one synthetic data set, five seeds, with offline training only**. It does not show the learned policy is useless; it shows no benefit in this setup. The strongest case for the method (a large search space where uniform mutation wastes most of its flips, with a reward signal that reflects fitness) is not tested here, and v1 records a zero reward. If you need the best subset for a modest number of columns, the plain GA is cheaper and at least as good on this evidence, and the other selection steps catalogued in Chapter 68 are further alternatives that I did not compare here.

## Known limitations of v1

| Limit | Consequence |
|---|---|
| Reward stored as `0.0` at mutation time | The policy does not learn from fitness improvements. |
| Importance computed once, on a linear surrogate | A nonlinear model's real importances are not reflected. |
| `rl_importance_refresh_every` is a no-op | Values other than 1 are ignored. |
| Only `MLPPolicy` | Any other `rl_policy_class` raises `ValueError`. |
| `n_jobs > 1` rejected during RL training | Fitness evaluation cannot be parallelised. |
| Offline training runs after the GA | Offline training alone cannot change the first run's subset. |
| Only numeric candidate columns count toward `n_features` | Non-numeric candidates are not part of the policy's input. |

## In the React dashboard

The dashboard exposes the step in two places:

- **Feature Selection page.** The method catalogue lists it under *Embedded and search* as "Genetic algorithm with learned mutation" (`step_select_genetic_rl`), tagged **heavy**. Its Parameters disclosure shows 16 parameters, and its object parameter `ga_step` defaults to a nested `step_select_genetic_algorithm`. Like the plain GA it publishes a chosen subset, not a per-column score, so the results carry a note saying so, in place of a score chart.
- **Recipes page and the builder.** The step appears as "Genetic + RL Selection" with three presets: *Policy Off (random init)*, *Offline CQL (default)* and *Offline IQL + Online re-run*. The first needs no training; the other two need PyTorch on the backend.

![Feature Selection page, Embedded and search family: Genetic algorithm with learned mutation (step_select_genetic_rl) with a heavy tag, a "Not runnable: needs the optional package 'torch', which is not installed" note, and a Parameters (16) link](../images/dash/dash_featsel_methods.png)

The capture above was taken from a local dashboard backend before PyTorch was installed in its environment, which is why the step is marked not runnable. The dashboard checks for the optional package per step (`step_select_genetic_rl` requires `torch` in `feature_selection_service.py`) and a missing package skips the step with that message, so the step is runnable once torch is importable in the backend environment. I read that rule from the source; I did not capture a completed run of this step in the dashboard. The hosted dashboard image does not include torch (per the repository notes), so the step stays not runnable there.

## When to use it, pros and cons

| | |
|---|---|
| **Use it when** | You want to experiment with learned search operators on a wide problem, you can afford a heavy step, and you will compare against a plain GA on your own data. |
| **Pros** | Keeps every GA control (constraints, costs, CV types, NSGA-II, ensembling); reproducible with seeds; the trained policy and the recorded transitions can be inspected and reused; degrades to the plain GA when torch is missing and training is off. |
| **Cons** | Needs PyTorch for training; much slower than the plain GA in the test above; no benefit measured on that test; reward is not wired to fitness in v1; no public importance accessor; a heavier dependency to deploy. |
| **Start with** | Chapter 78's plain GA, then add this step only if a comparison on your data shows a gain. |

## Related chapters

- Chapter 78: Genetic Algorithm Feature Selection (the GA this step wraps)
- Chapter 77: Advanced Feature Selection
- Chapter 68: Feature Selection Playbook
- The Reinforcement Learning Feature Selection user-guide page
