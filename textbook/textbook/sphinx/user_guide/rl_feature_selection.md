# Reinforcement Learning Feature Selection

**See also:** textbook Chapter 73 runs `step_select_genetic_rl` beside the other search selectors.

Hybrid genetic algorithm and reinforcement learning for feature selection.

## Overview

`step_select_genetic_rl` extends the genetic algorithm with a reinforcement learning policy. The recipe method takes `ga_step` or `ga_config`, not an `outcome` argument. `ga_config` must include `outcome` and `model`.

The policy is trained with PyTorch. When the `torch` extra is missing, leave `rl_offline_train=False` and `rl_online_train=False`. The step then runs the genetic algorithm only and does not import torch.

## Quick Start

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes.steps.genetic_rl_selection import StepSelectGeneticRL

rng = np.random.default_rng(0)
n = 36
train_df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(1, 5)})
train_df["y"] = 1.5 * train_df["x1"] - 0.8 * train_df["x2"] + rng.normal(scale=0.2, size=n)

step = StepSelectGeneticRL(
    ga_config={
        "outcome": "y",
        "model": linear_reg(),
        "population_size": 6,
        "generations": 2,
        "cv_folds": 2,
        "cv_type": "kfold",
        "mandatory_features": ["x1"],
        "random_state": 0,
    },
    rl_offline_algorithm="cql",
    rl_offline_train=False,
    rl_online_train=False,
)
prepared = step.prep(train_df)
print(prepared.bake(train_df).columns.tolist())
```

## Workflow Integration

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 36
train_df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(1, 5)})
train_df["y"] = train_df["x1"] + 0.4 * train_df["x2"] + rng.normal(scale=0.2, size=n)

rec = recipe("y ~ .", train_df).step_select_genetic_rl(
    ga_config={
        "outcome": "y",
        "model": linear_reg(),
        "population_size": 6,
        "generations": 2,
        "cv_folds": 2,
        "cv_type": "kfold",
        "random_state": 0,
    },
    rl_offline_train=False,
    rl_online_train=False,
)
wf = workflow().add_recipe(rec).add_model(linear_reg())
fit = wf.fit(train_df)
print(fit.predict(train_df).shape)
```

## Passing a Prepared GA Step

`ga_step` and `ga_config` are mutually exclusive. Pass one already-constructed genetic step:

```python
from py_parsnip import linear_reg
from py_recipes.steps.genetic_rl_selection import StepSelectGeneticRL
from py_recipes.steps.genetic_selection import StepSelectGeneticAlgorithm

ga = StepSelectGeneticAlgorithm(
    outcome="y",
    model=linear_reg(),
    population_size=6,
    generations=2,
    cv_folds=2,
    cv_type="kfold",
    random_state=0,
)
step = StepSelectGeneticRL(ga_step=ga, rl_offline_train=False, rl_online_train=False)
print(step.ga_step.outcome)
```

## Serialization

The step strips the policy closure before pickling. An unprepared step pickles without torch. A step prepared with both training flags off pickles the same way:

```python
import pickle

import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_recipes.steps.genetic_rl_selection import StepSelectGeneticRL

rng = np.random.default_rng(0)
n = 24
new_df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(1, 4)})
new_df["y"] = new_df["x1"] + rng.normal(scale=0.2, size=n)

step = StepSelectGeneticRL(
    ga_config={
        "outcome": "y",
        "model": linear_reg(),
        "population_size": 4,
        "generations": 1,
        "cv_folds": 2,
        "cv_type": "kfold",
        "random_state": 0,
    },
    rl_offline_train=False,
    rl_online_train=False,
)
restored = pickle.loads(pickle.dumps(step))
prepared = restored.prep(new_df)
baked = pickle.loads(pickle.dumps(prepared)).bake(new_df)
print(baked.shape)
```

## Structural Constraints

Hard constraints live on the genetic configuration: `mandatory_features`, `forbidden_features`, and `max_features`. The recipe method has no `constraints` argument.

`compute_action_mask` turns those structural rules into a flip mask for a binary chromosome. It does not score statistical penalties:

```python
import numpy as np
from py_recipes.rl.action_mask import compute_action_mask

chromosome = np.array([1, 1, 0, 0, 1], dtype=np.uint8)
mask = compute_action_mask(
    chromosome,
    mandatory_indices=[0],
    forbidden_indices=[4],
    max_features=3,
)
print(mask.tolist())
```

## See Also

* [genetic algorithm selection](genetic_algorithm_selection.md)
* [supervised feature selection](supervised_feature_selection.md)
