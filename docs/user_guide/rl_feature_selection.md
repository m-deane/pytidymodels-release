# RL-guided GA feature selection (`StepSelectGeneticRL`)

`StepSelectGeneticRL` is a feature-selection step that runs the same
genetic algorithm as `StepSelectGeneticAlgorithm` but replaces its
uniform bit-flip mutation with a learned mutation policy. The policy is
a small PyTorch MLP whose weights are updated offline from the
transitions the GA collects during exploration.

This is the GA+RL hybrid (Option B) described in
`.claude_plans/rl_feature_selection_research.md` and implemented per
`.claude_plans/rl_hybrid_implementation_plan.md`.

## When to use it

- You already use `StepSelectGeneticAlgorithm` and want a drop-in
  variant that may converge to better feature sets on hard problems.
- You have **dozens to a few hundred candidate features** — small
  enough that the policy MLP trains quickly, large enough that the
  search space is non-trivial.
- You can afford ~1–3× the wall-clock of the vanilla GA. RL overhead
  comes from policy inference per mutation plus the offline training
  pass after evolution.

If your candidate pool is tiny (≤20 features) the vanilla GA is
already exhausting the space — use `StepSelectGeneticAlgorithm`.

## Quick start

```python
from py_recipes import recipe
from py_recipes.steps import StepSelectGeneticRL
from py_parsnip import linear_reg

step = StepSelectGeneticRL(
    ga_config=dict(
        outcome="y",
        model=linear_reg().set_engine("sklearn"),
        cv_folds=5,
        population_size=50,
        generations=30,
        max_features=10,
        mandatory_features=["brent"],
        random_state=42,
    ),
    rl_offline_algorithm="cql",   # "cql" | "iql" | "bc"
    rl_offline_epochs=50,
    rl_seed=42,
)

prepared = step.prep(train_df)
selected = prepared.get_selected_features()
baked = prepared.bake(train_df)
```

`bake()` returns a DataFrame with only the selected predictors plus
the outcome and any non-numeric pass-through columns (datetimes,
groups, ID columns, …) — identical contract to
`StepSelectGeneticAlgorithm.bake()`.

## Recipe-workflow usage pattern

In py-tidymodels all feature-selection steps are **methods** on the
`Recipe` object — you do not instantiate `StepSelectGeneticRL`
directly when working inside a workflow. The standard pattern is:

```python
from py_recipes import recipe
from py_parsnip import linear_reg
from py_workflows import workflow

rec = (
    recipe("target ~ .")
    .step_select_genetic_rl(
        outcome="target",
        trainer="cql",
        n_episodes=50,
    )
)

wf = (
    workflow()
    .add_recipe(rec)
    .add_model(linear_reg().set_engine("sklearn"))
)

wf_fit = wf.fit(train_df)
```

The step name on the Recipe is `step_select_genetic_rl` (snake-case,
no `Step` prefix). All constructor arguments are the same as the class
— refer to the class docstring for the full parameter list.

Direct class instantiation (as shown in the Quick start section above)
is useful for one-off feature exploration outside a workflow; for
production pipelines the recipe-workflow pattern is preferred because
it participates in cross-validation, resampling, and tuning
automatically.

## Choosing the offline trainer

| `rl_offline_algorithm` | When to pick it | Reference |
|---|---|---|
| `"cql"` *(default)* | First choice. Conservative Q-learning is robust to off-policy data. | Kumar et al. 2020 |
| `"iql"` | Use when CQL's penalty looks too aggressive (policy collapses to a constant action). | Kostrikov et al. 2021 |
| `"bc"` | Debugging baseline. Reward-weighted behavioral cloning. Train a known-good policy and compare losses. | — |

The relevant hyperparameters live on the step:

- `rl_cql_alpha` — CQL conservative-Q penalty weight. Higher → stronger
  push against out-of-distribution actions. Default `1.0`.
- `rl_iql_expectile` (default `0.7`), `rl_iql_temperature` (default
  `3.0`) — IQL only.
- `rl_offline_epochs` (default `50`), `rl_offline_batch_size` (default
  `32`) — shared by all three trainers.
- `rl_replay_buffer_size` (default `10_000`) — FIFO eviction once full.

## Composition over inheritance

The step **wraps** a `StepSelectGeneticAlgorithm` rather than
subclassing it. You can either pass `ga_config={...}` and let the
wrapper build the GA step internally, or hand it a pre-built step:

```python
from py_recipes.steps import StepSelectGeneticAlgorithm, StepSelectGeneticRL

ga = StepSelectGeneticAlgorithm(...)   # pre-tune your GA in isolation
rl_step = StepSelectGeneticRL(ga_step=ga, rl_offline_algorithm="cql")
```

The wrapper clones the GA step before attaching its policy hook, so
your `ga` instance is untouched and reusable.

## Parallelism caveat

`n_jobs > 1` is rejected at `prep()` time when either
`rl_offline_train` or `rl_online_train` is on. The GA's parallel
fitness evaluation pickles the fitness closure; the closure now
references a torch policy whose weights are not safe to broadcast
across workers in v1. If you need parallel GA evaluation, set
`rl_offline_train=False` (you'll get a randomly-initialised policy,
which essentially behaves like the vanilla GA but pays the policy
inference cost) — or just use `StepSelectGeneticAlgorithm`.

## Reproducibility

Two seeds matter:

- The GA's seed (`ga_config["random_state"]`) controls all GA-side
  randomness — initial population, selection, crossover, and the rng
  passed to the policy for action sampling.
- `rl_seed` controls the policy network's torch initialisation.

A run is reproducible iff both are fixed. The policy uses the GA's
numpy `Generator` for sampling so torch's global RNG state has no
effect on the chromosome trajectory.

## Pickling

`StepSelectGeneticRL` is pickle-safe end to end. The torch policy
serialises via `state_dict`, the replay buffer pickles its numpy
arrays directly, and the wrapped GA step's post-init hook (which
holds a closure) is reset to `None` on `__getstate__` so pickle does
not balk at the closure.

```python
import pickle
restored = pickle.loads(pickle.dumps(prepared))
restored.bake(new_df)   # works
```

## Benchmark: RL vs GA

The table below summarises a controlled comparison on the
`refinery_margins` dataset (3 seeds, `population_size=24`,
`generations=12`, `max_features=8`).

| Method | Mean fitness | Features selected | Wall-clock per seed |
|---|---|---|---|
| RL-CQL (`rl_offline_algorithm="cql"`) | ~−1495.8 | 5–6 | ~30 s |
| GA vanilla (`StepSelectGeneticAlgorithm`) | ~−1495.1 | 2 | ~9 s |

Key takeaways:

- Both methods satisfy `mandatory_features` constraints across all seeds.
- RL-CQL selects richer feature sets (5–6 features vs 2), which is
  preferable when you want diverse predictors or are targeting ensemble
  diversity downstream.
- The vanilla GA converges faster (~3× wall-clock advantage) and
  achieves marginally higher mean fitness on this dataset by settling
  on a very compact two-feature solution.

**Rule of thumb:** use RL when feature diversity or coverage matters
(e.g., you are feeding the result into an ensemble or a model that
benefits from correlated signals). Use the vanilla GA when speed is
the priority and a compact feature set is acceptable.

## Action masking

`StepSelectGeneticRL` exposes an internal **action mask** that prevents
the policy from sampling chromosomes that violate hard constraints
specified via the `constraints=` parameter on the step. The mask
operates at mutation time: any proposed bit-flip that would violate a
must-keep feature, a forbidden feature, or a monotonicity constraint is
blocked before it reaches the fitness evaluator.

The mask implementation lives in `py_recipes.rl.action_mask`. You do
not interact with it directly — the step wires it up automatically from
the `constraints` dict you pass in:

```python
rec = (
    recipe("target ~ .")
    .step_select_genetic_rl(
        outcome="target",
        trainer="cql",
        n_episodes=50,
        constraints={
            "must_keep": ["brent", "gdp_growth"],
            "forbidden": ["internal_id", "raw_timestamp"],
        },
    )
)
```

Supported constraint keys:

| Key | Effect |
|---|---|
| `must_keep` | Features that must always be selected (mask forces bit = 1). |
| `forbidden` | Features that must never be selected (mask forces bit = 0). |
| `monotone_pos` | Feature must have a non-negative coefficient (evaluated post-fit). |
| `monotone_neg` | Feature must have a non-positive coefficient (evaluated post-fit). |

If you need to inspect the raw mask tensor for debugging, call
`step._rl_policy.action_mask` after `.prep()` has run — but note this
is an internal API that may change between minor versions.

## Known limitations (v1)

- **No NSGA-II support.** Multi-objective GA + RL is parked in the
  plan (`§1.5`).
- **Reward attribution at mutation time is sparse.** Transitions are
  recorded with reward=0 in v1; trainers learn from state→action
  regularities. A future version will backfill rewards from the
  fitness evaluator after each generation.
- **Feature importance is computed once.** `rl_importance_method` is
  applied a single time before evolution starts (a quick LinearRegression
  surrogate plus permutation importance or SHAP) and the resulting
  vector is reused throughout. The companion `rl_importance_refresh_every`
  field is reserved for a future per-generation refresh against the GA's
  current best chromosome — **it is a no-op in v1**; values other than
  `1` are silently accepted but ignored.
- **No online policy learning.** The plan deliberately keeps training
  offline for safety; the only "online" knob is `rl_online_train`
  which re-runs the GA once with the trained policy.
- **PyTorch is required for offline training.** The step raises a
  clear `ImportError` with install hint when torch is missing and
  training is requested.

## Further reading

- **API reference — py_recipes feature-selection steps**: see
  `docs/api/recipes.rst` → `StepSelectGeneticRL` for full parameter
  documentation and return-value contracts.
- **API reference — py_sensitivity**: `docs/api/sensitivity.rst` covers
  permutation feature importance (`step_select_permutation`) and
  variable-importance-based selection (`step_vip`), which are simpler
  alternatives when an RL policy is not needed.
- **Genetic algorithm step**: `docs/user_guide/genetic_feature_selection.md`
  documents `StepSelectGeneticAlgorithm`, the vanilla GA that
  `StepSelectGeneticRL` wraps.
