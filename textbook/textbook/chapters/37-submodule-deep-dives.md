# Chapter 37: Submodule Deep Dives

## Learning Objectives

- Understand what problem each `py_*` package solves and how its 3-5 most important public classes/functions compose with the rest of the stack
- See a real, executed worked example per package, meatier than a single recipe-step or model-catalog entry
- All 23 `py_*` packages have a section below. See the note under "How This Chapter Is Organized" for how the five packages with an existing deep chapter elsewhere (`py_bayes`, `py_interpret`, `py_backtest`, `py_mlflow`, `py_visualize`) are scoped here to avoid duplication

![Style A: imports point up, hardhat → parsnip → tune. parsnip must not import workflows.](../images/style-a/sa_ch37_import_up.png)

## How This Chapter Is Organized

The 8-layer core stack (`py_hardhat` → `py_parsnip` → `py_rsample` → `py_workflows` → `py_recipes` → `py_yardstick` → `py_tune` → `py_workflowsets`, per root `CLAUDE.md`) plus `py_core` and the advanced packages each get their own section below. Every code example was re-executed against the library on 2026-11-12 (`OMP_NUM_THREADS=1` set throughout) and shows real, pasted output. Where a package already has a deep worked chapter elsewhere in this book, this chapter's section is deliberately leaner and cross-links rather than duplicates, contributing new API surface and at least one new execution-derived pitfall instead.

> **Non-duplication note, five packages:** `py_bayes` (Chapter 22), `py_interpret` (Chapter 18), `py_backtest` (Chapter 28), `py_mlflow` (Chapter 29), and `py_visualize` (Chapter 30) each already have a substantial, Tier-1-depth dedicated chapter elsewhere in this book. Rather than re-teach that material, each of those five sections below states up front which existing chapter to read for the well-trodden basics, and instead earns its keep with uncovered API surface (sequential Bayesian updating and model comparison for `py_bayes`; GAM partial effects, ALE sparse-bin warnings, and hybrid-model SHAP for `py_interpret`; grouped/panel backtesting for `py_backtest`; native-MLflow pyfunc interop for `py_mlflow`; panel EDA/ACF plots for `py_visualize`) each demonstrated with a fresh, executed worked example. Two defects this chapter first reported in those sections are fixed in the current library: a pooled `py_backtest.VintageCV` on a multi-group panel now raises instead of collapsing to one group, and `mlflow.pyfunc.load_model()` now loads a model saved with `py_mlflow`'s flavor. Their sections show the current behaviour.

![Dependency direction is upward: Layer N may import Layers 1..N-1. From py_core (0) through hardhat, parsnip, rsample, workflows, recipes, yardstick, tune, to workflowsets (8). Advanced packages sit beside the core stack.](../images/ch37_eight_layer_stack.png)

---

## py_core

**What problem this solves.** `py_core` is Layer 0 -- the one package in the 8-layer stack
that imports nothing from any other `py_*` package. It exists to hold the one piece of
cross-cutting infrastructure that both `py_hardhat`'s `Blueprint` and
`py_parsnip`'s `ModelSpec` independently need: a way to make a Python object's dict/list
fields **truly immutable** (not just "please don't mutate this" by convention) while
keeping the object **picklable** for multiprocessing (`n_jobs=-1` fits, `joblib`-based
parallel CV) and for `mlflow`/disk serialization. `@dataclass(frozen=True)` alone only
blocks *reassigning* a field (`spec.mode = "x"` raises `FrozenInstanceError`) -- it does
nothing to stop `spec.args["threshold"] = 999` mutating a dict *through* an already-frozen
field. `py_core.immutable` closes that hole.

**Key public functions** (all three re-exported from `py_core`):

- `_deep_freeze_dict(d, lists_to_tuples=True)` -- recursively wraps a `dict` in
  `types.MappingProxyType`, including dicts reached through nested lists/tuples, so no
  code path can mutate the frozen structure.
- `_deep_freeze_value(v, lists_to_tuples=True)` -- the recursive worker `_deep_freeze_dict`
  calls per-value; also used directly for non-dict-rooted values.
- `_unfreeze(val)` -- the inverse: recursively strips `MappingProxyType` back to plain
  `dict`, **preserving list vs. tuple type** (a `TSBlueprint.order` tuple must come back as
  a tuple, not a list, or pickle round-trips silently corrupt ARIMA orders -- this exact bug
  is called out in the function's own docstring as prior history).

`py_core` also re-exports `list_models()` and `list_steps()`, the generated catalog. Each
returns a plain list of dicts read from a JSON file, so it needs no engine import: 77 model
entries (`name`, `engines`, `category`, `factory`) and 183 recipe-step entries (`name`,
`module`, `supervised`).

**How it composes with the rest of the stack.** Both direct consumers freeze their mutable
constructor args in `__post_init__` via `object.__setattr__` (the standard trick for
mutating a field on an otherwise-frozen dataclass exactly once, at construction time):

```
py_hardhat/blueprint.py:  from py_core.immutable import _deep_freeze_dict, _deep_freeze_value, ...
    object.__setattr__(self, "roles", _deep_freeze_value(self.roles))
    object.__setattr__(self, "factor_levels", _deep_freeze_value(self.factor_levels))

py_parsnip/spec.py:       from py_core.immutable import _deep_freeze_dict
    object.__setattr__(self, "args", _deep_freeze_dict(self.args, lists_to_tuples=False))
```

`ModelSpec` passes `lists_to_tuples=False` deliberately: its public API documents
list-typed args like `quantiles=[0.1, 0.5, 0.9]`, and users/tests reasonably expect
`spec.args["quantiles"]` to still look like a list, not silently become a tuple -- so
`ModelSpec` keeps sequence *type* while still freezing any dict nested inside a list
element. `Blueprint` has no such public-API constraint: it routes `roles`,
`factor_levels`, `column_order` and `ptypes` through `_deep_freeze_value` with the default
`lists_to_tuples=True`, so lists become tuples.

**Worked example** -- why the two-step freeze/unfreeze exists, not just "use frozen
dataclasses everywhere":

```python
from py_core import _deep_freeze_dict, _unfreeze
import pickle

d = {"a": [1, 2, {"nested": True}], "b": (3, 4)}
frozen = _deep_freeze_dict(d)
print("frozen:", frozen)
print("type of frozen:", type(frozen))

try:
    frozen["a"] = "nope"
except TypeError as e:
    print("mutation blocked:", e)

# pickling the frozen MappingProxyType form directly fails --
# this is the whole reason _unfreeze() exists
try:
    pickle.dumps(frozen)
except TypeError as e:
    print("pickling frozen MappingProxyType directly fails:", e)

thawed = _unfreeze(frozen)
print("thawed:", thawed)
print("pickled OK, len:", len(pickle.dumps(thawed)))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">frozen: {'a': (1, 2, mappingproxy({'nested': True})), 'b': (3, 4)}
type of frozen: &lt;class 'mappingproxy'&gt;
mutation blocked: 'mappingproxy' object does not support item assignment
pickling frozen MappingProxyType directly fails: cannot pickle 'mappingproxy' object
thawed: {'a': (1, 2, {'nested': True}), 'b': (3, 4)}
pickled OK, len: 49</div>

**Pitfall (OBSERVED).** `MappingProxyType` -- the actual immutability mechanism -- cannot be
pickled. That is *why* `ModelSpec.__getstate__` and `Blueprint.__getstate__` call
`_unfreeze()` before handing state to `pickle` (used by every `n_jobs=-1` / `joblib`
parallel fit, and by `mlflow`'s pickle-based model flavor): skip that step in any new code
that freezes a dict field, and the object fits fine in-process but throws
`TypeError: cannot pickle 'mappingproxy' object` the moment it crosses a process boundary
-- a failure mode that will not show up in a single-process unit test.

---

## py_hardhat

**What problem this solves.** `py_hardhat` is Layer 1: the low-level formula-to-matrix
conversion layer that sits between user-facing preprocessing (`py_recipes`) and models
(`py_parsnip`). Its job is to guarantee that whatever transformation ran at training time
(`mold()`) is *replayed exactly* at prediction time (`forge()`) -- same column order, same
dummy-variable levels, same dtypes -- even though the new data handed to `forge()` may have
different rows, different category values, or missing columns. This "learn once at train
time, replay identically at predict time" contract is the single most important invariant
in the whole 8-layer stack: every downstream leak-prevention guarantee (recipes' `prep`/
`bake` split, workflows' train-only fitting) ultimately rests on `py_hardhat` enforcing it
correctly at the bottom.

**Key public API** (from `py_hardhat/__init__.py`):

- `mold(formula, data) -> MoldedData` -- fits a `Blueprint` from a formula string + training
  `DataFrame`, returning `.predictors`, `.outcomes`, and `.blueprint`. This is the *training*
  half.
- `forge(new_data, blueprint, outcomes=False) -> MoldedData` -- applies an already-fitted `Blueprint` to new
  data. Argument order is `new_data` first, `blueprint` second (easy to get backwards coming
  from `mold(formula, data)`'s formula-first order). This is the *prediction* half.
- `Blueprint` / `TSBlueprint` -- frozen dataclasses holding the learned formula, factor
  levels, column order, and column dtypes (`TSBlueprint` also carries date column,
  frequency, and ARIMA order metadata for the raw-path time series engines).
- `read_sql(query, connection_or_path=None, engine="duckdb")` -- thin wrapper so a SQL query
  (DuckDB or SQLAlchemy) can feed `mold()` directly without hand-rolling `duckdb.sql(...).df()`.
- `snapshot_dataset()` / `load_snapshot()` / `list_snapshots()` -- content-hashed, on-disk
  lineage snapshots of a DataFrame at a point in time (distinct from `py_backtest`'s
  CV-oriented "vintage" concept -- this is an audit record and plays no part in resampling).

**How it composes with the rest of the stack.** `py_parsnip` calls `mold()` in
`ModelSpec.fit()` (`py_parsnip/spec.py`) and `forge()` in `ModelFit.predict()`
(`py_parsnip/fit.py`) for any model whose engine does *not* declare `fit_raw`/`predict_raw`
(the raw-path time series engines bypass mold/forge entirely -- see the `py_parsnip` section
below). `py_recipes.Recipe.prep()`/`.bake()` do not call them: a recipe transforms the
DataFrame itself. `py_workflows.Workflow` composes a recipe (or formula) with a model spec;
with a recipe, the baked frame is handed to the model, which molds it with a formula built
from the baked columns (the fitted blueprint of a `step_dummy` recipe reads
`y ~ x1 + x2_a + x2_b + x2_c`). Either way the model's `mold()` at `fit()` time and
`forge()` at `predict()` time sit at the bottom, which is why a `Workflow`'s train/test
behavior is only as leak-safe as `Blueprint`'s own contract.

**Worked example** -- the mold/forge round trip, including the two most important edge
cases: an unseen category at predict time, and attempted mutation of a fitted blueprint.

```python
import pandas as pd, numpy as np
from py_hardhat import mold, forge

np.random.seed(42)
n = 20
data = pd.DataFrame({
    "y": np.random.normal(100, 10, n),
    "x1": np.random.normal(0, 1, n),
    "x2": np.random.choice(["a", "b", "c"], n),
})

molded = mold("y ~ x1 + x2", data)
print("predictors columns:", list(molded.predictors.columns))
print(molded.predictors.head(3))

# forge() with a KNOWN category -- the success path
known = pd.DataFrame({"x1": [0.5, -0.2], "x2": ["a", "b"]})
forged = forge(known, molded.blueprint)
print("\nforged (known categories):\n", forged.predictors)
print("forged.outcomes (no y column supplied):", forged.outcomes)

# forge() with an UNSEEN category -- fails loudly, does not silently zero-fill
unseen = pd.DataFrame({"x1": [0.5], "x2": ["d"]})
try:
    forge(unseen, molded.blueprint)
except ValueError as e:
    # the message goes on to list the expected levels as a set, whose print
    # order changes from run to run, so only the stable first sentence is shown
    print("\nunseen category:", str(e).split(" Expected levels")[0])

# Blueprint is genuinely frozen, not just documented as such
try:
    molded.blueprint.formula = "y ~ x1"
except Exception as e:
    print("\nblueprint mutation blocked:", type(e).__name__, "-", e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">predictors columns: ['Intercept', 'x1', 'x2[T.b]', 'x2[T.c]']
   Intercept        x1  x2[T.b]  x2[T.c]
0        1.0  1.465649        0        1
1        1.0 -0.225776        1        0
2        1.0  0.067528        1        0

forged (known categories):
    Intercept   x1  x2[T.b]  x2[T.c]
0        1.0  0.5        0        0
1        1.0 -0.2        1        0
forged.outcomes (no y column supplied): None

unseen category: New factor levels found in 'x2': {'d'}.

blueprint mutation blocked: FrozenInstanceError - cannot assign to field 'formula'</div>

**Decision guidance: `mold()`/`forge()` directly, or go through `py_recipes.Recipe`?**
Reach for raw `mold()`/`forge()` only when writing library-internal code or a new engine --
it is the mechanism underneath the user-facing API. For any real preprocessing pipeline, use
`Recipe.prep()`/`.bake()` (see the `py_recipes` section below), which wraps `mold()`/
`forge()` and adds the step-based transformation language (lags, normalization, encoding,
...) on top. `Workflow` wraps `Recipe` one layer further and is the API most examples in
this book actually call.

**Pitfall 1 (OBSERVED -- behavioral contrast worth knowing).** `forge()` **raises** on an
unseen categorical level (`ValueError`, shown above) -- it fails hard rather than guessing.
This is a deliberately different policy from `Recipe.step_dummy()`'s own default
(`one_hot=True`, backed by `OneHotEncoder(handle_unknown="ignore")`), which emits an
all-zero dummy row for an unseen category and a `UserWarning` (`step_dummy: column 'x2'
contains categories unseen at prep time ['d']; one-hot encoding them as all-zero.`) instead
of raising (earlier versions were silent). If you build a `Recipe` on top of `step_dummy()`,
an unseen category at serving time is absorbed with only that warning; if you use raw
formula-based `mold()`/`forge()` (no recipe at all -- the pattern `Workflow.add_formula()`
uses), the identical situation raises instead.
Know which path your workflow takes before assuming either behavior.

**Formula terms are checked before they are evaluated.** formulaic evaluates every term
that is not a plain column name (`I(...)`, `log(x)`, `{...}`) as Python. `mold()` runs
`check_formula_expressions()` on the formula first, so a term that calls anything outside
a fixed allow-list raises `UnsafeFormulaError` and nothing is evaluated. `ModelSpec.fit()`
and `Workflow.add_formula(...).fit()` go through `mold()`, so they are covered too.
(Earlier versions evaluated such a term: `y ~ I(print("pwned_via_mold") or x1)` printed
from inside `mold()`.)

```python
from py_hardhat.formula_safety import validate_formula
from py_hardhat import mold, allow_unsafe_formulas, UnsafeFormulaError
import pandas as pd

data = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x1": [1.0, 2.0, 3.0, 5.0]})

# mold() checks every evaluated term before formulaic runs it
try:
    mold('y ~ I(print("pwned_via_mold") or x1)', data)
except UnsafeFormulaError as e:
    print("mold() refuses it:", str(e).split(". ")[0])
print("is a ValueError:", issubclass(UnsafeFormulaError, ValueError))

# arithmetic, formulaic transforms and numpy maths still work
print("allowed:", list(mold("y ~ I(x1**2) + log(x1) + np.sqrt(x1)", data).predictors.columns))

# a column method is outside the allow-list ...
try:
    mold("y ~ x1.shift(1)", data)
except UnsafeFormulaError as e:
    print("column method:", str(e).split(". ")[0])
# ... unless you opt out for a formula you wrote yourself
with allow_unsafe_formulas():
    print("opted out:", list(mold("y ~ x1.shift(1)", data).predictors.columns))

# validate_formula() is the stricter guard for formulas from outside: no I() at all
try:
    validate_formula("y ~ I(x1**2)", allowed_columns=["y", "x1"])
except ValueError as e:
    print("validate_formula():", str(e)[:60])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">mold() refuses it: Formula term `I(print('pwned_via_mold') or x1)` is not allowed: call to `print` is not permitted
is a ValueError: True
allowed: ['Intercept', 'I(x1 ** 2)', 'log(x1)', 'np.sqrt(x1)']
column method: Formula term `x1.shift(1)` is not allowed: call to `x1.shift` is not permitted
opted out: ['Intercept', 'x1.shift(1)']
validate_formula(): Formula uses I() at (1, 4), which causes formulaic to evalua</div>

The allow-list covers column names, constants, arithmetic and comparisons, formulaic's own
transforms (`C`, `Q`, `poly`, `bs`, `center`, `scale`, `lag`, ...) and numpy maths such as
`np.log` and `np.sqrt`. Everything else is refused: other calls, attribute access,
subscripts, `lambda`.

**Pitfall 2 (OBSERVED).** The check also refuses things that are harmless when you wrote
the formula yourself. A column method such as `x1.shift(1)` worked in earlier versions and
now raises. Wrap the fit in `with allow_unsafe_formulas():` to skip the check. That switch
is a context variable: other threads and `n_jobs` worker processes do not see it, so fit
with `n_jobs=1` inside it.

`validate_formula()` is a second, stricter guard for formulas that come from outside. It
rejects every `I(...)`, including the harmless `I(x1**2)`, and every name that is not in
`allowed_columns`. The React dashboard validates every recipe formula with it before a run
starts (`_validate_workflow_formulas` in `react-dashboard/backend/api/routes/workflow.py`,
HTTP 400 on failure), and the MCP `generate_formula` tool runs `check_formula()`, the
non-raising variant that returns a list of `FormulaFinding` records. Use it for a formula
typed by an end user; rely on the `mold()` check for formulas in your own code.

**Also worth knowing -- immutable dataset lineage.** `snapshot_dataset()`/`load_snapshot()`/
`list_snapshots()` provide a separate, complementary guarantee: an on-disk, content-hashed
record of exactly what data a fit used, independent of resampling.

```python
import pandas as pd, tempfile
from py_hardhat import snapshot_dataset, load_snapshot, list_snapshots

data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x1": [10, 20, 30]})
snap_dir = tempfile.mkdtemp()

info1 = snapshot_dataset(data, name="sales_v1", snapshot_dir=snap_dir)
data2 = data.copy(); data2.loc[0, "y"] = 999.0
info2 = snapshot_dataset(data2, name="sales_v1", snapshot_dir=snap_dir)

snaps = list_snapshots("sales_v1", snapshot_dir=snap_dir)
# `version` is "<UTC timestamp>_<first 12 hex of content_hash>", so it differs on
# every run; the content hash itself depends only on the data
print(snaps.assign(hash12=snaps["content_hash"].str[:12])[["name", "hash12", "n_rows"]])
print("version ends with the hash:", all(v.endswith(h[:12]) for v, h in zip(snaps["version"], snaps["content_hash"])))
print("latest y[0]:", load_snapshot("sales_v1", snapshot_dir=snap_dir).loc[0, "y"])
print("first-version y[0]:", load_snapshot("sales_v1", version=info1.version, snapshot_dir=snap_dir).loc[0, "y"])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">       name        hash12  n_rows
0  sales_v1  648877d1c7ff       3
1  sales_v1  da6adb7f9712       3
version ends with the hash: True
latest y[0]: 999.0
first-version y[0]: 1.0</div>

Note `list_snapshots(name, snapshot_dir=...)` takes the logical dataset `name` as its
**first positional argument**, not the directory -- passing a bare directory path
positionally (`list_snapshots(snap_dir)`) silently returns an empty (but correctly-shaped)
DataFrame rather than raising, because it is interpreted as `name="/tmp/..."`, a dataset
name that happens not to exist yet (under the default `snapshot_dir=".snapshots"`).

---

## py_parsnip

**What problem this solves.** `py_parsnip` is Layer 2: a single, unified fit/predict
interface across 77 active model specs (78 including the deprecated `sarimax_reg`) and 99
engine registrations, so that switching from `linear_reg().set_engine("sklearn")` to
`rand_forest().set_engine("sklearn")` to `arima_reg().set_engine("statsmodels")` is a
one-line change in calling code that needs no rewrite. It also carries the **dual-path**
architecture that is arguably this package's most consequential design decision: standard
tabular models fit through `py_hardhat`'s `mold()`/`forge()` (a design borrowed from R's
parsnip/hardhat), while raw-path time-series engines (`arima_reg`, `prophet_reg`,
`exp_smoothing`, ...) implement `fit_raw()`/`predict_raw()` instead and bypass mold/forge
entirely, because formula-matrix conversion is the wrong abstraction for models that need
the literal, ordered date column rather than a one-hot-encoded design matrix. Engine code
signals which path it's on simply via `hasattr(engine, "fit_raw")` -- there is no separate
registry or explicit flag.

**Key public API:**

- `ModelSpec` -- a **frozen dataclass** describing *what* to fit (model type, engine, mode,
  hyperparameter args) without fitting anything yet. `linear_reg()`, `rand_forest()`,
  `arima_reg()`, ... are all factory functions that return a `ModelSpec`. `.set_engine()` /
  `.set_mode()` / `.set_args()` each return a **new** `ModelSpec` (never mutate in place --
  the whole point of freezing it).
- `ModelSpec.fit(data, formula, ...) -> ModelFit` -- note the **argument order**: `data`
  first, `formula` second (the reverse of `py_hardhat.mold(formula, data)`) -- calling
  `spec.fit(formula, data)` raises a `TypeError` with a message pointing at exactly this
  mistake, a strong signal this exact confusion has bitten real users before.
- `ModelFit` -- the fitted-model container: `.predict(new_data)`, `.extract_outputs()`
  (the three-DataFrame contract every engine must honor: `outputs` /
  `coefficients` / `stats`), and (for the four `py_bayes` PyMC engines) `.update(new_data)`
  for sequential/online posterior updating.
- `NestedModelFit` -- the `ModelSpec`-level parallel to `Workflow.fit_nested()`: one
  `ModelFit` per group for panel/grouped modeling, without requiring the workflow wrapper.
- `ModelFit.multi_predict(new_data, ...)` -- several sub-models of one fit in one long
  frame (Chapter 83), and `ModelFit.tidy()` -- the coefficient table under broom column
  names (`term`/`estimate`/`std_error`/`statistic`/`p_value`).
- `@register_engine("model_type", "engine_name")` -- the decorator every engine file uses to
  wire itself into `py_parsnip.engine_registry.ENGINE_REGISTRY`; `list_engines()` reflects
  the registry's *current* contents, which depends on what has actually been imported so
  far (see pitfall below).

**How it composes with the rest of the stack.** `py_parsnip` is the one package every layer
above it (workflows, tune, workflowsets) ultimately calls into to do the actual model
fitting; it in turn depends only on `py_hardhat` (Layer 1) and `py_core` (Layer 0) --
never on `py_recipes`, `py_rsample`, or anything above it in the dependency graph. A
`Workflow` is, at its simplest, exactly a `ModelSpec` plus a preprocessor (formula or
`Recipe`) with `fit()`/`predict()` orchestration bolted on (see Chapter 7).

**Worked example** -- the full spec -> fit -> predict -> three-DataFrame cycle:

```python
import pandas as pd, numpy as np
from py_parsnip import linear_reg

np.random.seed(0)
n = 100
data = pd.DataFrame({
    "x1": np.random.normal(0, 1, n),
    "x2": np.random.normal(0, 1, n),
})
data["y"] = 3 + 2*data["x1"] - 1.5*data["x2"] + np.random.normal(0, 0.5, n)

spec = linear_reg()
print("bare spec:", spec)

try:
    spec.mode = "classification"       # frozen dataclass -> blocked
except Exception as e:
    print("mutation blocked:", type(e).__name__, "-", e)

spec2 = spec.set_engine("sklearn").set_mode("regression")
print("spec is spec2 (immutability -> new object):", spec is spec2)

fit = spec2.fit(data, "y ~ x1 + x2")     # data FIRST, formula SECOND
print("\npredict:\n", fit.predict(data.head(3)))

outputs, coefficients, stats = fit.extract_outputs()
print("\noutputs columns:", list(outputs.columns))
print("\ncoefficients:\n", coefficients[["variable", "coefficient", "std_error"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">bare spec: ModelSpec(model_type='linear_reg', engine='sklearn', mode='regression', args=mappingproxy({'intercept': True}), date_col=None, inner_n_jobs=None)
mutation blocked: FrozenInstanceError - cannot assign to field 'mode'
spec is spec2 (immutability -> new object): False

predict:
       .pred
0  3.770581
1  5.772048
2  6.834339

outputs columns: ['actuals', 'fitted', 'forecast', 'residuals', 'split', 'model', 'model_group_name', 'group', 'leverage', 'cooks_d', 'student_resid']

coefficients:
     variable  coefficient  std_error
0  Intercept     2.966570   0.048348
1         x1     2.033408   0.048059
2         x2    -1.477857   0.046815</div>

**Decision guidance: how many engines does a model type actually have, and does it
matter?** It matters more than the uniform interface suggests -- `boost_tree()` alone has 4
(`xgboost`/`lightgbm`/`catboost`/`hist_gradient`) with materially different defaults, categorical-encoding
requirements, and (per this codebase's confirmed landmines) different crash modes under
`OMP_NUM_THREADS`. (Not re-verified on the current library.) Before committing to a model type's default engine, check
`list_engines()` for what else is registered:

```python
from py_parsnip.engine_registry import list_engines
import py_parsnip  # importing the package triggers registration as a side effect

df = list_engines()
print("total model_type/engine rows (py_parsnip only, no py_bayes):", df.shape[0])
print(df[df["model_type"] == "linear_reg"])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">total model_type/engine rows (py_parsnip only, no py_bayes): 99
   model_type       engine
0  linear_reg      sklearn
2  linear_reg  statsmodels</div>

**Pitfall (OBSERVED).** `list_engines()` returns **99** rows from `py_parsnip.engines`
alone -- not the 103 that make up the full registered-engine count. The
remaining 4 are registered by `py_bayes.engines` (the `pymc`/`pymc_hierarchical` engines for
`linear_reg`, plus the `pymc` engines for `poisson_bayes`/`logistic_bayes`), which is a
separate top-level package this book's Chapter 22 imports explicitly. `py_parsnip` does not
import `py_bayes` eagerly; `get_engine()` imports it on the first request for a `pymc*`
engine it cannot find, so those specs still fit without an explicit import. `list_engines()`
reflects whatever has actually been imported into the process so far, not a static catalog
-- calling it in a script that only does `import py_parsnip` will silently under-report by
exactly the packages it hasn't imported, `py_bayes` included. If you need the true
103-registration count, `import py_bayes.engines` first; for a catalog that does not depend
on import state, use `py_core.list_models()`.

---

**Ensemble parallelism.** Tree engines set their own thread count through `Engine.apply_ensemble_n_jobs` (`py_parsnip/engine_registry.py`), which calls `resolve_ensemble_n_jobs` in `py_parsnip/utils/inner_parallel.py`. The rule is applied in order. An explicit `ModelSpec.inner_n_jobs` wins. Inside an outer parallel worker, the ensemble uses one thread. A lone sklearn forest (`rand_forest`, `extra_trees`, `bag_tree`) with at least `LARGE_FIT_MIN_ROWS = 2000` rows uses every core. Anything else keeps the estimator default. The boosting engines (xgboost, lightgbm, catboost) are only clamped to one thread inside an outer worker, because they already use every core by default. In the worker-pool path, `parallel_map` enters `outer_parallel_scope()` around each item (`py_workflows/parallel_utils.py`), which is what flags a worker as outer.

## py_recipes

**What problem this solves.** `py_recipes` is Layer 5: the feature-engineering layer that
sits between raw training data and `py_hardhat`'s formula-matrix conversion. Its job is to
let a user declare a sequence of transformations (lags, rolling windows, normalization,
encoding, ...) as **method calls chained on a `Recipe` object**, fit every transformation's
learned statistics on training data only (`prep()`), and then replay those exact learned
statistics against new data (`bake()`) -- the same train/predict asymmetry `py_hardhat`
enforces at the matrix level, but expressed as a readable, composable pipeline instead of a
formula string. 183 step methods live here, spanning imputation,
normalization, encoding, feature engineering, discretization, time series, financial
indicators, and five distinct feature-selection families (statistical filters, supervised,
causal, Phase 1, and Phase 2/3) -- covered unit-by-unit in this book's Chapter 35 and
Chapter 25. The package's mechanics are the topic here, and those chapters hold the step catalog.

**Key public API:**

- `recipe(data, formula) -> Recipe` -- the factory function (`recipe(formula, data)` is
  accepted too). `data` is a template: it is kept on `rec.template` and used to infer
  column roles/types, but nothing is fitted on it; the data to learn from is supplied later to
  `.prep()`.
- `Recipe.step_*(...)` -- 183 chainable methods. Each appends a step to the `Recipe` **in
  place** and returns that same object (unlike `ModelSpec`, a `Recipe` is mutable), so steps chain
  fluently: `recipe(data, "y ~ .").step_lag([...]).step_normalize().step_naomit()`.
- `Recipe.prep(data, training=True, fold_context=None, *, outcome=None) -> PreparedRecipe` --
  fits every step's learned statistics against `data` (train-time). Returns a **new**
  `PreparedRecipe` object, distinct from `Recipe`.
- `PreparedRecipe.bake(new_data) -> pd.DataFrame` -- applies the already-learned
  transformations to `new_data` (predict-time, or re-applied to the same training data to
  get the transformed training frame).
- `Recipe.preview(data, n=5) -> RecipePreview` -- a fast dry-run against just the first `n`
  rows, showing real column adds/removals/missingness without committing to a full `prep()`.
- Selectors from `py_recipes.selectors` (`all_numeric_predictors()`, `all_nominal()`,
  `starts_with(...)`, ...) -- callables passed as a step's `columns=` argument, resolved
  against the actual DataFrame at `prep()` time via `resolve_step_columns()`.

**How it composes with the rest of the stack.** `py_recipes` imports nothing from
`py_hardhat`: `bake()` returns an ordinary DataFrame (the worked example below still has its
`date` column), and the formula-to-matrix step happens afterwards, when `py_parsnip` fits a
model on the baked frame and calls `mold()` (and `forge()` at predict time).
`Workflow.add_recipe(rec)` is the normal way a `Recipe` reaches a `ModelSpec` in practice
(Chapter 7), and `py_tune`'s CV loops refit the workflow, and so re-`prep()` the recipe, once
per fold (or once per group, per `Workflow.fit_nested()`'s `per_group_prep` policy) to keep
fold-specific statistics from leaking across folds.

Three defaults decide what a step touches. A step whose column argument is omitted selects
`all_numeric_predictors()`, which leaves the formula outcome out: on this section's
`sales ~ .` data, `step_lag(lags=[1])` adds `temp_lag_1` only. When the data has no numeric
predictor at all (a univariate series), the same call falls back to the outcome and adds
`sales_lag_1`. Name the column (`step_lag(["sales"], ...)`, as below) or pass `all_numeric()`
to lag the outcome in the multivariate case. Value-changing transforms (`step_log`,
`step_sqrt`, `step_boxcox`, `step_yeojohnson`, `step_inverse`, `step_stationary`) keep the
source column and add a suffixed one: `step_log(["temp"])` adds `temp_log`, and
`inplace=True` overwrites instead (earlier versions overwrote by default). Rescaling steps
such as `step_normalize` still work in place. `step_lag` and `step_rolling` take `group_by=`
so that windows reset per series on stacked panel data (Chapter 35).

**Worked example** -- a small but realistic time-series recipe (lag + rolling feature +
normalization + NA-drop), showing the train-only-statistics guarantee in action:

```python
import pandas as pd, numpy as np
from py_recipes import recipe
from py_recipes.selectors import all_numeric_predictors

np.random.seed(1)
n = 60
dates = pd.date_range("2024-01-01", periods=n, freq="D")
data = pd.DataFrame({
    "date": dates,
    "sales": 100 + np.cumsum(np.random.normal(0.5, 3, n)),
    "temp": np.random.normal(15, 5, n),
})

rec = (
    recipe(data, "sales ~ .")
    .step_lag(["sales"], lags=[1, 7])
    .step_rolling(["sales"], window=7, stats=["mean"])
    .step_normalize(all_numeric_predictors())   # excludes the outcome by default policy
    .step_naomit()
)

prepped = rec.prep(data)
baked = prepped.bake(data)
print("baked columns:", list(baked.columns))
print("baked shape:", baked.shape, " (original n =", n, ")")

print("\nraw temp mean/std:  ", data["temp"].mean().round(2), data["temp"].std().round(2))
print("baked temp mean/std:", baked["temp"].mean().round(2), baked["temp"].std().round(2), " (z-scored in place)")
print("baked sales stays on the raw scale (outcome excluded from normalize):",
      baked["sales"].head(3).round(2).tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">baked columns: ['date', 'sales', 'temp', 'sales_lag_1', 'sales_lag_7', 'sales_rolling_7_mean']
baked shape: (53, 6)  (original n = 60 )

raw temp mean/std:   15.32 4.18
baked temp mean/std: -0.04 1.02  (z-scored in place)
baked sales stays on the raw scale (outcome excluded from normalize): [100.88, 102.33, 102.09]</div>

`prep()` learned `temp`'s mean/std from the 60-row training frame and applied that exact
transform in `bake()`; `sales` (the formula outcome) was excluded from
`all_numeric_predictors()` by the codebase's default-selector policy, so it survives
untouched for the model to actually predict.

**Decision guidance: `.prep()`/`.bake()` directly, or let `Workflow` do it?** Call `Recipe`
methods directly when developing/debugging a recipe interactively (Jupyter, this book's
examples) or when you need the baked frame for something outside the normal fit/predict
flow (e.g. handing engineered features to an external tool). In production model code, let
`Workflow.add_recipe(rec)` own the `prep`/`bake` lifecycle -- it guarantees `prep()` only
ever sees training data and `bake()` is called consistently at both fit and predict time,
which is easy to get subtly wrong hand-rolling the two calls yourself (see the composed
example's pitfall below).

**Pitfall 1 (OBSERVED).** `Recipe.preview(data, n=5)` dry-runs against only the **first 5
rows** by default. On a recipe with lag/rolling steps, 5 rows is frequently *smaller* than
the warm-up window those steps need, so `step_naomit()` legitimately drops all 5 rows and
`preview()` returns an empty `after` frame with `NaN` missingness percentages everywhere
(plus the `UserWarning` of Pitfall 2) --
not a bug (the method's own docstring explicitly warns "some steps ... may raise on a very
small `n`" as a real signal, not something to swallow), but a common first-encounter
surprise. Call `preview(data, n=15)` or larger for any recipe containing lag/rolling steps
to get a representative preview (on the worked example's lag-7/rolling-7 recipe, `n=15`
leaves 8 rows in `after`).

**Pitfall 2 (OBSERVED).** `step_naomit()` (and other row-dropping steps) will silently
empty a small assessment fold if lag/rolling warm-up NaNs exceed the fold's row count -- the
library emits a `UserWarning` for exactly this ("step_naomit removed all 5 rows -- the baked
frame is now EMPTY. This usually means lag/rolling warm-up NaNs ... exceed the size of the
data slice -- common in small CV assessment folds -- which silently corrupts
fitting/metrics"); `prepped.bake(data.tail(5))` on the worked example's recipe triggers it
and returns a `(0, 6)` frame. Treat that warning as a real signal when tuning small CV
assessment windows, or pass `step_naomit(error_on_empty=True)` to make it an error.

**`make_selector()` and `DatasetVariant` -- reusable column selectors and named feature
subsets.** Both live in `py_recipes/selector_factory.py` and are exported from `py_recipes`
top-level. They solve a different problem than the built-in `py_recipes.selectors` callables
(`all_numeric_predictors()`, `starts_with(...)`, etc.) covered above: instead of a
type/role-based selection, `make_selector()` builds a **name/substring**-based selection --
"every column containing `price`", "every column except these three" -- as a plain callable
that follows the exact same `columns=` contract every built-in selector does, so it drops
into any `step_*`'s `columns=` argument unmodified. `DatasetVariant` then wraps one such
selector plus free-form metadata (`stack`, `split`) into a stable, named handle, for sweeping
one model/recipe over several feature subsets ("price_only" vs. "macro" vs. "all") without
re-deriving the column list by hand each time.

`make_selector(mode, columns=None, *, patterns=None, ignore_case=False)` accepts four core
modes (the module also ships `include_starts_with`/`exclude_starts_with`/
`include_ends_with`/`exclude_ends_with` variants that the examples below omit): `"include"` (keep exactly
the named columns), `"exclude"` (keep every column except the named ones), `"include_contains"`
(keep columns whose name contains any of `patterns`), and `"exclude_contains"` (keep columns
whose name contains none of `patterns`). The returned callable carries a `.mode` attribute
(useful for introspecting a selector you were handed) and takes a DataFrame straight to a
`List[str]` of matching column names -- run against a 7-column panel-style dataset
(`date`, `sales`, `price`, `price_lag1`, `macro_cpi`, `macro_gdp`, `promo_flag`):

```python
import pandas as pd, numpy as np
from py_recipes import recipe, make_selector
from py_recipes.selectors import all_numeric_predictors

np.random.seed(11)
n = 40
dates = pd.date_range("2024-01-01", periods=n, freq="D")
data = pd.DataFrame({
    "date": dates,
    "sales": 100 + np.cumsum(np.random.normal(0.4, 2, n)),
    "price": 20 + np.random.normal(0, 1, n),
    "price_lag1": 20 + np.random.normal(0, 1, n),
    "macro_cpi": 300 + np.cumsum(np.random.normal(0.1, 0.3, n)),
    "macro_gdp": 2.1 + np.random.normal(0, 0.2, n),
    "promo_flag": np.random.randint(0, 2, n),
})

for mode, kwargs in [
    ("include",          dict(columns=["price", "macro_cpi"])),
    ("exclude",          dict(columns=["date", "sales"])),
    ("include_contains", dict(patterns="price")),
    ("exclude_contains", dict(patterns="macro")),
]:
    sel = make_selector(mode, **kwargs)
    print(f"{mode:<18} .mode={sel.mode!r:<20} -> {sel(data)}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">include            .mode='include'            -> ['price', 'macro_cpi']
exclude            .mode='exclude'            -> ['price', 'price_lag1', 'macro_cpi', 'macro_gdp', 'promo_flag']
include_contains   .mode='include_contains'   -> ['price', 'price_lag1']
exclude_contains   .mode='exclude_contains'   -> ['date', 'sales', 'price', 'price_lag1', 'promo_flag']</div>

Note `"include"`/`"exclude"` match on exact column names (`columns=`), while the
`*_contains` family matches on substrings (`patterns=`, falling back to `columns=` if
`patterns` is omitted) -- passing substrings to `columns=` under `mode="include"` does
**not** do fuzzy matching, it looks for those exact strings as column names (see Pitfall 3
below).

A `make_selector()` result is a first-class selector -- it works end-to-end through
`prep()`/`bake()` exactly like `all_numeric_predictors()` does, confirmed by wiring one
directly into `step_normalize()`'s `columns=`:

```python
import pandas as pd, numpy as np
from py_recipes import recipe, make_selector

np.random.seed(11)
n = 40
dates = pd.date_range("2024-01-01", periods=n, freq="D")
data = pd.DataFrame({
    "date": dates,
    "sales": 100 + np.cumsum(np.random.normal(0.4, 2, n)),
    "price": 20 + np.random.normal(0, 1, n),
    "price_lag1": 20 + np.random.normal(0, 1, n),
    "macro_cpi": 300 + np.cumsum(np.random.normal(0.1, 0.3, n)),
    "macro_gdp": 2.1 + np.random.normal(0, 0.2, n),
    "promo_flag": np.random.randint(0, 2, n),
})

rec = (
    recipe(data, "sales ~ .")
    .step_normalize(make_selector("include_contains", patterns="price"))
    .step_naomit()
)
baked = rec.prep(data).bake(data)
print("price   mean/std raw->baked:  ",
      data["price"].mean().round(3), data["price"].std().round(3), "->",
      baked["price"].mean().round(3), baked["price"].std().round(3))
print("macro_cpi untouched (not selected), head raw vs baked:",
      data["macro_cpi"].head(3).round(2).tolist(), "vs", baked["macro_cpi"].head(3).round(2).tolist())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">price   mean/std raw->baked:   20.032 0.961 -> -0.0 1.013
macro_cpi untouched (not selected), head raw vs baked: [299.64, 299.81, 299.96] vs [299.64, 299.81, 299.96]</div>

`price`/`price_lag1` (the two columns matching `"price"`) got z-scored; `macro_cpi` --
present in the data but not matched by the selector -- passed through `bake()` completely
unchanged, byte-for-byte, exactly as `all_numeric_predictors()`-style role selectors behave
for columns outside their scope.

`DatasetVariant(name, selector=None, stack=None, split=None)` is a frozen dataclass that
pairs one such selector with a stable name and two free-form metadata strings; `.columns(data)`
resolves the selector against a DataFrame (or returns all columns if `selector=None`), and
`.apply(data)` returns the actual column-subset DataFrame. Three variants over the same
dataset above -- a price-only subset, a macro-only subset, and an "everything" baseline
using `selector=None`:

```python
import pandas as pd, numpy as np
from py_recipes import recipe, make_selector, DatasetVariant

np.random.seed(11)
n = 40
dates = pd.date_range("2024-01-01", periods=n, freq="D")
data = pd.DataFrame({
    "date": dates,
    "sales": 100 + np.cumsum(np.random.normal(0.4, 2, n)),
    "price": 20 + np.random.normal(0, 1, n),
    "price_lag1": 20 + np.random.normal(0, 1, n),
    "macro_cpi": 300 + np.cumsum(np.random.normal(0.1, 0.3, n)),
    "macro_gdp": 2.1 + np.random.normal(0, 0.2, n),
    "promo_flag": np.random.randint(0, 2, n),
})

variants = [
    DatasetVariant("price_only", make_selector("include_contains", patterns="price"), stack="raw", split="train"),
    DatasetVariant("macro",      make_selector("include_contains", patterns="macro"), stack="raw", split="train"),
    DatasetVariant("all_predictors", None, stack="raw", split="train"),  # selector=None -> all columns
]
for v in variants:
    applied = v.apply(data)
    print(f"{v.name:<15} stack={v.stack!r:<6} .columns()={v.columns(data)}")
    print(f"{'':<15} .apply().shape={applied.shape}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">price_only      stack='raw'  .columns()=['price', 'price_lag1']
                .apply().shape=(40, 2)
macro           stack='raw'  .columns()=['macro_cpi', 'macro_gdp']
                .apply().shape=(40, 2)
all_predictors  stack='raw'  .columns()=['date', 'sales', 'price', 'price_lag1', 'macro_cpi', 'macro_gdp', 'promo_flag']
                .apply().shape=(40, 7)</div>

This is the pattern for sweeping the same downstream model over multiple feature subsets --
loop `variants`, call `.apply(data)` (or wire `.selector` straight into a shared `Recipe`'s
`step_*` calls, as above) for each, and each variant's `stack`/`split` fields travel along as
plain descriptive metadata for whatever comparison table collects the results (e.g. one row
per `variant.name` in a `WorkflowSet`-style leaderboard -- Chapter 11's
`WorkflowSet.rank_results()`), with no re-deriving of column lists by hand.

**Pitfall 3 (OBSERVED).** `mode="include"`/`"exclude"` match on **exact column names**, not
substrings -- `make_selector("include", patterns="price")` raises, because `patterns=` is
only consumed by the `*_contains`/`*_starts_with`/`*_ends_with` families; `"include"` and
`"exclude"` only ever read `columns=`, and reject an empty one outright:

```python
from py_recipes import make_selector

try:
    make_selector("include", patterns="price")   # patterns= ignored for "include"; columns= is empty
except ValueError as e:
    print(f"{type(e).__name__}:", e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ValueError: make_selector: mode='include' requires a non-empty 'columns' argument.</div>

That fails loudly and is easy to fix (pass `columns=`, or switch to `include_contains`). The
dangerous case is the **opposite failure mode: a `*_contains` selector that matches
zero columns raises nothing at all.** `make_selector("include_contains", patterns="zzz_nonexistent")(data)`
returns `[]`, not an error -- and wiring that empty-match selector straight into
`step_normalize()`'s `columns=` doesn't raise there either. The step just silently
normalizes **nothing**, and `bake()` returns every column unchanged:

```python
import pandas as pd, numpy as np
from py_recipes import recipe, make_selector

np.random.seed(11)
n = 40
dates = pd.date_range("2024-01-01", periods=n, freq="D")
data = pd.DataFrame({
    "date": dates,
    "sales": 100 + np.cumsum(np.random.normal(0.4, 2, n)),
    "price": 20 + np.random.normal(0, 1, n),
    "price_lag1": 20 + np.random.normal(0, 1, n),
    "macro_cpi": 300 + np.cumsum(np.random.normal(0.1, 0.3, n)),
    "macro_gdp": 2.1 + np.random.normal(0, 0.2, n),
    "promo_flag": np.random.randint(0, 2, n),
})

sel_empty = make_selector("include_contains", patterns="zzz_nonexistent")
print("selector on real data:", sel_empty(data))   # []

rec_bad = recipe(data, "sales ~ .").step_normalize(sel_empty).step_naomit()
baked_bad = rec_bad.prep(data).bake(data)
print("price mean/std -- still on the RAW scale, silent no-op:",
      baked_bad["price"].mean().round(3), baked_bad["price"].std().round(3))
print("raw price mean/std for comparison:                    ",
      data["price"].mean().round(3), data["price"].std().round(3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">selector on real data: []
price mean/std -- still on the RAW scale, silent no-op: 20.032 0.961
raw price mean/std for comparison:                     20.032 0.961</div>

`price`'s mean/std are identical before and after -- the normalize step ran, matched no
columns, and did nothing, with no warning at `prep()` or `bake()` time. A `DatasetVariant`
wrapping the same empty-match selector inherits this silently: `.columns()` returns `[]` and
`.apply()` returns a valid, zero-column `(40, 0)` DataFrame rather than raising -- which will
only surface downstream, as a confusing "no predictor columns" error from whatever model spec
consumes it. The practical guard: after building any `make_selector`/`DatasetVariant` from a
substring pattern, sanity-check `sel(data)` (or `variant.columns(data)`) is non-empty before
wiring it into a recipe step, especially when the pattern is typo-prone or comes from a
config file rather than a literal in code. Related: `patterns=`/`columns=` substring matching
is case-sensitive by default (`make_selector("include_contains", patterns="PRICE")(data)`
also returns `[]` against this dataset's lowercase `price` columns) -- pass
`ignore_case=True` if the matching should be case-insensitive.

**Added later:** `step_degree_days` (heating/cooling degree-day features with the base temperature chosen on the training data unless `base=` is given), `step_ragged_edge` (aggregates an incomplete current period using only data up to an `as_of` date), `step_inverse_log(smearing="duan")` and the `smearing_factor()` helper (Duan smearing, so back-transformed log forecasts estimate the mean rather than the median), the `chow_test` and `cusum_test` break tests, and `method="supf"` in `step_breakpoint_dummies`. The supervised likelihood encodings `step_lencode_bayes` / `step_lencode_glm` / `step_lencode_mixed`, `step_pca_sparse` and `step_umap` are taught in [Chapter 98](98-likelihood-encodings-and-embeddings.md).

---

## py_rsample

**What problem this solves.** `py_rsample` is Layer 3: chronological (and grouped) data
splitting for time series and panel data, where a plain random train/test split (sklearn's
`train_test_split`) would leak future information into the training set. Every split
function here respects row/date order and returns an object with `.training()`/`.testing()`
accessors rather than raw index arrays, so the split, the underlying data, and the
provenance travel together.

**Key public API:**

- `initial_time_split(data, prop=None, date_column=...) -> RSplit` -- a single chronological
  train/test split: the first `prop` fraction of rows (by date order; 0.75 when `prop` is
  omitted) become training, the rest become testing. `initial_split` is a plain alias (matches R's `rsample` naming for
  non-time-series data).
- `time_series_cv(data, date_column=..., initial=..., assess=..., slice_limit=...,
  cumulative=...) -> TimeSeriesCV` -- multiple rolling- or expanding-window CV folds.
  **Parameter names are `initial=`/`assess=`/`slice_limit=`, not `v=`** (the sklearn/R
  `vfold`-style name doesn't apply here). `cumulative=True` gives an expanding window (every
  fold's training set includes all prior folds' training + assessment rows); `False` gives a
  fixed-width rolling window instead.
- `time_series_nested_cv()` / `time_series_global_cv()` -- panel-aware variants (nested:
  per-group CV; global: shared fold boundaries pooled across groups). Both return a
  `{group: TimeSeriesCV}` dict. Despite the name, `time_series_nested_cv` is single-level
  CV per group. Nested (outer x inner) cross-validation is Chapter 82.
- `vfold_cv()` / `group_vfold_cv()` -- the non-time-series k-fold variants, for i.i.d. or
  grouped-but-not-chronological data.
- `RSplit.describe() -> pd.DataFrame` -- a single-row summary (`n_train`, `n_test`,
  `prop_train`, date ranges) for quickly sanity-checking a split without printing both
  DataFrames.
- `nested_resamples(data, outside, inside, ...) -> NestedResamples` -- a true outer x inner
  design for nested cross-validation (Chapters 82 and 102), and
  `audit_resamples(splits, date_column=None, target_horizon=0, ...) -> ResampleAudit` -- a
  look-ahead/overlap check on any set of folds, with `.ok` and `.findings` (Chapter 10).
  Chapter 91 covers `purged_cv`, `combinatorial_purged_cv` and `walk_forward_cv`.

**How it composes with the rest of the stack.** `py_rsample` sits below `py_workflows`/
`py_tune` in the dependency graph but is orchestrated *by* them at runtime: `fit_resamples()`
and every `tune_*()` method iterate over a `TimeSeriesCV`'s folds, calling
`Workflow.fit()`/`predict()` once per fold. `py_backtest`'s `VintageCV` is a related but
distinct concept -- point-in-time backtesting that also respects as-of-date availability,
not just chronological ordering (Chapter 28).

**Worked example** -- a single split plus an expanding-window CV, with real date boundaries:

```python
import pandas as pd, numpy as np
from py_rsample import initial_time_split, time_series_cv

np.random.seed(2)
n = 120
dates = pd.date_range("2024-01-01", periods=n, freq="D")
data = pd.DataFrame({"date": dates, "sales": 100 + np.cumsum(np.random.normal(0.3, 2, n))})

split = initial_time_split(data, prop=0.8, date_column="date")
print(split.describe())

cv = time_series_cv(data, date_column="date", initial="60 days", assess="14 days",
                     slice_limit=4, cumulative=True)
print("\nn folds:", len(cv))
for i, fold in enumerate(cv):
    tr, te = fold.training(), fold.testing()
    print(f"fold {i}: train n={len(tr)} ({tr['date'].min().date()}..{tr['date'].max().date()}), "
          f"test n={len(te)} ({te['date'].min().date()}..{te['date'].max().date()})")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  split_id  n_train  n_test  ...  train_end  test_start   test_end
0   Split1       96      24  ... 2024-04-05  2024-04-06 2024-04-29

[1 rows x 9 columns]

n folds: 4
fold 0: train n=60 (2024-01-01..2024-02-29), test n=14 (2024-03-01..2024-03-14)
fold 1: train n=74 (2024-01-01..2024-03-14), test n=14 (2024-03-15..2024-03-28)
fold 2: train n=88 (2024-01-01..2024-03-28), test n=14 (2024-03-29..2024-04-11)
fold 3: train n=102 (2024-01-01..2024-04-11), test n=14 (2024-04-12..2024-04-25)</div>

Note the expanding-window behavior confirmed directly: fold 0's training set is exactly the
`initial=` window (60 rows), and each subsequent fold's training set grows by exactly the
prior fold's `assess=` width (14 rows) -- `74 = 60 + 14`, `88 = 74 + 14`, `102 = 88 + 14` --
while every fold's assessment window stays a fixed 14 rows immediately following training.

![Horizontal bars for the single initial_time_split and the four expanding-window folds from January to May 2024. Training windows start on January 1 and grow from 60 to 102 days; each assessment window is 14 days.](../images/ch37_expanding_window_folds.png)

*The same splits as the printed table, drawn on a calendar. Training bars grow by 14 days a fold and the assessment bars slide forward.*

**Decision guidance: single split vs. CV, rolling vs. expanding?** Use
`initial_time_split()` for a quick, one-shot holdout evaluation (model comparison during
development, Chapter 5's baseline workflow). Use `time_series_cv()` once you need a
distribution of out-of-sample performance rather than a single point estimate (hyperparameter
tuning, model selection -- Chapters 10-15). Prefer `cumulative=True` (expanding window) when
more historical data should strictly help the model (most regression/trend-following
settings); prefer `cumulative=False` (fixed rolling window) when the data-generating process
plausibly drifts and older data should eventually be discarded rather than accumulated
(regime-changing series, high-frequency financial data -- Chapter 31).

**Pitfall (OBSERVED).** `slice_limit=` caps the **number of folds returned**, not a floor --
if the requested `initial=`/`assess=` windows don't fit into the data `slice_limit` times,
`time_series_cv()` silently returns fewer folds than asked: on the 120-row series above,
`slice_limit=10` with the same `initial="60 days"`/`assess="14 days"` returns 4 folds and no
warning. Check `len(cv)` against your requested `slice_limit` on short series rather than
assuming they match. Only when not even one fold fits does it raise (`initial="200 days"`
gives `ValueError: Not enough data to create any splits. Need at least 214 rows, have 120
rows`).

---

## Composing all five: a genuine end-to-end pipeline

The five packages in this section form a strict bottom-up dependency chain
(`py_core` -> `py_hardhat` -> `py_parsnip`, with `py_rsample` and `py_recipes` sitting
alongside/above `py_hardhat` and independent of each other), but at *runtime* a real
forecasting pipeline touches all five in one pass: split the data chronologically
(`py_rsample`), engineer features with train-only statistics (`py_recipes`), fit a model (`py_parsnip`,
which calls `py_hardhat`'s `mold()`/`forge()` on the baked frame and whose frozen
`ModelSpec`/`Blueprint` objects are made possible by `py_core`), and score out-of-sample
(`py_yardstick`, Chapter 9). This is exactly what `Workflow.fit()` automates end-to-end
(Chapter 7) -- the manual version below makes each package's contribution and hand-off
point explicit:

```python
import pandas as pd, numpy as np
from py_rsample import initial_time_split
from py_recipes import recipe
from py_recipes.selectors import all_numeric_predictors
from py_parsnip import linear_reg
from py_yardstick.metrics import metric_set, rmse, mae, r_squared

np.random.seed(7)
n = 150
dates = pd.date_range("2024-01-01", periods=n, freq="D")
data = pd.DataFrame({
    "date": dates,
    "temp": 15 + 10*np.sin(np.arange(n)/365*2*np.pi) + np.random.normal(0, 1, n),
})
data["sales"] = 200 + 3*data["temp"] + np.cumsum(np.random.normal(0, 1, n))

# 1. py_rsample: chronological split
split = initial_time_split(data, prop=0.8, date_column="date")
train, test = split.training(), split.testing()

# 2. py_recipes: prep on TRAIN ONLY, bake both
rec = (
    recipe(train, "sales ~ .")
    .step_lag(["sales"], lags=[1])
    .step_normalize(all_numeric_predictors())
    .step_naomit()
)
prepped = rec.prep(train)
train_baked = prepped.bake(train)
test_baked = prepped.bake(test)

# 3. py_parsnip (-> py_hardhat mold/forge internally): fit + predict
fit = linear_reg().set_engine("sklearn").fit(train_baked, "sales ~ temp + sales_lag_1")
test_preds = fit.predict(test_baked)

# 4. py_yardstick: score out-of-sample
scores = metric_set(rmse, mae, r_squared)(test_baked["sales"], test_preds[".pred"])
print("train_baked shape:", train_baked.shape, " test_baked shape:", test_baked.shape)
print("\nOOS metrics:\n", scores)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">train_baked shape: (119, 4)  test_baked shape: (29, 4)

OOS metrics:
       metric     value
0       rmse  2.701403
1        mae  2.441243
2  r_squared  0.822251</div>

**Pitfall (OBSERVED, composed-pipeline-specific).** `test` has 30 rows
(`int(0.2 * 150)`), but `test_baked` has only **29**. `prepped.bake(test)` runs
`step_lag(["sales"], lags=[1])` against `test` **in isolation** -- it does not automatically
carry the last row of `train` forward to seed `test`'s first lag, so `test`'s first row gets
a `NaN` for `sales_lag_1` and `step_naomit()` drops it. This is a real, easy-to-miss
information loss (not a leak) whenever you `bake()` a held-out split on its own rather than
through `WorkflowFit.predict()`, which prepends the training rows before baking a recipe
with history-dependent steps: the same recipe and model in a `workflow()` return all 30
predictions from `predict(test)`. If preserving every test row matters in a hand-rolled
pipeline (e.g. computing a metric over an exact, pre-agreed evaluation window), bake the
*full* dataset once with the train-prepped recipe and slice by date afterward (30 rows, no
`NaN` lag), rather than baking `train`/`test` as two independent calls.

**Added later: `purged_cv`.** `purged_cv(data, date_column=None, v=5, purge=0, embargo=0, target=None, drop_na_target=True)` builds k-fold splits for overlapping-label targets: `purge` drops the training rows (a row count or a period) just before each test block, where a label window would overlap it, and `embargo` drops a buffer after it; with both at 0 it is plain blocked k-fold. It returns a `PurgedCV` object (Chapter 91).

## py_workflows

**What problem this solves.** `py_workflows` is Layer 4: it composes a preprocessor
(formula string or `Recipe`) with a `ModelSpec` into one immutable pipeline object with a
single `fit()`/`predict()` surface, so calling code never has to remember to `prep()` a
recipe before `bake()`-ing it, or `mold()` before `forge()`-ing it, in the right order,
`Workflow` owns that lifecycle. On top of the single-model case, it also owns **panel/grouped
modeling** (`fit_nested()` → `NestedWorkflowFit`, one model per group) and a family of
staged/residual-correction and multi-round search helpers that sit above plain fit/predict.
This is the API most of this book's other chapters actually call, not `py_hardhat`'s raw
`mold()`/`forge()` or `py_recipes`' raw `prep()`/`bake()` (both covered in Chapter 37's
`py_hardhat`/`py_recipes` sections above).

**Key public API** (beyond `workflow()`/`Workflow`/`WorkflowFit`, covered in depth in
Chapter 7, and `fit_nested()`'s per-group basics, covered in Chapter 24):

- `NestedWorkflowFit.get_group_residuals() -> Dict[str, pd.Series]`: the lightweight
  accessor for per-group training residuals (`actuals - fitted`, train-split rows only) with
  no manual loop required.
- `NestedWorkflowFit.fit_residuals(residual_model_spec, n_iterations=1, verbose=False) ->
  NestedWorkflowFit`: fits a **stage-2 model on each group's training residuals** (features
  = the same predictor columns, target = the residual), for a per-group boosting-style
  correction on top of the base fit. Returns a **new** `NestedWorkflowFit` (`.residual_fits`
  populated); the original is untouched, same immutability discipline as `ModelSpec`.
- `IterationState` (`py_workflows.iteration_state`, also exported from `py_workflows`
  itself), a small JSON-backed round tracker for multi-round `WorkflowSet` search loops:
  `update(metrics_df, primary_metric="rmse", minimize=True, top_n=5)` consumes a
  `collect_metrics()`-shaped long DataFrame, advances `current_round`, updates
  `best_wflow_id`/`shortlist_ids`, and returns whether the search should stop: either it
  converged (relative improvement below `convergence_threshold`, default `1e-4`) or
  `patience` rounds (default 2) passed without improvement; `stop_reason` says which.
  `save(path)`/`IterationState.load(path)` round-trip it to disk between sessions.
- `recipe_needs_history(recipe)` / `bake_with_history(prepared_recipe, new_data, history_df,
  ...)` (`py_workflows.history_bake`), the internal machinery `WorkflowFit.predict()` /
  `.evaluate()` / `.conformal_predict()` / `.update()` all delegate to so that a recipe with
  lag/rolling/diff/ewm/expanding/pct_change/stationary steps gets **training history
  prepended** before baking new data, rather than losing its first rows to warm-up `NaN`s.
  Not usually called directly, but understanding it explains *why* `Workflow.predict()`
  behaves differently from calling `PreparedRecipe.bake()` yourself (see this chapter's
  `py_recipes`/`py_rsample` composed-pipeline pitfall above).

**How it composes with the rest of the stack.** `Workflow` is the thing `py_tune`'s
`tune_grid()`/`fit_resamples()`/`tune_bayes()`/etc. actually fit once per CV fold, and the
thing `py_workflowsets.WorkflowSet` fans out across formula×recipe×model combinations,
neither package re-implements fit/predict orchestration; both call into `Workflow`/
`WorkflowFit`. `IterationState` is the persistence layer `py_workflowsets.iterative_search`
(Chapter 14) drives round-over-round; it is a plain dataclass with no dependency on
`WorkflowSet` itself, so it is reusable for any custom multi-round loop.

**Worked example**: per-group residual (stage-2) boosting on a two-region panel, using
`get_group_residuals()` to inspect the base fit's error structure and `fit_residuals()` to
correct it, with the manual combined-prediction step the docstring says is required:

```python
import os
os.environ["OMP_NUM_THREADS"] = "1"
import pandas as pd, numpy as np
from py_workflows import workflow
from py_parsnip import linear_reg, rand_forest

np.random.seed(3)
n_per_group = 80
frames = []
for g, trend_max, wiggle_amp, wiggle_period in [("east", 20, 5, 6), ("west", 5, 2, 10)]:
    dates = pd.date_range("2023-01-01", periods=n_per_group, freq="D")
    trend = np.linspace(0, trend_max, n_per_group)
    base = 100 + trend + np.cumsum(np.random.normal(0, 1.5, n_per_group))
    wiggle = wiggle_amp * np.sin(np.arange(n_per_group) / wiggle_period)
    frames.append(pd.DataFrame({
        "date": dates, "region": g,
        "temp": np.random.normal(15, 4, n_per_group),
        "sales": base + wiggle,   # a nonlinear component a plain linear stage-1 model misses
    }))
data = pd.concat(frames, ignore_index=True)

wf = workflow().add_formula("sales ~ temp").add_model(linear_reg().set_engine("sklearn"))
nested_fit = wf.fit_nested(data, group_col="region")

resid = nested_fit.get_group_residuals()
for g, s in resid.items():
    print(f"{g}: n={len(s)}  mean={s.mean():.3f}  std={s.std():.3f}")

stage2_spec = rand_forest(trees=200).set_mode("regression").set_engine("sklearn")
boosted = nested_fit.fit_residuals(stage2_spec, verbose=True)
print("boosted is nested_fit (immutability):", boosted is nested_fit)

# manual combined prediction -- the docstring's documented requirement, not automated
test_east = data[data["region"] == "east"].tail(10).reset_index(drop=True)
stage1_pred = nested_fit.group_fits["east"].predict(test_east)
stage2_pred = boosted.residual_fits["east"].predict(test_east)
combined = stage1_pred[".pred"].values + stage2_pred[".pred"].values

from py_yardstick.metrics import rmse
r1 = rmse(test_east["sales"], stage1_pred[".pred"])["value"].iloc[0]
r2 = rmse(test_east["sales"], pd.Series(combined))["value"].iloc[0]
print(f"RMSE stage-1 only:   {r1:.4f}")
print(f"RMSE stage-1+stage2: {r2:.4f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">east: n=80  mean=-0.000  std=4.698
west: n=80  mean=0.000  std=6.854
  Group 'east' iter 1: residual fit done.
  Group 'west' iter 1: residual fit done.
fit_residuals() complete: 2 groups fitted.
boosted is nested_fit (immutability): False
RMSE stage-1 only:   8.3244
RMSE stage-1+stage2: 4.6200</div>

Note two real, useful things confirmed by this run: (1) a `UserWarning` fired during
`fit_nested()` itself, `per_group_prep=True requires a recipe preprocessor. Workflow uses
formula-only preprocessing. Falling back to per_group_prep=False.`, because the
`per_group_prep=True` default only applies to recipe-based workflows; a formula-only
workflow (like this example, and like `Workflow.add_formula()`'s simplest use) has no
recipe to prep per group, and the warning is the only signal; (2)
the residual correction worked here, RMSE nearly halved (8.32 → 4.62), because
the stage-1 linear model structurally cannot capture the sinusoidal `wiggle` term, and the
stage-2 random forest picked it up from the residual pattern instead.

**Decision guidance: `fit_residuals()` vs. just fitting a better stage-1 model?** Reach for
residual-stage boosting when you have a *good reason* the base model's functional form is
wrong for part of the signal (e.g. a linear trend model missing a known seasonal wiggle, or a
panel where one group's dynamics differ from the pooled fit) but want to keep the
base model's interpretability (coefficients still mean what they meant before). If you can
instead just swap in a more flexible base model (e.g. `gen_additive_mod` or `rand_forest`
directly), that is usually simpler and avoids the "predict on each stage and sum manually"
gap this example demonstrates. `fit_residuals(n_iterations=N>1)` chains further stages, each
correcting the previous stage's residual, a boosting recursion, but every
combined-prediction step must still be assembled by hand.

**Pitfall 1 (OBSERVED).** Combined stage-1+stage-2 prediction is **not automated**; there is
no `.predict()` on the boosted `NestedWorkflowFit` that sums both stages for you; you must
call `nested_fit.group_fits[group].predict(...)` and `boosted.residual_fits[group].predict(
...)` separately and add the `.pred` columns yourself, exactly as shown above. Forgetting the
stage-2 add-back silently just re-produces the stage-1-only prediction with no error.

**Pitfall 2 (OBSERVED).** `fit_nested(data, group_col, per_group_prep=True,
min_group_size=30, n_jobs=None, verbose=False, allow_pooled_fallback=False)` behaves
differently for recipe and formula workflows. With a recipe, each group's recipe is prepped
on that group's rows only, and a group with fewer than `min_group_size` rows is **skipped**
with a `UserWarning` (`Group 'tiny' has only 12 samples (minimum: 30). ... Skipping this
group because allow_pooled_fallback=False.`), so `group_fits` can hold fewer groups than the
data. Pass `allow_pooled_fallback=True` to fit such a group through a recipe prepped on all
groups pooled (the warning then says other groups' rows enter its preprocessing), or lower
`min_group_size`. With a formula-only workflow `per_group_prep` has nothing to act on: the
fit warns once, falls back to `per_group_prep=False`, and fits every group, including a
12-row one. Chapter 24 covers the per-group basics.

**Also worth knowing, `IterationState` and history-aware baking**, both used internally by
higher layers but usable directly:

```python
from py_workflows.iteration_state import IterationState
import pandas as pd

state = IterationState()
# metrics_df mirrors WorkflowSetResults.collect_metrics()'s long format
metrics_r1 = pd.DataFrame({"wflow_id": ["a", "b", "c"], "metric": ["rmse"] * 3, "mean": [2.10, 1.95, 2.40]})
converged1 = state.update(metrics_r1, primary_metric="rmse", minimize=True, top_n=2)
print("round 1:", state.current_round, state.best_wflow_id, state.shortlist_ids, converged1)

metrics_r2 = pd.DataFrame({"wflow_id": ["b", "c"], "metric": ["rmse"] * 2, "mean": [1.94, 2.05]})
converged2 = state.update(metrics_r2, primary_metric="rmse", minimize=True, top_n=2)
print("round 2:", state.current_round, state.best_wflow_id, converged2, state.best_metric_history)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">round 1: 1 b ['b', 'a'] False
round 2: 2 b False [1.95, 1.94]</div>

And `bake_with_history()` directly resolves the exact information-loss pitfall this chapter's
`py_recipes`/`py_rsample` composed-pipeline example found, `PreparedRecipe.bake(test)` on an
isolated split loses its first row(s) to lag warm-up, but the same recipe baked *with* the
preceding training history does not:

```python
import pandas as pd, numpy as np
from py_recipes import recipe
from py_workflows.history_bake import recipe_needs_history, bake_with_history

np.random.seed(11)
d = pd.DataFrame({
    "date": pd.date_range("2024-01-01", periods=40, freq="D"),
    "sales": 100 + np.cumsum(np.random.normal(0, 2, 40)),
})
train, test = d.iloc[:32].reset_index(drop=True), d.iloc[32:].reset_index(drop=True)
prepped = recipe(train, "sales ~ .").step_lag(["sales"], lags=[1]).step_naomit().prep(train)

print("recipe_needs_history:", recipe_needs_history(prepped))
print("naive bake(test) shape:      ", prepped.bake(test).shape, " (test has", len(test), "rows)")
print("bake_with_history(...) shape:", bake_with_history(prepped, test, history_df=train).shape)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">recipe_needs_history: True
naive bake(test) shape:       (7, 3)  (test has 8 rows)
bake_with_history(...) shape: (8, 3)</div>

This is exactly what `WorkflowFit.predict()`/`.evaluate()` do for you automatically, the
takeaway is not "call `bake_with_history` yourself," it's "prefer `Workflow.predict()` over
hand-rolled `PreparedRecipe.bake()` on an isolated split whenever a recipe has warm-up steps,"
now with the internal mechanism made visible. The rows it returns keep the index labels of `new_data`, even when the recipe has dropped interior rows. The helper tags each frame by its index before the combined bake and picks the test rows back out by that tag (`py_workflows/history_bake.py`, `_rows_from_history_bake`).

**Added later: adaptive conformal intervals.** `WorkflowFit.conformal_predict(..., method="aci", gamma=0.005)` runs adaptive conformal inference, which adjusts the working miscoverage level as errors are observed so coverage stays near nominal under drift; `NestedWorkflowFit.conformal_predict` runs it per group.

**Also exported from `py_workflows`.** `Calibrator` and `cal_apply` (post-hoc calibration of predictions, [Chapter 101](101-calibrators-forecast-comparison-and-unrankable-metrics.md)); `WorkflowFit.multi_predict` for several sub-models of one fit ([Chapter 83](83-predicting-sub-models-with-multi-predict.md)); and `WorkflowFit.update(new_data)` for sequential Bayesian updating (Chapter 41).

---

**Process pools.** `py_workflows/parallel_utils.py` registers `LOKY_START_METHOD` with the vendored loky once per process (`apply_loky_start_method`, called from `parallel_map` at line 383). joblib 1.6 does not read that environment variable on its own. The accepted methods are `loky`, `loky_init_main`, `spawn` and `forkserver`. `fork` is refused, because loky's reusable executor rejects it, so it is ignored.

## py_yardstick

**What problem this solves.** `py_yardstick` is Layer 6: a library of tidymodels-style metric
functions (most of them in `metrics.py`, about 2,850 lines, next to the smaller modules
`subpopulation`, `forecast_eval`, `curves`, `directions`, `residual_stats`,
`strategy_metrics` and `influence`) that all share one calling convention
(`metric(truth, estimate, **kwargs) -> DataFrame` with `metric`/`value` columns) so they
compose uniformly via `metric_set(*metrics)`. Chapter 9 covers the individual metrics
(RMSE/MAE/MAPE/R²/diagnostic tests/probabilistic metrics) in depth (this section instead
covers the module Chapter 9 does not touch at all: `py_yardstick.subpopulation`, which answers
a different question than "how good is the model overall") **where** is it good or bad, and
how do you turn that into an automated pass/fail gate.

**Key public API** (the `subpopulation` module, re-exported from `py_yardstick`):

- `group_evaluate(data, truth_col, pred_col, group_col, metrics, train_col=None) ->
  pd.DataFrame`: splits `data` by one or more `group_col` values and runs a `metric_set`
  (or a single metric / list of metrics) on each group independently. Returns a tidy
  `[group, metric, value, n_obs]` frame, the natural next step after a global `metric_set`
  call once you suspect performance is not uniform across segments.
- `slice_by_time(data, date_col, period="month") -> List[Tuple[str, pd.DataFrame]]`: bins a
  datetime column into `"day"`/`"week"`/`"month"`/`"quarter"`/`"year"` chronologically-sorted
  slices, meant to be looped over and fed into `group_evaluate` (there is no built-in
  time-and-metrics-in-one-call helper: you compose the two yourself, as the worked example
  below does).
- `slice_by_numeric(data, col, ...)`: the non-temporal analogue: bins a continuous or
  discrete numeric column into ranges for the same purpose (e.g. "does accuracy degrade for
  large-order customers").
- `AssertionSet`: a small fluent builder (`.add_assertion(group_name, metric, threshold,
  direction=)`) for turning `group_evaluate()`'s output into a pass/fail gate: `.check(...)`
  returns per-assertion pass/fail dicts, `.summary(...)` returns them as a DataFrame. Built
  for fairness monitoring / SLA compliance / CI-style quality gates on a model's per-segment
  performance, not just its aggregate metric.
- `metric_set(*metrics)` (Chapter 9) is the composition primitive every function above
  ultimately calls per group/slice, understanding `metric_set`'s own contract (each metric
  called with `truth, estimate`, plus `train=` for the two scale-free TS metrics) is a
  prerequisite for this section's pitfall below.

**How it composes with the rest of the stack.** `group_evaluate`/`slice_by_time` operate on
plain DataFrames with truth/prediction columns (typically `WorkflowFit.extract_outputs()`'s
`outputs` table, or a `WorkflowSet`/`tune_grid()` predictions frame) so they slot in *after*
any fit/predict step from `py_workflows`/`py_tune`, as a post-hoc diagnostic layer rather than
something wired into the fit loop itself. `AssertionSet` is deliberately fit/predict-agnostic:
it only ever consumes `group_evaluate()`'s output shape, so it works identically whether the
per-group predictions came from a `NestedWorkflowFit` (different models per group)
or a single pooled model evaluated per-segment after the fact (this example's case).

**Worked example**: diagnosing a regional bias a global metric would hide, gating on it with
`AssertionSet`, then checking whether the bias is stable over time with `slice_by_time`:

```python
import pandas as pd, numpy as np
from py_yardstick.metrics import rmse, mae, r_squared, metric_set
from py_yardstick.subpopulation import group_evaluate, slice_by_time, AssertionSet

np.random.seed(5)
n = 90
dates = pd.date_range("2024-01-01", periods=n, freq="D")
region = np.random.choice(["north", "south"], n)
truth = 100 + np.cumsum(np.random.normal(0.2, 2, n))
noise = np.where(region == "north", np.random.normal(0, 1, n), np.random.normal(3, 1, n))
pred = truth + noise   # south has a systematic +3 bias baked in
data = pd.DataFrame({"date": dates, "region": region, "truth": truth, "pred": pred})

ev = group_evaluate(data, "truth", "pred", "region", metric_set(rmse, mae, r_squared))
print(ev)

assertions = (
    AssertionSet()
    .add_assertion("north", "rmse", 1.5, direction="lte")
    .add_assertion("south", "rmse", 1.5, direction="lte")
)
print(assertions.summary(ev))

slices = slice_by_time(data, "date", period="month")
month_ev = pd.concat(
    [group_evaluate(df.assign(_slice=label), "truth", "pred", "_slice", metric_set(rmse, mae))
     for label, df in slices],
    ignore_index=True,
)
print(month_ev)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">   group     metric     value  n_obs
0  north       rmse  0.980219     42
1  north        mae  0.800155     42
2  north  r_squared  0.988849     42
3  south       rmse  2.990274     48
4  south        mae  2.848496     48
5  south  r_squared  0.908248     48
   group metric  threshold direction    actual  passed
0  north   rmse        1.5       lte  0.980219    True
1  south   rmse        1.5       lte  2.990274   False
     group metric     value  n_obs
0  2024-01   rmse  2.174401     31
1  2024-01    mae  1.860229     31
2  2024-02   rmse  2.166836     29
3  2024-02    mae  1.701860     29
4  2024-03   rmse  2.495525     30
5  2024-03    mae  2.110442     30</div>

The regional split immediately shows what a single pooled RMSE would hide, north's RMSE
(0.98) is roughly a third of south's (2.99), and `AssertionSet` correctly fails the south
segment against a 1.5 threshold both segments were held to equally. The monthly slice, by
contrast, is fairly flat (RMSE 2.17 → 2.17 → 2.50), confirming the bias is a **persistent
regional** effect, not a **time-drifting** one, which is exactly the diagnostic question
`slice_by_time` vs. `group_evaluate(..., "region", ...)` are each built to answer.

**Decision guidance: `group_evaluate` vs. hand-rolling `data.groupby(...).apply(...)`?**
`group_evaluate` is worth reaching for specifically because it normalizes the output shape
(`[group, metric, value, n_obs]`) regardless of how many metrics or group columns you pass;
that uniform shape is what lets `AssertionSet.check()` consume it generically and what makes
concatenating multiple slices (as the `slice_by_time` loop above does) trivial. A hand-rolled
`groupby` is fine for a one-off look but does not compose with `AssertionSet` or with each
other the way this module's functions do.

**Pitfall 1 (OBSERVED).** `group_evaluate(..., metrics=metric_set(rmse, mase))` **without**
passing `train_col=` does not raise, `mase` (and `rmsse`), which need a training-outcome
series to compute their naive-forecast scaling factor, are silently dropped from the output
with a `UserWarning` per group per metric, with no hard failure:

```python
import warnings
import pandas as pd, numpy as np
from py_yardstick.metrics import metric_set, rmse, mase
from py_yardstick.subpopulation import group_evaluate

np.random.seed(9)
truth2 = 100 + np.cumsum(np.random.normal(0, 1, 30))
data2 = pd.DataFrame({
    "truth": truth2, "pred": truth2 + np.random.normal(0, 1, 30),
    "grp": ["x"] * 15 + ["y"] * 15,
})

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    out = group_evaluate(data2, "truth", "pred", "grp", metric_set(rmse, mase))  # no train_col=
print(out)               # only 'rmse' rows appear -- 'mase' silently absent
print(caught[0].message)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  group metric     value  n_obs
0     x   rmse  1.187260     15
1     y   rmse  1.185284     15
Metric 'mase' requires a training series via 'train' but none was provided; skipping this metric. Thread the fold's training outcomes through as metric_set(...)(truth, estimate, train=train) to compute it.</div>

Confirmed real: a `metric_set` containing `mase`/`rmsse` next to ordinary metrics silently
returns fewer rows than metrics requested unless `train_col=` is supplied, worth checking
`out["metric"].unique()` against what you actually asked for before trusting a subpopulation
report is complete, especially in an automated pipeline where a dropped row is easy to miss.

**Pitfall 2 (OBSERVED).** `group_evaluate` raises a clear `ValueError` for a missing
`group_col`/`truth_col`/`pred_col` (`"group_col 'nonexistent_col' not found in data"`,
confirmed), well-behaved, unlike the silent-skip behavior above; the inconsistency (hard
error for a bad column name, soft skip for a metric missing its required argument) is worth
knowing rather than assuming both failure modes behave the same way.

**Added later: forecast-evaluation functions** (module `forecast_eval`, re-exported from `py_yardstick`): `dm_test(e1, e2, h=1, loss="squared", hln=True, alternative="two-sided")` for Diebold-Mariano comparison of two forecast-error series, `crps_from_quantiles` and `quantile_score_grid` for quantile forecasts, `newsvendor_cost(truth, quantile_forecasts, cu, co)`, the `bias` and `tracking_signal` metrics, and `pit_values`, `pit_histogram` and `reliability_data` for calibration checks.

**Added later: metrics that refuse to rank.** `py_yardstick.resolve_metric_direction(name)` is where ranking calls (`TuneResults.select_best`/`show_best` without `maximize=`, `rank_results`, stack blending) get `"minimize"` or `"maximize"` from; an unknown name is minimized. It raises `ValueError` for the five `TARGET_VALUED_METRICS` (`bias`, `durbin_watson`, `interval_coverage`, `me`, `tracking_signal`), for example `'me' is best when closest to 0.0, not when largest or smallest, so it cannot rank candidates.`, and for the twelve `DIAGNOSTIC_METRICS` (`runs_test`, `ljung_box`, `shapiro_wilk`, `adf_test` and their `*_stat`/`*_p` rows): `'ljung_box_p' is a diagnostic test (a test statistic and a p-value), not a score, so it cannot rank candidates.` Rank by a loss instead, or opt in with `register_metric_direction(name, direction)`. [Chapter 101](101-calibrators-forecast-comparison-and-unrankable-metrics.md) works through it.

---

## py_tune

**What problem this solves.** `py_tune` is Layer 7: hyperparameter search over a `Workflow`
containing `tune()` placeholders, evaluated by repeatedly fitting across CV folds
(`py_rsample`) and scoring with `py_yardstick`. Chapters 12–15 already cover the *methods*
(grid search, Bayesian optimization, simulated annealing, ANOVA/win-loss racing, **and
`tune_genetic`**: Chapter 14 now lists all five iterative methods). This section keeps the
longer executed `tune_genetic` / `finalize_workflow()` walkthrough and the elitism
`show_best` pitfall; do not treat this page as the only home for the eighth method.

**Key public API** (Chapter 14 now includes `tune_genetic` in the iterative table; this
section is the executed walkthrough):

- `tune_genetic(workflow, resamples, param_info=None, metrics=None, control=None, n_jobs=None,
  verbose=False, seed=None, use_raw_evaluator=False) -> TuneResults`: population-based search via selection/crossover/mutation with
  elitism (`elite_count` individuals carried forward unchanged each generation), instead of a
  fixed grid or a single-point Bayesian surrogate.
- `GeneticControl` / `control_genetic(population_size=50, n_generations=25, crossover_rate=0.8,
  mutation_rate=0.1, elite_count=2, selection_method='tournament', no_improve=10, ...)`, the
  method's tunable meta-parameters; `no_improve` gives it its own early-stopping criterion
  independent of `n_generations`.
- `TuneResults`: the shared result container for **all 8** tuning methods (`.method` records
  which one produced it): `.metrics`, `.select_best(metric, maximize=)`,
  `.show_best(metric, n=5, maximize=)`, `.select_by_one_std_err(metric, maximize=)`,
  `.select_by_pct_loss(metric, order_by=, limit=2)`. When `maximize` is omitted the
  direction is inferred from the metric name. Chapters 13–15 already demonstrate these on
  grid/Bayesian/racing results; they work identically here.
- `finalize_workflow(workflow, best_params) -> Workflow`: replaces every `tune()`
  placeholder in `workflow` with the corresponding value from `best_params` (a dict or a
  one-row DataFrame, typically `results.select_best(...)`'s return value directly),
  returning a plain, immediately-fittable `Workflow`. `fit_best(results, metric=)`
  (Chapter 13) chains `select_best`, `finalize_workflow` and `fit` in one call.

**How it composes with the rest of the stack.** Every `py_tune` method takes a `Workflow`
(Layer 4) and a resampling object (Layer 3, `py_rsample`) and internally calls
`Workflow.fit()`/`.predict()` once per fold per candidate configuration, scoring with
`py_yardstick` metrics; none of the 8 methods reimplement fit/predict. `py_workflowsets`
(below) wraps every one of these 8 as a `WorkflowSet.tune_X()` method, fanning the same search
out across multiple preprocessor/model combinations at once rather than one fixed `Workflow`.

**Worked example**: genetic-algorithm tuning of a random forest's `trees`/`min_n` against a
mildly nonlinear target, then `finalize_workflow()` to turn the winning configuration into a
fittable workflow (contrasted with Chapter 13's manual-respec approach):

```python
import os
os.environ["OMP_NUM_THREADS"] = "1"
import pandas as pd, numpy as np
from py_workflows import workflow
from py_parsnip import rand_forest
from py_rsample import vfold_cv
from py_tune import tune_genetic, control_genetic, finalize_workflow, tune

np.random.seed(21)
n = 150
data = pd.DataFrame({"x1": np.random.normal(0, 1, n), "x2": np.random.normal(0, 1, n)})
data["y"] = 3 + 2 * data["x1"] - 1.5 * data["x2"] ** 2 + np.random.normal(0, 0.5, n)

wf = workflow().add_formula("y ~ x1 + x2").add_model(
    rand_forest(trees=tune(), min_n=tune(), engine="sklearn").set_mode("regression")
)
folds = vfold_cv(data, v=5, seed=21)   # without seed= the folds differ on every run
ctrl = control_genetic(population_size=10, n_generations=5, elite_count=1, no_improve=3)

results = tune_genetic(
    wf, folds,
    param_info={"trees": {"range": (50, 300), "type": "int"}, "min_n": {"range": (2, 20), "type": "int"}},
    control=ctrl, seed=42,
)
print(f"method={results.method}  n_evaluated_rows={len(results.metrics)}  "
      f"configs={results.metrics['.config'].nunique()}  "
      f"distinct={len(results.grid[['min_n', 'trees']].drop_duplicates())}")

best = results.select_best("rmse", maximize=False)
print("select_best:", best)
print(results.show_best("rmse", n=5, maximize=False))

print("\nbefore finalize, spec.args:", {k: type(v).__name__ for k, v in wf.spec.args.items()})
final_wf = finalize_workflow(wf, best)
print("after finalize,  spec.args:", final_wf.spec.args)
final_fit = final_wf.fit(data)
_, _, stats = final_fit.extract_outputs()
print(stats[stats["metric"] == "rmse"])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">method=genetic  n_evaluated_rows=825  configs=55  distinct=15
select_best: {'min_n': 3, 'trees': 294}
       .config      mean  min_n  trees
0  config_0048  1.178785      3    294
1  config_0049  1.178785      3    294
2  config_0046  1.178785      3    294
3  config_0032  1.188387      2    294
4  config_0042  1.188387      2    294

before finalize, spec.args: {'trees': 'TuneParameter', 'min_n': 'TuneParameter'}
after finalize,  spec.args: {'trees': 294, 'min_n': 3}
   split metric     value        model model_group_name   group
0  train   rmse  0.537614  rand_forest                   global
</div>

Two real things confirmed by this run: (1) `finalize_workflow()` cleanly turns each `tune()`
placeholder (a real `TuneParameter` object inside `spec.args`; its repr is
`tune(id='tune_<number>')`, and the number changes from run to run, so the block prints the
type name instead) into the concrete winning value, in one call, without hand-reconstructing
the `ModelSpec` the way Chapter 13's main worked example does; (2) `show_best`'s top 5 rows
here are not 5 distinct configurations: `config_0048`/`0049`/`0046` all share
`min_n=3, trees=294, mean=1.178785`, and `config_0032`/`0042` share `min_n=2, trees=294`.
The cause is not elitism: the `elite_count` individuals keep their earlier fitness and are
not scored again (`py_tune/genetic.py`). Every *child* is scored under a new `.config` id,
though, and a child is often an exact copy of a parent (crossover is skipped with
probability `1 - crossover_rate`, mutation touches each gene with probability
`mutation_rate`) or rounds to the same integers. So this run scored 55 configurations (10
initial + 5 generations of 9 children) that hold only 15 distinct `(min_n, trees)` pairs.

> **Note:** `vfold_cv(data, v=5)` without `seed=` draws different folds on every run, even
> after `np.random.seed(...)` (it uses `np.random.default_rng(seed)`), and `tune_genetic`'s
> own `seed=` does not fix the folds. Pass both seeds for a reproducible search, as above.

**Decision guidance: `tune_genetic` vs. the other 7 methods?** Genetic algorithms shine on
**mixed/complex parameter spaces** (categorical + continuous + integer together, or spaces
with awkward interactions a grid or a smooth Bayesian surrogate handles poorly) and when you
want a *population* of good-enough solutions rather than a single point estimate, but they
cost more evaluations than racing methods for the same final quality on simple, well-behaved
spaces (825 fold-metric rows here, 55 configurations x 5 folds x 3 default metrics, for a
search over just 2 integer parameters on 150 rows:
compare Chapter 13's grid search or Chapter 14's racing methods, which reach a comparable
answer with far fewer evaluations on a space this simple). Reach for it when `tune_bayes`
(Chapter 14) has struggled with a multi-modal or mixed-type space; skip it as a default
first choice.

**Pitfall (OBSERVED).** `show_best()`'s top-N rows can be **duplicate configurations**, not N
distinct candidates, confirmed above (5 rows, 2 distinct `(min_n, trees)` pairs). Don't assume
`show_best(n=5)` gives you 5 different things to compare; ask for more rows and call
`.drop_duplicates(["min_n", "trees"])` before presenting a "top 5" table to a stakeholder.

**Added later: nested cross-validation and selection rules.** Picking the best configuration
and reporting its CV score from the same folds is optimistic. `nested_tune(workflow,
resamples, tuner="grid", select=..., seed=...)` runs any of the seven tuners (`py_tune.TUNERS`)
on each inner resample set of a `py_rsample.nested_resamples(data, outside, inside)` design
and scores the tune-then-select procedure on the outer splits; `nested_tune_genetic` and the
other `nested_tune_*` wrappers keep each tuner's own arguments, and `nested_final_fit(results,
workflow)` replays the recorded procedure on all rows and returns a `NestedFinalFit` to
deploy. `SelectionRule("best"|"one_std_err"|"pct_loss"|"desirability", metric=, ...)` states
how each fold picks its candidate.
[Chapter 82](82-nested-cross-validation.md) teaches the design and
[Chapter 102](102-nested-tuning-with-every-tuner.md) runs it with the genetic, racing and
annealing tuners.

---

## py_workflowsets

**What problem this solves.** `py_workflowsets` is Layer 8: it fans a single tuning/evaluation
call (any of `py_tune`'s 8 methods, or plain `fit_resamples`) out across a **cross product** of
preprocessors (formulas or recipes) and model specs, collecting all results into one
comparable table, Chapters 11 and 15 cover `WorkflowSet.from_cross()`, `collect_metrics()`,
`rank_results()`, and large-scale formula/recipe screening in real depth. This section adds **`auto_ml()`**, a capstone function no other chapter runs,
which wraps data analysis + preset model/recipe selection + CV + ranking into one call, and
re-ranks its results with **`WorkflowSetResults.desirability()`/`.pareto()`**, the two multi-objective ranking methods
(root CLAUDE.md documents both in detail; Chapters 15 and 38 also run them).

**Key public API** (beyond `WorkflowSet.from_cross`/`collect_metrics`/`rank_results`/
`autoplot`, Chapter 11; formula/recipe generation, Chapter 15):

- `auto_ml(data, outcome, *, preset="quick", date_column=None, group_column=None, cv=None,
  metrics=None, n_jobs=-1, verbose=True, mode="regression", formula=None,
  suppress_warnings=False, model_type=None, seed=42) -> AutoMLResults` (auto-detects a date
  column, picks a preset model set (`"quick"`/`"interpretable"`/`"full"`/`"time_series"`/
  `"boosting"`), builds a small recipe set, cross-validates the resulting `WorkflowSet`, and
  returns ranked results plus convenience accessors) the closest thing this codebase has to
  a one-line "just try some reasonable things" entry point.
- `AutoMLResults.leaderboard(metric=None, n=10)` / `.best_model(metric=None)` /
  `.predict(new_data, metric=None)`: ranked comparison table, the single best fitted
  `WorkflowFit`, and predictions from it, all in one object rather than three separate manual
  steps through a raw `WorkflowSetResults`.
- `WorkflowSetResults.desirability(targets, weights=None) -> pd.DataFrame` (Derringer-Suich
  scoring against **absolute** domain thresholds (not the observed range, unlike
  `rank_results()`): each metric maps to a 0–1 ramp via `low`/`high` bounds, combined by a
  **weighted geometric mean** with zero-tolerance) any metric scoring 0 zeroes the whole
  composite.
- `WorkflowSetResults.pareto(metrics, return_all=True) -> pd.DataFrame`: the NSGA-II
  non-dominated front over a chosen metric set (`{"rmse": "minimize", "r_squared":
  "maximize"}`-style), for multi-objective comparison without collapsing to one score.
  Under the hood it imports `fast_non_dominated_sort` directly from
  `py_recipes.utils.nsga2` (`from py_recipes.utils.nsga2 import fast_non_dominated_sort`,
  `py_workflowsets/workflow_set_results.py`) rather than re-implementing dominance ranking,
the same module-level primitive (alongside its sibling `dominates()`) that
  `NSGAII.fast_non_dominated_sort` delegates to for the GA feature-selection step's
  NSGA-II mode (Chapter 33). Root CLAUDE.md calls this out by name as "the single source
  of truth" shared between the two; `pareto()`'s own docstring is explicit that "no
  `NSGAII` object … is needed" to reuse it. Practical payoff: a `pareto_rank=0` front from
  `WorkflowSetResults.pareto()` and a `pareto_rank=0` front from the GA selection step come
  from literally the same ranking code, so their `pareto_rank` semantics are guaranteed
  consistent rather than independently-implemented-and-hopefully-compatible.
- `MetricSet({metric: weight}, primary=...)`: a reusable weighted metric mapping that
  `rank_results()`, `promote()` and `pct_improvement_over_baseline()` accept. It is defined in
  `py_workflowsets/metric_set.py` and is **importable only via
  `py_workflowsets.metric_set` or `py_workflowsets.workflowset`**: it is not re-exported from
  `py_workflowsets/__init__.py`, so `from py_workflowsets import MetricSet` raises
  `ImportError`. Repeated here because it is exactly the kind of import surprise
  a reader reaching this package-level section is likely to hit first.
- Not covered here: nested cross-validation over a whole set (`nested_workflow_map()`,
  `nested_tune_per_group()`; Chapters 82 and 102) and the multi-round formula search
  `iterative_search()` (Chapter 14).

**How it composes with the rest of the stack.** `WorkflowSet` (and therefore `auto_ml`, which
builds one internally) calls `py_tune`'s methods once per workflow in the cross product, the
"outer" parallelism root CLAUDE.md's dashboard notes describe. `AutoMLResults.best_model()`
returns a real `WorkflowFit` (Layer 4), so anything that accepts a `WorkflowFit` elsewhere in
the stack (`fit.explain()` (SHAP via `py_interpret`), `py_yardstick`'s subpopulation tools above, `py_mlflow`
logging) accepts `auto_ml()`'s output directly with no adapter needed.

**Worked example**: `auto_ml()` end-to-end on a small synthetic dataset, then re-ranking the
same fitted results with `desirability()` and `pareto()` for two different multi-objective
views of the same 6 workflows:

```python
import os
os.environ["OMP_NUM_THREADS"] = "1"
import pandas as pd, numpy as np
from py_workflowsets import auto_ml
from py_rsample import vfold_cv

np.random.seed(30)
n = 200
data = pd.DataFrame({
    "x1": np.random.normal(0, 1, n),
    "x2": np.random.normal(0, 1, n),
    "x3": np.random.choice(["a", "b", "c"], n),
})
data["y"] = 3 + 2 * data["x1"] - 1.5 * data["x2"] + (data["x3"] == "b") * 2 + np.random.normal(0, 0.5, n)

folds = vfold_cv(data, v=5, seed=42)   # the same folds auto_ml() builds itself with cv=None, seed=42
result = auto_ml(data, outcome="y", preset="quick", cv=folds, n_jobs=1, verbose=False)
print(result.preset_info)

lb = result.leaderboard()
print(lb[["rank", "wflow_id", "preprocessor", "model", "rmse_mean", "mae_mean", "r_squared_mean"]].to_string())

preds = result.predict(data.head(3))
print(preds)

ws_results = result.results   # the underlying WorkflowSetResults
ranked = ws_results.desirability(
    targets={
        "rmse": {"goal": "minimize", "low": 0.4, "high": 1.2},
        "r_squared": {"goal": "maximize", "low": 0.7, "high": 0.98},
    },
)
print(ranked[["wflow_id", "preprocessor", "model", "desirability"]].to_string())

front = ws_results.pareto(metrics={"rmse": "minimize", "r_squared": "maximize"}, return_all=False)
print(front[["wflow_id", "preprocessor", "model", "pareto_rank", "rmse", "r_squared"]].to_string())

twins = lb.set_index("wflow_id")["rmse_mean"]
print("linear_reg twins equal to 12 decimals:",
      round(twins["basic_linear_reg"], 12) == round(twins["formula_1_linear_reg"], 12))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Preset: quick
Workflows: 6
Data: 200 rows, 3 predictors (2 numeric, 1 categorical, 0 datetime)
Small dataset detected (&lt;1000 rows).
   rank               wflow_id preprocessor        model  rmse_mean  mae_mean  r_squared_mean
3     1   formula_1_linear_reg      formula   linear_reg   0.508442  0.416570        0.965883
0     2       basic_linear_reg       recipe   linear_reg   0.508442  0.416570        0.965883
2     3          basic_xgboost       recipe   boost_tree   0.901604  0.712651        0.890039
5     4      formula_1_xgboost      formula   boost_tree   0.901604  0.712651        0.890039
1     5      basic_rand_forest       recipe  rand_forest   1.039855  0.788297        0.858096
4     6  formula_1_rand_forest      formula  rand_forest   1.039855  0.788297        0.858096
      .pred
0 -1.163832
1  5.280700
2  4.184367
metric               wflow_id preprocessor        model  desirability
0        formula_1_linear_reg      formula   linear_reg      0.906016
1            basic_linear_reg       recipe   linear_reg      0.906016
2           formula_1_xgboost      formula   boost_tree      0.503146
3               basic_xgboost       recipe   boost_tree      0.503146
4           basic_rand_forest       recipe  rand_forest      0.336196
5       formula_1_rand_forest      formula  rand_forest      0.336196
metric              wflow_id preprocessor       model  pareto_rank      rmse  r_squared
0       formula_1_linear_reg      formula  linear_reg            0  0.508442   0.965883
linear_reg twins equal to 12 decimals: True</div>

The `"formula_1_*"` and `"basic_*"` twins agree on every metric to the printed precision, and
`desirability()` scores them identically. The Pareto front holds one workflow out of 6:
`linear_reg` dominates both `boost_tree` and `rand_forest` on *both* chosen metrics, so
the front collapses to the best model and does not trade the two objectives off. Only one of
the two `linear_reg` twins is on it, for the reason given in the pitfall below.

**Decision guidance: `auto_ml()` vs. building a `WorkflowSet` by hand?** `auto_ml()` is worth
reaching for during **early exploration**, "what's a reasonable first model for this data",
specifically because it also runs `_analyze_data()` for you (`preset_info` reports predictor
counts/types and flags like `is_small`) and picks a matching model set. Once you know which 2–3
models actually matter for your problem, building a `WorkflowSet.from_cross()` by hand
(Chapter 11) gives you real control over the preprocessor/model grid instead of a fixed preset, and avoids `auto_ml()`'s duplicated-compute cost (the pitfall below).

**Pitfall (OBSERVED, real defect).** `auto_ml()`'s `"quick"` preset's `"formula_1_*"` and `"basic_*"` wflow_id twins are the same
model: `rmse_mean`/`mae_mean`/`r_squared_mean` match to the printed precision for every
model, and to 12 decimal places for `linear_reg` (last line of the output above). The auto-generated "basic" recipe (median imputation
plus normalisation) changes nothing these three models can see relative to the bare formula.
`auto_ml(preset="quick")` therefore fits and cross-validates **2x** more
workflows than it needs to (6 where only 3 are distinct), and the `leaderboard()` shows
each result twice. The twins are not always bit-identical: in the run above the two
`linear_reg` rows differ in the last floating-point bits (about 3e-16 in `rmse`; the tree
twins are exactly equal), and `pareto()` compares raw floats, so it puts one `linear_reg`
twin on the front and gives the other `pareto_rank` 1. Which
twin wins that coin toss depends on the split, so read a `pareto_rank` difference between two
workflows with equal printed metrics as a tie.

> **Note:** the `"basic_*"` recipe workflows model the outcome you declare, whatever it is
> called. `_build_recipes()` builds each recipe as `recipe(f"{outcome} ~ .")`, so the recipe
> knows its outcome and `step_normalize()` leaves it alone (earlier versions called
> `recipe()` with no formula, and for an outcome not named `y`/`target`/`outcome` the
> `"basic_*"` workflows z-scored it and fitted the first numeric column instead). Renaming
> the outcome of the worked example to `"revenue"` gives the same leaderboard as before:

```python
import os
os.environ["OMP_NUM_THREADS"] = "1"
import pandas as pd, numpy as np
from py_workflowsets import auto_ml
from py_rsample import vfold_cv
from py_recipes import recipe

np.random.seed(30)
n = 200
data = pd.DataFrame({
    "x1": np.random.normal(0, 1, n),
    "x2": np.random.normal(0, 1, n),
    "x3": np.random.choice(["a", "b", "c"], n),
})
data["y"] = 3 + 2 * data["x1"] - 1.5 * data["x2"] + (data["x3"] == "b") * 2 + np.random.normal(0, 0.5, n)

data_rev = data.rename(columns={"y": "revenue"})   # same rows, outcome renamed
rec_basic = recipe("revenue ~ .").step_impute_median().step_normalize()   # what auto_ml() builds
baked = rec_basic.prep(data_rev).bake(data_rev)
print("raw revenue mean/std:  ", data_rev["revenue"].mean().round(3), data_rev["revenue"].std().round(3))
print("baked revenue mean/std:", baked["revenue"].mean().round(3), baked["revenue"].std().round(3))

res_rev = auto_ml(data_rev, outcome="revenue", preset="quick",
                  cv=vfold_cv(data_rev, v=5, seed=42), n_jobs=1, verbose=False)
print(res_rev.leaderboard()[["rank", "wflow_id", "rmse_mean", "r_squared_mean"]].to_string())
pred = res_rev.predict(data_rev)[".pred"].to_numpy()
print("corr(pred, revenue):", round(float(np.corrcoef(pred, data_rev["revenue"])[0, 1]), 3))
print("corr(pred, x1):     ", round(float(np.corrcoef(pred, data_rev["x1"])[0, 1]), 3))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">raw revenue mean/std:   3.832 2.79
baked revenue mean/std: 3.832 2.79
   rank               wflow_id  rmse_mean  r_squared_mean
3     1   formula_1_linear_reg   0.508442        0.965883
0     2       basic_linear_reg   0.508442        0.965883
2     3          basic_xgboost   0.901604        0.890039
5     4      formula_1_xgboost   0.901604        0.890039
1     5      basic_rand_forest   1.039855        0.858096
4     6  formula_1_rand_forest   1.039855        0.858096
corr(pred, revenue): 0.984
corr(pred, x1):      0.762</div>

The baked `revenue` column keeps its raw mean and standard deviation, the six rows carry the
same `rmse_mean` and `r_squared_mean` as the `y` run above, and `AutoMLResults.predict()`
returns predictions of `revenue` (correlation 0.984 with it). The run no longer emits the
`"No formula provided. Auto-detected ... as outcome column."` warning for any workflow.

> **Note:** the default CV split is seeded. With `cv=None`, `auto_ml()` builds
> `vfold_cv(data, v=5, seed=seed)` and `seed` defaults to 42 (`py_workflowsets/auto_ml.py`,
> `_auto_cv()`), so two default calls on this data return identical leaderboards
> (`DataFrame.equals()` is `True`), and the same leaderboard as the worked example's explicit
> `cv=vfold_cv(data, v=5, seed=42)`. `seed=` fixes the fold assignment only: it does not seed
> the models, and it has no effect on the `time_series_cv` branch, which has no random
> component. `seed=None` restores an unseeded split (earlier versions always drew one): two
> back-to-back `seed=None` calls gave `basic_linear_reg` an `rmse_mean` of 0.510846 and then
> 0.520090. `vfold_cv()` draws from a local `np.random.default_rng(seed)`
> (`py_rsample/vfold_cv.py`), so a global `np.random.seed()` does not stand in for it.

**`WorkflowSet.workflow_map()`: dispatch-by-name over the same 8 methods.** Every one of the
methods above (`fit_resamples()`, `tune_grid()`, `tune_bayes()`, `tune_random()`,
`tune_race_anova()`, `tune_race_win_loss()`, `tune_sim_anneal()`, `tune_genetic()`) can also be
reached indirectly through `WorkflowSet.workflow_map(fn, resamples=None, metrics=None,
grid=None, param_info=None, **kwargs) -> WorkflowSetResults`, where `fn` is one of those 8
method names as a **string**. `workflow_map()` is a thin `if/elif` dispatcher defined directly
on `WorkflowSet` (`py_workflowsets/workflow_set.py`); each branch forwards straight to
`self.<fn>(...)`, so it is not a different code path, just a string-keyed front door onto the
same methods; an unrecognized `fn` raises `ValueError`. Chapter 11 covers calling
`fit_resamples()` directly (the common case); this reproduces the same run through
`workflow_map("fit_resamples", ...)` and adds a second dispatch string, `"tune_grid"`, on a
workflow set with a tunable `rand_forest(trees=tune())`, comparing each against calling the
corresponding method directly on the same `WorkflowSet`:

```python
import numpy as np, pandas as pd
from py_workflowsets.workflowset import WorkflowSet
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_rsample import vfold_cv
from py_yardstick.metrics import metric_set, rmse, mae
from py_tune.tune import tune

np.random.seed(0)
n = 200
data = pd.DataFrame({"x1": np.random.normal(size=n), "x2": np.random.normal(size=n)})
data["y"] = 2 * data["x1"] - 1.5 * data["x2"] + np.random.normal(scale=0.5, size=n)

formulas = ["y ~ x1", "y ~ x1 + x2"]
folds = vfold_cv(data, v=3, seed=0)
ms = metric_set(rmse, mae)
cols = ["wflow_id", "metric", "mean", "n"]

# Dispatch string 1: "fit_resamples"
wf_set = WorkflowSet.from_cross(formulas=formulas, models=[linear_reg(), rand_forest(trees=50)])
via_map = wf_set.workflow_map("fit_resamples", resamples=folds, metrics=ms, n_jobs=1)
direct = wf_set.fit_resamples(folds, metrics=ms, n_jobs=1)
m1 = via_map.collect_metrics()[cols].sort_values(["wflow_id", "metric"]).reset_index(drop=True)
m2 = direct.collect_metrics()[cols].sort_values(["wflow_id", "metric"]).reset_index(drop=True)
print('workflow_map("fit_resamples") == fit_resamples() directly:', m1.equals(m2))

# Dispatch string 2: "tune_grid"
wf_set2 = WorkflowSet.from_cross(formulas=formulas, models=[linear_reg(), rand_forest(trees=tune())])
grid_df = pd.DataFrame({"trees": [25, 50]})
via_map2 = wf_set2.workflow_map("tune_grid", resamples=folds, grid=grid_df, metrics=ms, n_jobs=1)
direct2 = wf_set2.tune_grid(resamples=folds, grid=grid_df, metrics=ms, n_jobs=1)
m3 = via_map2.collect_metrics()[cols].sort_values(["wflow_id", "metric"]).reset_index(drop=True)
m4 = direct2.collect_metrics()[cols].sort_values(["wflow_id", "metric"]).reset_index(drop=True)
print('workflow_map("tune_grid") == tune_grid() directly:      ', m3.equals(m4))

try:
    wf_set.workflow_map("not_a_real_method", resamples=folds)
except ValueError as e:
    print("Unrecognized fn raises:", e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">workflow_map("fit_resamples") == fit_resamples() directly: True
workflow_map("tune_grid") == tune_grid() directly:       True
Unrecognized fn raises: Unknown function: not_a_real_method</div>

Both dispatch strings reproduce their direct-call counterpart's `collect_metrics()` table to
the last decimal place (`DataFrame.equals()`, not just `np.allclose`: same dtypes, same
values, same row order once sorted), `workflow_map()` is not an approximation of the direct
call, it *is* the direct call, string-routed. **When to reach for which:** call
`fit_resamples()`/`tune_grid()`/etc. directly (as Chapter 11 does throughout) when you know at
write-time which evaluation method you want; it is one call, gives you real
keyword-argument autocomplete and type-checking, and needs no branching. Reach for
`workflow_map()` specifically when the method name itself is data (an agentic search loop, a
CLI flag, or a YAML/JSON pipeline config that picks `"tune_bayes"` vs `"tune_grid"` vs
`"fit_resamples"` at runtime) the same scenario R's `workflowsets::workflow_map()` was
designed for, and the one place py-tidymodels' `workflow_map()` earns its keep over calling
the method by name in code.

---

### `fit_nested` and `n_jobs` in a `WorkflowSet`

`WorkflowSet.fit_nested()` sets the inner worker count once, from the number of workflows in the set (`py_workflows/nested_fit.py`, which `WorkflowSet.fit_nested()` delegates to). With one workflow, the caller's `n_jobs` goes to that workflow's per-group fit, so the groups fan out and the 120-group worker cap applies. With several workflows, the per-group fits stay sequential and the outer `parallel_map` over workflows is the only pool. So the same `n_jobs` value does different work depending on how many workflows the set holds.

## py_bayes

**What problem this solves.** `py_bayes` brings full Bayesian inference (via PyMC/NUTS)
into the same `ModelSpec`/`ModelFit` interface every other `py_parsnip` model uses --
`linear_reg().set_engine("pymc", ...)` fits and predicts exactly like
`linear_reg().set_engine("sklearn")`, but returns a posterior distribution instead of a
point estimate, with credible intervals, convergence diagnostics, and (uniquely among
this codebase's engines) genuine **sequential/online updating** as first-class citizens.
Chapter 22 already covers the core engine-usage path in Tier-1 depth: basic
`pymc`/`pymc_hierarchical` fitting, prior string syntax, `chains=`/`draws=` sampling
control, `check_convergence()`'s `rhat_ok`/`ess_ok`/`divergences_ok` keys (including the
exact "not `.check_convergence()` as a method" gotcha), prediction types, hierarchical
models, and `poisson_bayes`/`logistic_bayes`. **This section does not re-teach any of
that** -- it covers three corners of the package: model comparison,
posterior predictive checks, and sequential updating (Chapter 41 teaches `update()` on
its own; Chapter 55 goes further into convergence). `dynamic_reg` and `stoch_vol_reg`
also sample with PyMC, but their engines live in `py_parsnip` (Chapters 41 and 103).

**Key public API** (beyond what Chapter 22 already covers):

- `py_bayes.analysis.model_comparison.compare_models(models, ic="loo", scale="log")` -- wraps
  `arviz.compare()` to rank several fitted Bayesian models by LOO (leave-one-out
  cross-validated) or WAIC expected log density for new data. **Not** re-exported from
  `py_bayes.analysis`'s `__init__.py` -- see the pitfall below.
- `py_bayes.diagnostics.posterior_predictive.posterior_predictive_check(fit, data=None,
  statistics=None, n_samples=500, random_state=42)` -- generates replicated datasets from the
  posterior predictive distribution (the fit's own `predict(type="predictive")`) and reports a
  Bayesian p-value per summary statistic (`statistics=None` means `["mean","std","min","max"]`);
  `calibrated=True` when every p-value falls in `[0.05, 0.95]`.
- `py_bayes.analysis.compare_priors(model_spec, data, formula, priors)` /
  `compare_prior_predictive(...)` -- prior sensitivity analysis: refit the same model
  under several named prior configurations and compare posteriors and draws simulated from the priors.
  (Both re-exported from `py_bayes.analysis`, unlike `compare_models`.)
- `ModelFit.update(new_data)` / `WorkflowFit.update(new_data)` -- moment-matches the
  CURRENT posterior into new priors and runs a fresh, fast MCMC fit on only the new
  batch, instead of a full refit over the combined history. Implemented by all four
  `py_bayes` PyMC engines; every other engine's `.update()` raises `NotImplementedError`
  by design (an explicit unsupported-case error and never a silent no-op). The
  `pymc_hierarchical` engine's `.update()` also handles **brand-new groups** that
  appear only in the update batch (never seen at the original fit): a previously-seen
  group's own per-group posterior is moment-matched individually and reused as that
  group's new prior, while any new group draws its prior from the moment-matched
  *population-level hyperprior* (`mu_alpha`/`sigma_alpha` for a varying intercept,
  `mu_beta_<col>`/`sigma_beta_<col>` per varying slope) -- see the dedicated worked
  example below.
- `parse_prior("normal(0, 5)")` / `get_default_priors()` -- the string-DSL prior parser
  Chapter 22 uses under the hood; useful directly when building prior strings
  programmatically rather than typing literals.

**How it composes with the rest of the stack.** `py_bayes.engines` registers its four
engines (`pymc`, `pymc_hierarchical` for `linear_reg`; `pymc` for `poisson_bayes` and
`logistic_bayes`) into `py_parsnip`'s shared `ENGINE_REGISTRY` as an import-time side
effect -- exactly the mechanism the `py_parsnip` section's own pitfall above describes
(`list_engines()` under-reports until `py_bayes.engines` is actually imported). Everything
downstream -- `Workflow`, `py_tune`'s CV loops, `py_workflowsets` -- treats a `pymc`-engine
fit identically to any sklearn-engine fit; the only new object shape is
`fit.fit_data["posterior_samples"]` (an ArviZ `InferenceData`), which `check_convergence()`,
`posterior_predictive_check()`, and `compare_models()` all read directly.

**Worked example** -- posterior predictive check, sequential updating, and model
comparison in one pass, on a synthetic two-batch dataset (batch 1 fit fresh, batch 2
absorbed via `.update()`, compared against a full from-scratch refit on all 90 rows and
against a deliberately mis-specified 1-predictor model):

```python
import pandas as pd, numpy as np
from py_parsnip import linear_reg
from py_bayes.diagnostics import check_convergence
from py_bayes.diagnostics.posterior_predictive import posterior_predictive_check
from py_bayes.analysis.model_comparison import compare_models  # NOT py_bayes.analysis -- see pitfall

np.random.seed(11)
n1, n2 = 60, 30
x1 = np.random.normal(0, 1, n1 + n2)
x2 = np.random.normal(0, 1, n1 + n2)
y = 5 + 2.0 * x1 - 1.0 * x2 + np.random.normal(0, 0.7, n1 + n2)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
batch1, batch2 = data.iloc[:n1].reset_index(drop=True), data.iloc[n1:].reset_index(drop=True)

spec = linear_reg().set_engine(
    "pymc", prior_intercept="normal(0, 10)", prior_coefs="normal(0, 5)",
    prior_sigma="half_cauchy(5)", chains=2, draws=500, tune=500,
    random_seed=11, progressbar=False,
)
fit1 = spec.fit(batch1, "y ~ x1 + x2")

ppc = posterior_predictive_check(fit1, data=batch1, statistics=["mean", "std"])
print("posterior_predictive_check: p_values =", {k: round(v, 3) for k, v in ppc["p_values"].items()},
      " calibrated =", ppc["calibrated"])

# Sequential update: posterior from batch1 becomes the prior; MCMC only sees batch2.
fit_seq = fit1.update(batch2)
conv = check_convergence(fit_seq)
print("fit_seq convergence:", {k: conv[k] for k in ("rhat_ok", "ess_ok", "divergences_ok")})

_, coefs_seq, stats_seq = fit_seq.extract_outputs()
print("\nfit_seq n_obs (fit_data, reflects FULL 90-row history):", fit_seq.fit_data["n_obs"])
print(coefs_seq[["term", "estimate", "std_error"]])

# Reference: a genuine from-scratch refit on all 90 rows, for comparison.
fit_full = spec.fit(data, "y ~ x1 + x2")
_, coefs_full, _ = fit_full.extract_outputs()
print("\nfit_full (single 90-row batch, non-sequential) coefficients:")
print(coefs_full[["term", "estimate", "std_error"]])

# compare_models: LOO comparison, correctly-specified vs. a 1-predictor model.
spec1 = linear_reg().set_engine(
    "pymc", prior_intercept="normal(0, 10)", prior_coefs="normal(0, 5)",
    prior_sigma="half_cauchy(5)", chains=2, draws=500, tune=500,
    random_seed=11, progressbar=False,
)
fit_partial = spec1.fit(data, "y ~ x1")
cmp = compare_models({"full_x1_x2": fit_full, "partial_x1_only": fit_partial}, ic="loo")
print("\ncompare_models (LOO, higher elpd_loo = better):")
print(cmp[["rank", "elpd_loo", "p_loo", "se"]].round(2))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">posterior_predictive_check: p_values = {'mean': 0.518, 'std': 0.524}  calibrated = True
fit_seq convergence: {'rhat_ok': True, 'ess_ok': True, 'divergences_ok': True}

fit_seq n_obs (fit_data, reflects FULL 90-row history): 90
        term  estimate  std_error
0  Intercept     4.970      0.078
1         x1     1.975      0.082
2         x2    -0.936      0.095

fit_full (single 90-row batch, non-sequential) coefficients:
        term  estimate  std_error
0  Intercept     4.957      0.075
1         x1     1.970      0.080
2         x2    -0.944      0.081

compare_models (LOO, higher elpd_loo = better):
                 rank  elpd_loo  p_loo    se
full_x1_x2          0    -99.78   3.50  5.39
partial_x1_only     1   -140.17   2.62  6.32</div>

The sequentially-updated fit (`fit_seq`, 60 rows fit fresh + 30 rows absorbed via a single
cheap `.update()` call) lands within noise of the full from-scratch 90-row refit --
`Intercept` 4.970 vs. 4.957, `x2` -0.936 vs. -0.944 -- confirming the moment-matched
posterior-as-prior approximation is doing its job without ever re-processing batch 1's raw
rows. `compare_models()` correctly and decisively favors the truly-2-predictor model over
the mis-specified 1-predictor one (`elpd_loo` -99.78 vs. -140.17 -- a difference far larger
than either model's `se`). Both examples pass `random_seed=` and `progressbar=False` to
`set_engine()`: the seed makes the NUTS draws repeat, and without `progressbar=False` PyMC
prints a progress table to stdout for every fit.

**Worked example -- hierarchical `.update()` absorbing a brand-new group.** The
sequential-update example above uses the plain `pymc` engine on one population; the
`pymc_hierarchical` engine also has to decide what prior to use for a group that
was never in the original fit at all. Fit `linear_reg().set_engine("pymc_hierarchical",
group_varying_intercept=True)` on 3 groups (`"a"`/`"b"`/`"c"`) via `Workflow.fit_global()`,
then `.update()` with a batch containing a fourth group, `"d"`, that has never appeared
before:

```python
import pandas as pd, numpy as np
from py_workflows import workflow
from py_parsnip import linear_reg

np.random.seed(7)
group_alpha = {"a": 2.0, "b": 5.0, "c": -1.0}
rows = []
for g, alpha in group_alpha.items():
    x = np.random.normal(0, 1, 25)
    y = alpha + 1.5 * x + np.random.normal(0, 0.5, 25)
    rows.append(pd.DataFrame({"x": x, "y": y, "grp": g}))
data = pd.concat(rows, ignore_index=True)

spec = linear_reg().set_engine(
    "pymc_hierarchical", group_varying_intercept=True, chains=2, draws=500, tune=500,
    random_seed=7, progressbar=False,
)
wf = workflow().add_formula("y ~ x").add_model(spec)
wf_fit = wf.fit_global(data, group_col="grp")
print("groups after initial fit:", wf_fit.fit.fit_data["unique_groups"])
print("n_new_groups_this_update in fit_data:", "n_new_groups_this_update" in wf_fit.fit.fit_data)

trace = wf_fit.fit.fit_data["posterior_samples"]
post_mean = trace.posterior.mean(dim=["chain", "draw"])
print(f"population hyperprior after initial fit: mu_alpha={float(post_mean['mu_alpha']):.3f}, "
      f"sigma_alpha={float(post_mean['sigma_alpha']):.3f}")

_, coefs_before, _ = wf_fit.fit.extract_outputs()
print("per-group intercepts BEFORE update:")
print(coefs_before[coefs_before["term"] == "Intercept"][["group", "estimate"]].to_string(index=False))

# Group "d" has never been seen before; true intercept = 8.0, far outside a/b/c's -1..5 range.
x_d = np.random.normal(0, 1, 25)
y_d = 8.0 + 1.5 * x_d + np.random.normal(0, 0.5, 25)
new_batch = pd.DataFrame({"x": x_d, "y": y_d, "grp": "d"})

wf_fit2 = wf_fit.update(new_batch)
fd = wf_fit2.fit.fit_data
print("groups after update:", fd["unique_groups"])
print("n_new_groups_this_update:", fd["n_new_groups_this_update"])

_, coefs, _ = wf_fit2.fit.extract_outputs()
print(coefs[["group", "term", "estimate", "std_error"]].to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">groups after initial fit: ['a', 'b', 'c']
n_new_groups_this_update in fit_data: False
population hyperprior after initial fit: mu_alpha=1.214, sigma_alpha=3.632
per-group intercepts BEFORE update:
group  estimate
    a     1.884
    b     5.094
    c    -1.211
groups after update: ['a', 'b', 'c', 'd']
n_new_groups_this_update: 1
group      term  estimate  std_error
    a Intercept     1.885      0.108
    b Intercept     5.095      0.104
    c Intercept    -1.212      0.093
    d Intercept     7.999      0.108
  NaN         x     1.495      0.050</div>

Group `"d"` never appeared in the original 3-group fit, yet `.update()` still produces a
sensible per-group posterior for it -- estimate 7.999 against a true intercept of 8.0 --
because its prior is drawn from the moment-matched *population* hyperprior
(`mu_alpha=1.214`, `sigma_alpha=3.632`) rather than any specific group's own posterior.
`sigma_alpha`'s width (3.632, reflecting how spread out `a`/`b`/`c` already were between
-1 and 5) is loose enough that the 25 fresh rows of group-`d` data dominate and pull the
estimate to its true value rather than pinning it near `mu_alpha=1.214`. `a`/`b`/`c`'s own
estimates barely move across the update (`a` 1.884&rarr;1.885, `b` 5.094&rarr;5.095, `c`
-1.211&rarr;-1.212) because each kept its own moment-matched per-group posterior as its
prior, exactly as CLAUDE.md describes: "previously-seen groups' own per-group posteriors
are moment-matched individually, while any new group draws from the moment-matched
population-level hyperprior." `n_new_groups_this_update` confirms exactly one brand-new
group was absorbed, and the updated fit's `unique_groups` has 4 entries where the original
fit's still has 3 (`.update()` returns a new fit). The `x` row's `group` is `NaN` because the
slope is shared across groups. (The decimals above repeat on a rerun only because the spec
sets `random_seed=7`: PyMC's NUTS sampler draws from its own RNG, independent of
`np.random.seed()`, so without `random_seed=` the third decimal moves from run to run. The
qualitative picture, a stable prior for seen groups and a hyperprior-anchored-but-data-
dominated posterior for the new one, holds every time.)

**Pitfall 1 (OBSERVED -- minor, easy to miss).** `fit_data["n_new_groups_this_update"]`
does not exist until at least one `.update()` call has happened --
`"n_new_groups_this_update" in wf_fit.fit.fit_data` is `False` right after the initial
`fit_global()` above (second line of the output: the key is absent from the 3-group fit's
`fit_data`, appearing only in `wf_fit2.fit.fit_data` once `.update()` has run). Code that wants to
branch on "has this fit ever absorbed a new group" should use
`fit_data.get("n_new_groups_this_update", 0)`, not a direct `[...]` index, or it raises
`KeyError` on any fit that has never been updated.

**Pitfall 2 (OBSERVED -- real gap, not previously documented).** `compare_models` is
**not** re-exported from `py_bayes.analysis`'s `__init__.py`, even though it lives in the
same `py_bayes/analysis/` subpackage as `compare_priors`/`compare_prior_predictive` (which
*are* re-exported) and even though `py_bayes`'s own top-level module docstring frames
`analysis` as one coherent namespace. `from py_bayes.analysis import compare_models` raises
`ImportError: cannot import name 'compare_models' from 'py_bayes.analysis'`; the working
import is `from py_bayes.analysis.model_comparison import compare_models`. Same landmine
class as the already-documented `MetricSet`/`get_default_recipe` re-export gaps in
`py_workflowsets`/`py_workflows`.

**Pitfall 3 (OBSERVED -- real, reproducible defect).** Fitting an intercept-only model
(`"y ~ 1"`, i.e. zero predictors, so the `beta` coefficient vector has length 0) with the
`pymc` engine does not fail gracefully -- it raises **inside `pm.sample()` itself**, before
control ever returns to `py_bayes`:

```python
import traceback
from py_parsnip import linear_reg
import pandas as pd, numpy as np
np.random.seed(0)
data = pd.DataFrame({"y": np.random.normal(5, 1, 30)})
spec = linear_reg().set_engine("pymc", chains=2, draws=200, tune=200,
                               random_seed=0, progressbar=False)
try:
    spec.fit(data, "y ~ 1")
except ValueError as e:
    frames = [f.name for f in traceback.extract_tb(e.__traceback__)]
    print("ValueError:", e)
    print("raised inside pm.sample -> run_convergence_checks:",
          "sample" in frames and "run_convergence_checks" in frames)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ValueError: zero-size array to reduction operation fmax which has no identity
raised inside pm.sample -&gt; run_convergence_checks: True</div>

The traceback runs from `py_bayes/engines/pymc_linear_reg.py`'s `pm.sample(...)` call into
PyMC's own `run_convergence_checks()` (`pymc/stats/convergence.py`, PyMC 5.25.1 here), which
takes `max()` over each parameter's R-hat array and finds `beta`'s empty. Sampling itself
finishes; the error comes from the post-sampling check -- a real PyMC-version interaction, not a
`py_bayes`-authored bug, but one a reader will hit the first time they try a
trivial Bayesian baseline (no predictors) through this codebase's `pymc` engine. Use
`compare_models()` against a 1-predictor (not 0-predictor) baseline instead, as the worked
example above does.

---

## py_interpret

**What problem this solves.** `py_interpret` answers "why did the model predict this?" --
Chapter 18 already covers its main, Tier-1-depth path in full: SHAP values via
`explain()`/`explain_plot()`, explainer selection, background data, interaction values,
nested-model explanations, the Recipes+SHAP interaction, and `shap_fact_sheet()` /
`temporal_plot()`. **This section does not re-teach SHAP** -- it covers the three corners
of the package Chapter 18 mentions only in passing or not at all: GAM/generic
partial-effects curves (`partial_effects()`), the Accumulated-Local-Effects
sparse-bin warning CLAUDE.md flags but no chapter demonstrates, and hybrid-model
per-component attribution (`explain_hybrid()`), needed because hybrid TS models
(`arima_boost`, `prophet_boost`, ...) are two sub-models glued together and a naive SHAP
run on the outer object only sees one of them. The package's rule readers
(`extract_rules()`, `rule_expression()`, `num_trees()`, `active_predictors()`) are taught
in Chapter 81.

**Key public API** (beyond `explain()`/`explain_plot()`/`ShapEngine`, all covered in
Chapter 18):

- `partial_effects(fit, feature=None, grid_resolution=50) -> pd.DataFrame` -- for
  `gen_additive_mod`/`pygam` fits, reads the fitted spline smooth curve directly off the
  model (`method="gam_smooth"`, exact, no sampling noise); for every other fit type, falls
  back to partial dependence (`method="pdp"`): sklearn's `partial_dependence` when the
  fitted model is a scikit-learn estimator (the xgboost and lightgbm wrappers included), and
  a brute-force average of `model.predict()` otherwise (statsmodels fits). `fit` may be a
  `ModelFit` or a `WorkflowFit`. This is the function CLAUDE.md's "GAM partial effects" note
  refers to.
- `_check_ale_bin_sizes(data, feature, n_bins=20)` -- not itself an ALE implementation
  (that lives in `py_sensitivity`), but a standalone sparse-data check: it warns when an ALE
  grid's expected per-bin observation count (`n / n_bins`) would fall below 10. This is
  CLAUDE.md's "ALE sparse-bin warnings" note. Nothing else in the library calls it --
  `py_sensitivity`'s ALE engine has its own `min_samples_per_bin` argument -- so call it
  yourself before an ALE run.
- `is_hybrid_fit(fit) -> bool` / `explain_hybrid(fit, data=None, background_size=100) ->
  pd.DataFrame` -- genuine per-component SHAP attribution for hybrid engines: the booster
  (XGBoost residual model) gets real `shap.TreeExplainer` values; the trend component gets
  its own honest treatment (real signed ARIMA exogenous-regression coefficients when the
  trend has exog regressors; an explicit `explainability_flag="undecomposable_trend"` --
  never a fabricated number -- when it doesn't, e.g. Prophet or an exog-free ARIMA).

**How it composes with the rest of the stack.** `partial_effects()`, `is_hybrid_fit()` and
`explain_hybrid()` take a `ModelFit` or a `WorkflowFit` -- no separate wrapper type. A
`WorkflowFit` is unwrapped through its `.fit` field, the same object
`wf_fit.extract_fit_parsnip()` returns. `explain_hybrid()`'s `data=` argument is accepted but not used; attribution is
always on the training rows rebuilt from `fit_data`. `explain_hybrid()`
specifically depends on the hybrid engine's `fit_data` carrying both an `xgb_model` key
(the booster) and one of `arima_model`/`prophet_model`/`model1_fit` (the trend) --
exactly what `arima_boost`/`prophet_boost`/`hybrid_model`'s hybrid-TS engines populate
(Chapter 21).

**Worked example** -- a GAM fit with a non-linear (inverted-U) price/sales
relationship, the ALE sparse-bin warning triggered on purpose, and hybrid-SHAP on a real
`arima_boost` fit:

```python
import os
os.environ["OMP_NUM_THREADS"] = "1"
import warnings
import pandas as pd, numpy as np
from py_parsnip import gen_additive_mod
from py_parsnip.models.arima_boost import arima_boost
from py_interpret import partial_effects, explain_hybrid, is_hybrid_fit
from py_interpret.partial_effects import _check_ale_bin_sizes

np.random.seed(3)
n = 150
price, temp = np.random.uniform(5, 50, n), np.random.uniform(0, 35, n)
sales = 200 - 0.5 * (price - 25) ** 2 / 10 + 2.0 * temp + np.random.normal(0, 5, n)
data = pd.DataFrame({"price": price, "temp": temp, "sales": sales})

gam_fit = gen_additive_mod().set_engine("pygam").set_mode("regression").fit(data, "sales ~ price + temp")
effects = partial_effects(gam_fit, feature="price", grid_resolution=15)
diffs = effects.sort_values("x_grid")["y_effect"].diff().dropna().round(2).tolist()
print("method:", effects["method"].unique().tolist(), " first-differences of the smooth (sign flip = non-linear):")
print(diffs)

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    _check_ale_bin_sizes(data.head(12), "price", n_bins=20)   # small n, many bins -> warns
    print("\nsmall data + many bins -> n warnings:", len(w))
with warnings.catch_warnings(record=True) as w2:
    warnings.simplefilter("always")
    _check_ale_bin_sizes(data, "price", n_bins=5)             # full data, few bins -> quiet
    print("full data + few bins -> n warnings:", len(w2))

dates = pd.date_range("2022-01-01", periods=100, freq="D")
exog = np.random.normal(0, 1, 100)
ts_data = pd.DataFrame({"date": dates, "exog": exog,
                          "y": 50 + 0.3*np.arange(100) + 5*exog + np.random.normal(0, 2, 100)})
hy_fit = arima_boost(trees=50, learn_rate=0.2).set_engine("hybrid_arima_xgboost").fit(ts_data, "y ~ date + exog")
print("\nis_hybrid_fit:", is_hybrid_fit(hy_fit))
hy_shap = explain_hybrid(hy_fit)
print("component counts:", hy_shap["component"].value_counts().to_dict())
print("attribution_path counts:", hy_shap["attribution_path"].value_counts().to_dict())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">method: ['gam_smooth']  first-differences of the smooth (sign flip = non-linear):
[3.96, 3.72, 3.34, 2.85, 2.23, 1.33, 0.16, -1.14, -2.45, -3.5, -4.27, -4.9, -5.43, -5.77]

small data + many bins -&gt; n warnings: 1
full data + few bins -&gt; n warnings: 0

is_hybrid_fit: True
component counts: {'booster': 100, 'trend': 100}
attribution_path counts: {'booster_tree_shap': 100, 'trend_arima_coef': 100}</div>

The GAM smooth's first-differences fall from +3.96 through zero to -5.77 -- a real
inverted-U, correctly recovered non-parametrically from data generated with an actual
quadratic term, and returned as the model's *exact* fitted curve (`method="gam_smooth"`),
with no post-hoc approximation. `_check_ale_bin_sizes` fires exactly once, on the
12-row/20-bin call (expected bin size 0.6 rows, far under the 10-row threshold), and stays
silent on the 150-row/5-bin call, confirming the guard is data/bin-size-aware
rather than a blanket warning. `explain_hybrid`'s trend component is fully decomposable
here (`attribution_path="trend_arima_coef"`, no `undecomposable_trend` flag) because the
`exog` column gives the ARIMA side a real exogenous regression coefficient to attribute --
fit the same `arima_boost` on `y ~ date` alone (or fit a `prophet_boost`) and the
same call instead returns one undecomposed summary row per observation
(`attribution_path="trend_undecomposable"`, `explainability_flag="undecomposable_trend"`),
clearly flagged rather than fabricated.

**The PDP fallback across engines, and `WorkflowFit` input.** The fallback keeps every
column the model was fitted on, the constant `Intercept` column of the xgboost, lightgbm and
statsmodels engines included, and only leaves constant columns out of the features you can
ask for. A statsmodels results object is not a scikit-learn estimator, so for it the
function averages `model.predict()` itself over the training rows at each grid value. A
`WorkflowFit` gives the same frame as its unwrapped `ModelFit`, and `is_hybrid_fit()` reads
through the wrapper too:

```python
import os
os.environ["OMP_NUM_THREADS"] = "1"
import warnings
import pandas as pd, numpy as np
from py_parsnip import linear_reg, rand_forest, boost_tree
from py_parsnip.models.arima_boost import arima_boost
from py_interpret import partial_effects, explain_hybrid, is_hybrid_fit
from py_workflows import workflow

np.random.seed(3)
n = 150
price, temp = np.random.uniform(5, 50, n), np.random.uniform(0, 35, n)
sales = 200 - 0.5 * (price - 25) ** 2 / 10 + 2.0 * temp + np.random.normal(0, 5, n)
data = pd.DataFrame({"price": price, "temp": temp, "sales": sales})

dates = pd.date_range("2022-01-01", periods=100, freq="D")
exog = np.random.normal(0, 1, 100)
ts_data = pd.DataFrame({"date": dates, "exog": exog,
                          "y": 50 + 0.3*np.arange(100) + 5*exog + np.random.normal(0, 2, 100)})

specs = {
    "linear_reg/sklearn": linear_reg().set_engine("sklearn"),
    "rand_forest/sklearn": rand_forest(trees=20).set_mode("regression"),
    "linear_reg/statsmodels": linear_reg().set_engine("statsmodels"),
    "boost_tree/xgboost": boost_tree(trees=20).set_engine("xgboost").set_mode("regression"),
    "boost_tree/lightgbm": boost_tree(trees=20).set_engine("lightgbm").set_mode("regression"),
}
for name, spec in specs.items():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pe = partial_effects(spec.fit(data, "sales ~ price + temp"), feature="price", grid_resolution=15)
    n_warn = sum("PDP failed" in str(x.message) for x in w)
    print(f"{name:24s} rows: {len(pe):2d}  methods: {pe['method'].unique().tolist()}  'PDP failed' warnings: {n_warn}")

wf_fit = (workflow().add_formula("sales ~ price + temp")
          .add_model(linear_reg().set_engine("sklearn")).fit(data))
from_wf = partial_effects(wf_fit, feature="price", grid_resolution=15)
from_model = partial_effects(wf_fit.extract_fit_parsnip(), feature="price", grid_resolution=15)
print("\nWorkflowFit -> rows:", len(from_wf), " equal to extract_fit_parsnip():", from_wf.equals(from_model))

hy_wf = (workflow().add_formula("y ~ date + exog")
         .add_model(arima_boost(trees=50, learn_rate=0.2).set_engine("hybrid_arima_xgboost")).fit(ts_data))
print("is_hybrid_fit(linear WorkflowFit):", is_hybrid_fit(wf_fit), " is_hybrid_fit(arima_boost WorkflowFit):", is_hybrid_fit(hy_wf))
print("explain_hybrid(WorkflowFit) component counts:", explain_hybrid(hy_wf)["component"].value_counts().to_dict())

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    missing = partial_effects(wf_fit, feature="discount")
print("unknown feature -> rows:", len(missing), " warning:", str(w[-1].message).split(".  ")[0])
try:
    partial_effects(data)
except ValueError as e:
    print("not a fit ->", type(e).__name__ + ":", str(e).split("  ")[0])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">linear_reg/sklearn       rows: 15  methods: ['pdp']  'PDP failed' warnings: 0
rand_forest/sklearn      rows: 15  methods: ['pdp']  'PDP failed' warnings: 0
linear_reg/statsmodels   rows: 15  methods: ['pdp']  'PDP failed' warnings: 0
boost_tree/xgboost       rows: 15  methods: ['pdp']  'PDP failed' warnings: 0
boost_tree/lightgbm      rows: 15  methods: ['pdp']  'PDP failed' warnings: 0

WorkflowFit -&gt; rows: 15  equal to extract_fit_parsnip(): True
is_hybrid_fit(linear WorkflowFit): False  is_hybrid_fit(arima_boost WorkflowFit): True
explain_hybrid(WorkflowFit) component counts: {'booster': 100, 'trend': 100}
unknown feature -&gt; rows: 0  warning: partial_effects(): feature 'discount' not found in X_train columns
not a fit -&gt; ValueError: partial_effects() requires a ModelFit or WorkflowFit object with a fitted model accessible via .fit_data['model'] and a .blueprint.</div>

All five engines return the 15-point curve with no `PDP failed` warning (earlier versions
returned an empty frame for the statsmodels and xgboost fits and refused a `WorkflowFit`).
For a `WorkflowFit` built on a recipe, the feature names and the `x_grid` values are those
of the baked columns the model was fitted on, for example the normalised scale after
`step_normalize`.

**Pitfall (OBSERVED).** A feature name the model does not have is skipped with a
`UserWarning`, not an error, so the call above returns an empty frame; check `len()` before
plotting. `partial_effects()` raises `ValueError` in three cases: the object is not a
`ModelFit` or `WorkflowFit` (last line above), the fitted model has no `predict()` method,
or the partial dependence failed for every requested feature the model does have (`PDP
fallback could not be computed for any requested feature of this ... fit`, with the reason
per feature). `wf_fit.sensitivity(data, method="pdp", variables=["price"])` (Chapters 34
and 63) is the alternative that predicts through the whole workflow; on a bare `ModelFit`
of the statsmodels or xgboost engine that call raises `SensitivityError` (`Baked evaluation
data is missing columns the estimator was fit on: ['Intercept']`), so call it on the
workflow. And remember what the PDP path is: GAM's `gam_smooth` path is the fitted model's
literal spline, while the `pdp` path is a re-computed marginal-expectation estimate over
`grid_resolution` grid points.

---

## py_backtest

**What problem this solves.** `py_backtest` answers a harder question than ordinary CV:
not just "how accurate is this model on held-out rows" but "how accurate would this model
actually have been in production, using only the data that was available as of
each historical decision date" -- accounting for data that gets revised after the fact
(GDP, retail sales, weather nowcasts, ...). Chapter 28 covers the core machinery in full
Tier-1 depth: `VintageCV`, `VintageSplit`/`VintageRSplit`, `BacktestResults` (metrics,
ranking, drift/revision analysis, all 11 visualization functions), and the fold-aware
feature-selection integration; Chapter 93 covers the point-in-time policies
(`future_predictors=`, `known_in_advance=`) and Chapter 101
`BacktestResults.diebold_mariano_test()`. **This section does not re-teach any of that** --
it covers the panel-data variant: `WorkflowSet.fit_backtests_grouped()`, the guard that
makes a panel `VintageCV` declare its `group_col`, and the `BacktestResultsGrouped`
readers `compare_groups()` and `identify_problem_groups()`, which neither Chapter 28 nor
Chapter 93 uses.

**Key public API** (beyond `VintageCV`/`BacktestResults`, covered in Chapter 28):

- `VintageCV(..., *, step=None)` -- keyword-only origin stride, in unique observation
  dates (an int, a period such as `"1 month"`, or a `pd.Timedelta`). `None` keeps the
  legacy stride `skip + assess`. A nonzero `skip` together with `step` raises
  `ValueError`. With `expanding=False` the window start and end both advance by
  `step`; with `expanding=True` only the end advances. [Chapter 93](93-point-in-time-backtests.md)
  runs the gas-demand series with `step=12`.
- `WorkflowSet.fit_backtests_grouped(resamples, group_col, metrics=None, n_jobs=None,
  verbose=False, suppress_warnings=False, on_all_failed=None, keep_fits=False) ->
  BacktestResultsGrouped` -- fits every workflow on every group separately, filtering
  each vintage fold's train/test data down to that group before fitting. The `VintageCV`
  must itself be built with `group_col=` (see the worked example). `metrics=None` means
  `metric_set(rmse, mae, r_squared)`.
- `BacktestResultsGrouped.collect_metrics(by_vintage=True, by_group=True, summarize=False)`
  -- per-(workflow, group, vintage) metrics in long format.
- `BacktestResultsGrouped.compare_groups(metric="rmse", maximize=None)` -- one row per
  group, ranked. Each workflow's metric is first averaged over that group's vintage folds;
  `mean_`/`std_`/`best_`/`worst_` then describe the spread **across workflows**, so with a
  single workflow `std_<metric>` is `NaN`.
- `BacktestResultsGrouped.identify_problem_groups(metric="rmse", threshold_percentile=75.0,
  maximize=None)` -- adds `percentile`, `is_problem`, `gap_from_best` and
  `gap_from_best_pct` to the `compare_groups()` frame, flagging groups at or above the
  given percentile of badness. For a score metric such as `r_squared` the direction is
  inferred, so the flagged groups are the lowest-scoring ones; `compare_groups()` and
  `rank_results()` take `maximize=` to override.

**How it composes with the rest of the stack.** `fit_backtests_grouped()` hangs off the
same `WorkflowSet` Chapters 11/15 already use for `fit_resamples()`/`tune_*()` -- it is one
more evaluation strategy alongside ordinary CV and vintage backtesting, selected by which
method you call on the same object type. Internally it reuses the exact same
`VintageCV` fold-iteration and `FoldContext`/`VintageContext` machinery Chapter 28's
fold-aware feature-selection section documents. The two entry points are exclusive:
`fit_backtests()` raises `NotImplementedError` for a `VintageCV` built with `group_col=`
and points at `fit_backtests_grouped()`.

**Worked example** -- a 2-region synthetic panel (`north`: low noise, strong trend;
`south`: high noise, weak trend), first showing the guard that refuses a pooled
`VintageCV`, then the grouped backtest:

```python
import pandas as pd, numpy as np
from py_backtest import VintageCV, create_vintage_data
from py_parsnip.models.linear_reg import linear_reg
from py_workflowsets.workflowset import WorkflowSet
from py_yardstick.metrics import metric_set, rmse, mae

np.random.seed(5)
dates = pd.date_range("2020-01-01", periods=48, freq="MS")
def make_region(region, level, trend, noise):
    x = np.random.normal(0, 1, len(dates))
    y = level + trend * np.arange(len(dates)) + 3 * x + np.random.normal(0, noise, len(dates))
    return pd.DataFrame({"date": dates, "region": region, "x": x, "sales": y})
panel = pd.concat([make_region("north", 100, 0.8, 4), make_region("south", 80, 0.3, 12)], ignore_index=True)

vintage_panel = pd.concat([
    create_vintage_data(final_data=panel[panel["region"] == r].drop(columns="region"),
        date_column="date", n_revisions=3, revision_std=0.04, revision_lag="1 month", seed=42,
    ).assign(region=r)
    for r in ["north", "south"]
], ignore_index=True)

cv_args = dict(data=vintage_panel, as_of_col="as_of_date", date_column="date",
               initial="24 months", assess="6 months", skip="3 months", lag=0,
               vintage_selection="latest")
try:
    VintageCV(**cv_args)                       # no group_col on a 2-region panel
except ValueError as e:
    print("ValueError:", e)

vcv = VintageCV(**cv_args, group_col="region", outcome_col="sales",
                future_predictors="persistence")
print("\nfold-by-fold region composition, with group_col='region':")
for i, split in enumerate(vcv):
    tr, te = split.training(), split.testing()
    print(f"  fold {i}: train = {tr['region'].value_counts().to_dict()}, test = {te['region'].value_counts().to_dict()}")

wf_set = WorkflowSet.from_cross(preproc={"base": "sales ~ x"}, models={"linear": linear_reg()})
metrics = metric_set(rmse, mae)
print()
results = wf_set.fit_backtests_grouped(vcv, group_col="region", metrics=metrics, verbose=True)
print("\ncollect_metrics() region value_counts (3 folds x 2 metrics per region):")
print(results.collect_metrics()["region"].value_counts())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">ValueError: VintageCV: data has multiple rows for the same observation date and as-of vintage, and group_col (formerly group_by) is missing. Vintage selection would collapse the panel to one row per date (whichever group wins idxmax/idxmin). Pass group_col= for panel / multi-series data.

fold-by-fold region composition, with group_col='region':
  fold 0: train = {'north': 24, 'south': 24}, test = {'north': 6, 'south': 6}
  fold 1: train = {'north': 24, 'south': 24}, test = {'north': 6, 'south': 6}
  fold 2: train = {'north': 24, 'south': 24}, test = {'north': 6, 'south': 6}

Backtesting across 2 groups: ['north', 'south']
Backtesting Processing 2 workflow-group combinations (sequential)...
  [1/2] Backtesting workflow-group...
  [2/2] Backtesting workflow-group...
✓ Grouped backtest evaluation complete: 2 workflow-group combinations successful

collect_metrics() region value_counts (3 folds x 2 metrics per region):
region
north    6
south    6
Name: count, dtype: int64</div>

A `VintageCV` built without `group_col` on this panel is refused at construction. The
`"latest"` vintage selection takes one row per observation date, so two regions sharing a
date would collapse into whichever region wins the tie (earlier versions did exactly that,
silently, and the grouped backtest then reported only `north`). With `group_col="region"`
the selection runs per (region, date): every fold trains on 24 months and tests on 6
months of **both** regions, and `fit_backtests_grouped()` returns 6 metric rows for each.

The other two arguments are there because of the strict point-in-time default.
`outcome_col="sales"` makes `testing()` return the realized outcome while predictors stay
as they were known at the forecast date. `future_predictors="persistence"` then fills the
test months' `x` -- not yet published at the forecast date -- with each region's last
published value. The readers work directly on the result:

```python
import pandas as pd, numpy as np
from py_backtest import VintageCV, create_vintage_data
from py_parsnip.models.linear_reg import linear_reg
from py_workflowsets.workflowset import WorkflowSet
from py_yardstick.metrics import metric_set, rmse, mae

np.random.seed(5)
dates = pd.date_range("2020-01-01", periods=48, freq="MS")
def make_region(region, level, trend, noise):
    x = np.random.normal(0, 1, len(dates))
    y = level + trend * np.arange(len(dates)) + 3 * x + np.random.normal(0, noise, len(dates))
    return pd.DataFrame({"date": dates, "region": region, "x": x, "sales": y})
panel = pd.concat([make_region("north", 100, 0.8, 4), make_region("south", 80, 0.3, 12)], ignore_index=True)

vintage_panel = pd.concat([
    create_vintage_data(final_data=panel[panel["region"] == r].drop(columns="region"),
        date_column="date", n_revisions=3, revision_std=0.04, revision_lag="1 month", seed=42,
    ).assign(region=r)
    for r in ["north", "south"]
], ignore_index=True)

cv_args = dict(data=vintage_panel, as_of_col="as_of_date", date_column="date",
               initial="24 months", assess="6 months", skip="3 months", lag=0,
               vintage_selection="latest")
vcv = VintageCV(**cv_args, group_col="region", outcome_col="sales",
                future_predictors="persistence")
wf_set = WorkflowSet.from_cross(preproc={"base": "sales ~ x"}, models={"linear": linear_reg()})
metrics = metric_set(rmse, mae)
results = wf_set.fit_backtests_grouped(vcv, group_col="region", metrics=metrics, verbose=True)

print(repr(results))
print(results.collect_metrics()[["region", "vintage_date", "metric", "value"]].to_string(index=False))
print()
print(results.compare_groups("rmse")[["region", "mean_rmse", "std_rmse", "n_workflows", "rank"]].to_string(index=False))
print()
print(results.identify_problem_groups("rmse")[["region", "percentile", "is_problem", "gap_from_best_pct"]].to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">BacktestResultsGrouped(1 workflows, 2 groups, 6 total folds)
region vintage_date metric     value
 north   2021-12-01   rmse 14.030994
 north   2021-12-01    mae 13.080890
 north   2022-09-01   rmse 15.059124
 north   2022-09-01    mae 14.609145
 north   2023-06-01   rmse 17.732084
 north   2023-06-01    mae 17.527726
 south   2021-12-01   rmse  9.817472
 south   2021-12-01    mae  9.061838
 south   2022-09-01   rmse 14.408814
 south   2022-09-01    mae 12.586258
 south   2023-06-01   rmse 10.673500
 south   2023-06-01    mae  9.161065

region  mean_rmse  std_rmse  n_workflows  rank
 south    11.6333       NaN            1     1
 north    15.6074       NaN            1     2

region  percentile  is_problem  gap_from_best_pct
 south        50.0       False               0.00
 north       100.0        True              34.16</div>

Feeding each region's own rows to a separate `VintageCV` and `fit_backtests()` gives the
same 12 values, so the grouped call is a convenience and the estimate is the same.
`identify_problem_groups()` flags `north`, the strongly trending region: the formula has
only `x`, so nothing in the model follows the trend past the 24-month training window.

**Pitfall (OBSERVED).** `VintageCV` now defaults to `future_predictors="unavailable"`:
a test predictor with no revision published by the forecast date is `NaN`. A model that
cannot take a `NaN` then fails on every fold, and without `outcome_col` the test outcome
is blanked as well. Nothing raises; the result is empty and the only signal is a warning:

```python
import warnings
import pandas as pd, numpy as np
from py_backtest import VintageCV, create_vintage_data
from py_parsnip.models.linear_reg import linear_reg
from py_workflowsets.workflowset import WorkflowSet
from py_yardstick.metrics import metric_set, rmse, mae

np.random.seed(5)
dates = pd.date_range("2020-01-01", periods=48, freq="MS")
def make_region(region, level, trend, noise):
    x = np.random.normal(0, 1, len(dates))
    y = level + trend * np.arange(len(dates)) + 3 * x + np.random.normal(0, noise, len(dates))
    return pd.DataFrame({"date": dates, "region": region, "x": x, "sales": y})
panel = pd.concat([make_region("north", 100, 0.8, 4), make_region("south", 80, 0.3, 12)], ignore_index=True)

vintage_panel = pd.concat([
    create_vintage_data(final_data=panel[panel["region"] == r].drop(columns="region"),
        date_column="date", n_revisions=3, revision_std=0.04, revision_lag="1 month", seed=42,
    ).assign(region=r)
    for r in ["north", "south"]
], ignore_index=True)

cv_args = dict(data=vintage_panel, as_of_col="as_of_date", date_column="date",
               initial="24 months", assess="6 months", skip="3 months", lag=0,
               vintage_selection="latest")
wf_set = WorkflowSet.from_cross(preproc={"base": "sales ~ x"}, models={"linear": linear_reg()})
metrics = metric_set(rmse, mae)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    strict = VintageCV(**cv_args, group_col="region")      # defaults: strict, no outcome_col
    te = strict[0].testing()
    print("NaN in test fold 0:", te[["x", "sales"]].isna().sum().to_dict(), "of", len(te), "rows")
    empty = wf_set.fit_backtests_grouped(strict, group_col="region", metrics=metrics)
print("metric rows:", len(empty.collect_metrics()), "| errors recorded:", len(empty.errors))
for wmsg in caught:
    if "backtest fit(s) failed" in str(wmsg.message):
        print(wmsg.category.__name__ + ":", str(wmsg.message).split(" First error")[0])
    if wmsg.category is FutureWarning and "on_all_failed" in str(wmsg.message):
        print(wmsg.category.__name__ + ":", str(wmsg.message).split(". ")[0] + ".")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">NaN in test fold 0: {'x': 12, 'sales': 12} of 12 rows
metric rows: 0 | errors recorded: 2
UserWarning: All 2 backtest fit(s) failed; no results were produced.
FutureWarning: A backtest in which every fit fails currently returns an empty result with a warning.</div>

Choose the policy deliberately: `future_predictors="persistence"` or a callable fill for
predictors that are published late, `known_in_advance=[...]` for calendar or scheduled
columns whose future values really are known, and `"first_release"` (which emits a
`FutureWarning`, because it is not point-in-time) only to reproduce older results. Pass
`on_all_failed="raise"` in scripts so an empty backtest stops the run. Chapter 93 works
through each policy.

---

## py_mlflow

**What problem this solves.** `py_mlflow` bridges `py-tidymodels`' fitted objects
(`ModelFit`/`WorkflowFit`/`NestedWorkflowFit`) into MLflow's experiment-tracking, model
registry, and deployment ecosystem. Chapter 29 covers it in depth: save/load, registry +
stage transitions, version comparison, model cards, production drift/performance
monitoring, and deployment utilities. Chapter 104 adds `create_model_card()`,
`validate_model_exists()` and `create_monitoring_dashboard_data()`. **This section does
not re-teach any of that** -- its whole contribution is a single, concrete question those
chapters never ask: *is the custom `py_tidymodels` MLflow flavor actually loadable by plain, unmodified
MLflow, not just by `py_mlflow`'s own loader?* The answer, confirmed by execution, is yes:
`mlflow.pyfunc.load_model()` loads the saved folder and predicts the same values (earlier
versions loaded but raised a `TypeError` on `predict`).

**Key public API** (covered in Chapters 29 and 104; listed here for completeness):
`save_model()`/`load_model()`, `register_model()`/`transition_model_stage()`/
`compare_model_versions()`, `ModelCard`/`ModelCard.from_model_fit()`,
`log_prediction_batch()`/`detect_data_drift()`. Two more, in `py_mlflow.integration`, are
not taught in any chapter: `log_workflowset_results(wf_set, results, train_data, ...)`
logs every workflow of a fitted `WorkflowSetResults` to MLflow in one call, and
`load_bundle(model_uri_or_run_id)` returns a model together with its run's metrics (used
on a local folder in the example below).

**How it composes with the rest of the stack.** `save_model()` writes a real MLflow
`MLmodel` YAML with **two** flavor blocks: a custom `py_tidymodels` flavor (model type,
engine, mode, version metadata -- read only by `py_mlflow.load_model()`) and a standard
`python_function` (pyfunc) flavor via `mlflow.pyfunc.add_to_model(loader_module=
"py_mlflow.flavor", ...)`, which makes the saved model loadable by any MLflow-native
tool, not just this codebase.

**Worked example** -- save a `linear_reg` fit to a folder in the working directory and
predict through both loading paths. A path-based `save_model()` writes only that folder;
it needs no tracking server and creates no tracking store:

```python
import os, shutil
os.environ["OMP_NUM_THREADS"] = "1"
import pandas as pd, numpy as np
import mlflow, mlflow.pyfunc, yaml
from py_parsnip import linear_reg
from py_mlflow import save_model, load_model, load_bundle

mlflow.set_tracking_uri("sqlite:///mlflow.db")   # keeps anything MLflow tracks in the working directory

np.random.seed(9)
data = pd.DataFrame({"x1": np.random.normal(0, 1, 80), "x2": np.random.normal(0, 1, 80)})
data["y"] = 10 + 3 * data["x1"] - 2 * data["x2"] + np.random.normal(0, 0.5, 80)
fit = linear_reg().set_engine("sklearn").fit(data, "y ~ x1 + x2")

path = "py_mlflow_demo_model"
shutil.rmtree(path, ignore_errors=True)
save_model(fit, path, input_example=data.head(5))
print("saved folder:", sorted(os.listdir(path)))
flavors = yaml.safe_load(open(os.path.join(path, "MLmodel")))["flavors"]
print("flavors:", sorted(flavors), "| pyfunc loader_module:", flavors["python_function"]["loader_module"])

# Path 1: py_mlflow's own loader (the Chapter 29 path) returns the fitted object itself.
own = load_model(path)
print("py_mlflow.load_model()     ->", type(own).__name__, "->", own.predict(data.head(2))[".pred"].round(6).tolist())

# Path 2: generic mlflow.pyfunc.load_model(), as MLflow-native tooling would call it.
native = mlflow.pyfunc.load_model(path)
out = native.predict(data.head(2))
print("mlflow.pyfunc.load_model() ->", type(native).__name__, "->", out[".pred"].round(6).tolist())
print("pyfunc output:", type(out).__name__, list(out.columns))

bundle = load_bundle(path)                        # a local folder has no run behind it
print("load_bundle() keys:", sorted(bundle), "| run_id:", bundle["run_id"], "| model:", type(bundle["model"]).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">saved folder: ['MLmodel', 'conda.yaml', 'input_example.json', 'model']
flavors: ['py_tidymodels', 'python_function'] | pyfunc loader_module: py_mlflow.flavor
py_mlflow.load_model()     -&gt; ModelFit -&gt; [10.880842, 9.638431]
mlflow.pyfunc.load_model() -&gt; PyFuncModel -&gt; [10.880842, 9.638431]
pyfunc output: DataFrame ['.pred']
load_bundle() keys: ['actualization', 'metrics', 'model', 'run_id'] | run_id: None | model: ModelFit</div>

Both paths return the same two predictions. The difference is what you get back:
`py_mlflow.load_model()` returns the original `ModelFit` (or `WorkflowFit` /
`NestedWorkflowFit`) with every method it had, while the pyfunc path returns MLflow's
generic `PyFuncModel`, whose only job is `predict(DataFrame) -> DataFrame`.

> **Note:** The pyfunc flavor is registered through MLflow's `loader_module` convention,
> under which `PyFuncModel` calls the loaded object's `predict(model_input)` with a single
> argument. `_TidymodelsPyFuncWrapper.predict(self, model_input, params=None)`
> (`py_mlflow/flavor.py`) matches that contract; the older context-first call
> `predict(None, frame)` is still accepted. The wrapper picks the prediction `type` from
> the spec's mode -- `"numeric"` for regression, `"class"` for classification -- so the
> pyfunc path returns one fixed prediction type; for intervals or class probabilities load
> with `py_mlflow.load_model()` and call `predict(type=...)` yourself. This section ran
> `mlflow.pyfunc.load_model()` in-process only; `mlflow models serve` and hosted serving
> were not exercised.

---

## py_visualize

**What problem this solves.** `py_visualize` is the Plotly-based interactive plotting
layer over every fitted/evaluated py-tidymodels object -- forecasts, residual diagnostics,
model comparison, decomposition, correlation, tuning results, and (via the optional
`[dashboard]` extra) a full Dash app. Chapter 30 gives Tier-1 coverage of the
core plotting surface: `plot_forecast()`, `plot_residuals()`/`plot_acf()`/`plot_pacf()`,
`plot_model_comparison()`, `plot_decomposition()`, `plot_correlation()`,
`plot_lag_coverage()`, `plot_series_with_events()`, `plot_tune_results()`,
`plot_cv_splits()`, themes, and the Dash dashboard system. The regression-judging curves (`plot_rec()`,
`plot_rroc()`, `plot_halfnormal()`, `plot_gain()`, `plot_lift()`, `plot_influence()`) are in
Chapter 79 and the residual plots (`plot_prediction()`, `plot_residual_lag1()`,
`plot_residual_boxplot()`, `plot_residual_density()`) in Chapter 85. **This section does
not re-teach any of that** -- it covers the two panel-specific functions Chapter 30 itself
explicitly defers to this chapter for: `plot_panel_eda()` and `plot_panel_acf()`. (Chapter
30's own intro states this directly -- "the remaining two, `plot_panel_eda()` and
`plot_panel_acf()`, get their own worked treatment in Chapter 37".)

**Key public API** (beyond the functions Chapter 30 already covers):

- `plot_panel_eda(data, date_col, target_col, group_col, metrics=None, max_groups=16) ->
  go.Figure` -- one subplot per group (up to `max_groups`), each showing the raw series
  plus optional overlay metrics (`None` means `["mean"]`): `"mean"` (flat line), `"std"` (±1 std band), `"trend"`
  (OLS line), `"rolling_mean"` (7-period centred rolling mean).
- `plot_panel_acf(data, date_col, target_col, group_col, max_lags=20, alpha=0.05,
  max_groups=9) -> go.Figure` -- one ACF subplot per group (default 3×3 grid), with
  white-noise confidence bands, for quickly comparing whether several series in a panel
  share the same autocorrelation structure.

**How it composes with the rest of the stack.** Both take the same long-format panel
`DataFrame` every panel-aware function in this book expects (`py_rsample.
time_series_nested_cv()`, `Workflow.fit_nested()`, `py_reconcile.HierarchySpec.from_groups()`)
-- no special panel object, just `date_col`/`target_col`/`group_col` column names. They sit
alongside `plot_series_with_events()` (Chapter 30, same `py_visualize.panel` module) as the
three panel-facing entry points in the package: `plot_panel_eda()`/`plot_panel_acf()` give
a bird's-eye comparison across every series, `plot_series_with_events()` zooms into one
series to explain a specific spike or dip.

**Worked example** -- a 3-region synthetic panel with deliberately different seasonal
amplitudes, viewed with both functions:

```python
import pandas as pd, numpy as np
from py_visualize import plot_panel_eda, plot_panel_acf

np.random.seed(4)
dates = pd.date_range("2021-01-01", periods=120, freq="D")
def make_series(group, level, amp, noise):
    t = np.arange(len(dates))
    return pd.DataFrame({"date": dates, "group": group,
        "value": level + 0.1*t + amp*np.sin(2*np.pi*t/30) + np.random.normal(0, noise, len(dates))})
panel = pd.concat([make_series("alpha", 50, 8, 2), make_series("beta", 80, 3, 5),
                    make_series("gamma", 30, 15, 1.5)], ignore_index=True)

fig_eda = plot_panel_eda(panel, date_col="date", target_col="value", group_col="group",
                          metrics=["mean", "trend"], title="Panel EDA demo")
for tr in fig_eda.data:
    print("EDA trace:", tr.name, tr.mode, "n_points:", len(tr.x))

fig_acf = plot_panel_acf(panel, date_col="date", target_col="value", group_col="group", max_lags=20)
print("\nACF subplot titles (one per group):", [a.text for a in fig_acf.layout.annotations])
print("ACF trace point counts (max_lags + 1):", [len(tr.y) for tr in fig_acf.data])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">EDA trace: alpha lines n_points: 120
EDA trace: None lines n_points: 2
EDA trace: None lines n_points: 120
EDA trace: beta lines n_points: 120
EDA trace: None lines n_points: 2
EDA trace: None lines n_points: 120
EDA trace: gamma lines n_points: 120
EDA trace: None lines n_points: 2
EDA trace: None lines n_points: 120

ACF subplot titles (one per group): ['alpha', 'beta', 'gamma']
ACF trace point counts (max_lags + 1): [21, 21, 21]</div>

Three traces per group on the EDA figure: the named raw series (120 points), an unnamed
2-point flat `"mean"` overlay line, and an unnamed 120-point `"trend"` OLS line -- `metrics=`
requested overlays are real `go.Scatter` traces layered on the same subplot rather than
annotations. `plot_panel_acf()` correctly labels each subplot by group name (via
`layout.annotations` rather than trace `name`) and returns `max_lags + 1 = 21` points per group
(lag 0 through lag 20 inclusive).

**Pitfall (OBSERVED -- real, easy to miss).** Both functions drop groups beyond
their `max_groups` cap, keeping the groups with the **most observations** -- with only a
`UserWarning`, not an error. On a 20-group panel where every group has an equal 30 rows:

```python
import warnings
import pandas as pd, numpy as np
from py_visualize import plot_panel_eda, plot_panel_acf

np.random.seed(0)
d30 = pd.date_range("2021-01-01", periods=30, freq="D")
big = pd.concat([pd.DataFrame({"date": d30, "group": f"g{i:02d}", "value": np.random.normal(0, 1, 30)})
                 for i in range(20)], ignore_index=True)
for fn in (plot_panel_eda, plot_panel_acf):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fig = fn(big, date_col="date", target_col="value", group_col="group")
    shown = [a.text for a in fig.layout.annotations]
    print([str(x.message) for x in w if x.category is UserWarning][0])
    print("  subplots:", len(shown), "| groups in data:", big["group"].nunique(),
          "| not drawn:", [g for g in sorted(big["group"].unique()) if g not in shown])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">plot_panel_eda: 20 groups found but max_groups=16. Showing the 16 groups with most observations.
  subplots: 16 | groups in data: 20 | not drawn: ['g16', 'g17', 'g18', 'g19']
plot_panel_acf: 20 groups found; showing top 9.
  subplots: 9 | groups in data: 20 | not drawn: ['g09', 'g10', 'g11', 'g12', 'g13', 'g14', 'g15', 'g16', 'g17', 'g18', 'g19']</div>

`plot_panel_eda()` (default `max_groups=16`) draws 16 of the 20 groups and
`plot_panel_acf()` (default `max_groups=9`, matching its 3×3 grid) draws 9; the input
frame is untouched, only what gets drawn changes. Both functions sort the frame by group
before taking `value_counts().head(max_groups)`, so when counts tie, as here, the groups
kept are the first ones in sorted group order and the last ones vanish. That tie order
comes from pandas, not from a documented rule of either function, so do not rely on it. A
reader comparing "all my series" on a panel with more groups than the default cap sees a
plausible-looking, fully-labeled grid of subplots that excludes some of the data, and only
a warning (easy to miss in a notebook) distinguishes it from a complete picture. Raise
`max_groups=` explicitly, or filter/aggregate the panel to the groups of interest before
plotting, when the panel is larger than the default cap.

---

## py_stacks

**What problem this solves.** `py_stacks` implements model stacking (stacked
generalization / super learning): given several already-cross-validated base
models, learn a second-stage meta-model that combines their predictions better
than any single base model alone, or than an unweighted average. It exists
because the naive alternative -- averaging predictions with hand-picked or
equal weights -- ignores that base models differ in *how good* they are and
*where* they're good; a regularized meta-learner recovers both automatically
from out-of-fold data. Chapter 20 covers equal-weight, median and weighted
averaging with `SimpleEnsemble`; Chapter 70 builds a stack step by step
(`stacks()` -> `.add_candidates()` -> `.blend_predictions()` -> inspecting
weights -> `.predict()`), and Chapter 71 covers its intervals and the cases
where a stack loses. This section is about the package's container classes,
how they relate, and one compact worked example that puts the learned-weight
blend next to the unweighted alternative on the same new rows.

**Key public API** (`py_stacks.__all__`):

- `stacks() -> Stacks` -- factory for an empty stacking container. Call
  `.add_candidates(results, name=..., fitted_models={...})` with resampling
  results fitted with `control={"save_pred": True}` (or a prediction DataFrame
  with `.pred` and `actual` columns), then `.blend_predictions(penalty=, mixture=, non_negative=)` to
  fit the ElasticNet meta-learner and get back a `BlendedStack`. With `grid=`
  the penalty is tuned on folds of the candidate rows; `resamples=` defaults to
  `"blocked"` (contiguous, unshuffled k-fold; `"vfold"` shuffles).
- `Stacks` -- the *builder*: accumulates candidate prediction DataFrames and
  the fitted base models needed later for `.predict()` on new data. Not itself
  usable for prediction.
- `BlendedStack` -- the *fitted result* of `.blend_predictions()`.
  `.get_model_weights()`, `.get_metrics()`, `.compare_to_candidates()`,
  `.predict(new_data)` and `.forecast()` all live here.
  `.predict(new_data, type="pred_int", alpha=0.05)` adds `.pred_lower` and
  `.pred_upper` at a constant half-width taken from
  `.get_calibration_residuals()`: the residuals from `.calibrate(holdout)` if
  you called it, otherwise meta-learner residuals cross-fitted on 5 contiguous
  blocks of the candidate rows (Chapter 71).
- `SimpleEnsemble(models={name: fitted_model})` -- the un-learned alternative:
  equal-weight averaging across already-fitted models, no meta-learner, no CV
  predictions required. Useful as a baseline to confirm the meta-learner is
  actually adding value (if `SimpleEnsemble` and `BlendedStack` perform
  similarly, the learned weights aren't earning their complexity).
- `NestedEnsemble(models={name: NestedWorkflowFit})` -- the per-group
  counterpart for `fit_nested()` results (Chapter 24).

**How it composes with the rest of the stack.** `py_stacks` consumes the
output of `py_workflowsets.WorkflowSet.fit_resamples(control={"save_pred":
True})` (Chapters 11 and 70) as its raw material, and `py_workflows.Workflow.fit()`
objects (Chapter 7) as the `fitted_models=` it needs to actually predict on
new data later -- so a real stacking pipeline touches `py_rsample` (folds),
`py_recipes`/`py_parsnip` (each base model), `py_workflowsets` (CV
orchestration), and finally `py_stacks` on top.

**Worked example** -- a stack of three diverse base models (linear, tree,
forest) whose candidate rows are each model's predictions on a manual holdout
split, then a direct comparison of the learned-weight `BlendedStack` against
unweighted `SimpleEnsemble`:

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg, decision_tree, rand_forest
from py_rsample import initial_time_split
from py_stacks import stacks, SimpleEnsemble
from py_workflows import workflow

np.random.seed(11)
n = 200
x1 = np.random.normal(0, 1, n)
x2 = np.random.normal(0, 1, n)
x3 = np.random.normal(0, 1, n)
y = 3 * x1 - 2 * np.maximum(x2, 0) + 0.5 * x1 * x3 + np.random.normal(0, 1, n)
data = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

split = initial_time_split(data, prop=0.75)
train, test = split.training(), split.testing()

models = {
    "linear": linear_reg().set_engine("sklearn"),
    "tree": decision_tree(tree_depth=4).set_engine("sklearn").set_mode("regression"),
    "forest": rand_forest(trees=100).set_engine("sklearn").set_mode("regression"),
}

fitted_models, candidate_preds = {}, {}
for name, spec in models.items():
    fit = workflow().add_formula("y ~ .").add_model(spec).fit(train)
    fitted_models[name] = fit
    pred = fit.predict(test).reset_index(drop=True)
    pred["actual"] = test["y"].reset_index(drop=True)
    candidate_preds[name] = pred
    rmse_i = np.sqrt(np.mean((pred[".pred"] - pred["actual"]) ** 2))
    print(f"{name}: holdout RMSE = {rmse_i:.3f}")

stack = stacks()
for name, pred in candidate_preds.items():
    stack = stack.add_candidates(pred, name=name, fitted_models={name: fitted_models[name]})
blended = stack.blend_predictions(penalty=0.01, mixture=1.0, non_negative=True)

print("\nget_model_weights():\n", blended.get_model_weights())
print("\ncompare_to_candidates():\n", blended.compare_to_candidates())

new_data = test.drop(columns=["y"]).head(5)
print("\nBlendedStack.predict():\n", blended.predict(new_data))
print("\nSimpleEnsemble.predict() (equal-weight baseline):\n",
      SimpleEnsemble(models=fitted_models).predict(new_data))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">linear: holdout RMSE = 1.341
tree: holdout RMSE = 1.395
forest: holdout RMSE = 1.675

get_model_weights():
          model    weight  contribution_pct
0       linear  0.602873         58.090616
1         tree  0.434942         41.909384
2       forest  0.000000          0.000000
3  (Intercept) -0.038958               NaN

compare_to_candidates():
       model      rmse       mae  r_squared
0  Ensemble  1.236643  0.991859   0.861089
1    linear  1.341277  1.110195   0.836587
2      tree  1.395011  1.063226   0.823232
3    forest  1.675436  1.307233   0.745021

BlendedStack.predict():
       .pred
0  1.510960
1 -2.062568
2 -4.047473
3 -3.446724
4 -2.975664

SimpleEnsemble.predict() (equal-weight baseline):
       .pred
0  1.330388
1 -1.720142
2 -3.902363
3 -2.938665
4 -2.686089</div>

The Lasso-penalized ElasticNet meta-learner drops `forest` entirely
(weight 0.0) and splits credit 58/42 between `linear` and `tree` -- and the
resulting ensemble (RMSE 1.237) scores below every individual base model,
including the best one (`linear` at 1.341).

> **Note:** That 1.237 is in-sample for the meta-learner: the weights were
> learned on the same 50 holdout rows that `compare_to_candidates()` scores.
> The library says so. `add_candidates()` warns that the frames have no
> `.fold` or `.config` column and may not be out-of-fold predictions, and
> `compare_to_candidates()` warns that it reports "in-sample meta-learner
> performance". Chapter 71 scores a stack on rows the meta-learner never saw.

![Left, bar chart of the stack weights: linear 0.60, tree 0.43 and forest 0.00. Right, holdout RMSE for the ensemble (1.237) and the three members (1.341, 1.395 and 1.675).](../images/ch37_blended_stack_weights.png)

*Left: the weights from get_model_weights(). Right: the rows of compare_to_candidates(). The blend is lower than the best single model.*

**Decision guidance: `BlendedStack` vs. `SimpleEnsemble`?** Reach for
`SimpleEnsemble` first as a zero-cost baseline -- it needs no CV predictions,
just already-fitted models. Only invest in the full `stacks()` ->
`blend_predictions()` pipeline (which requires proper out-of-fold predictions
via `fit_resamples(control={"save_pred": True})` to avoid overfitting the
meta-learner) when you have reason to believe the base models are unequally
good or good in different regions -- if `SimpleEnsemble`'s equal-weight
average already performs close to the best individual model, a learned blend
is unlikely to earn its added complexity and CV cost.

**Resampling results go straight into `add_candidates()`.** As in R's
`tune::collect_predictions()`, the saved predictions carry the outcome column
(named after the outcome) when `control={"save_pred": True}`, and
`add_candidates()` reads the truth and the `.resample` id from the results
itself (earlier versions had no truth column and raised `ValueError`). Members
are split by `.config`: a `fit_resamples()` result passed with `name="lin"`
becomes one member, `lin_config_001`, and a `tune_grid()` result gives one
member per `.config` (`tree_config_001`, `tree_config_002`, ...).

**Pitfall (OBSERVED): a whole `WorkflowSetResults` collapses into one member.**
Every workflow in a `WorkflowSet` uses `config_001`, so
`stacks().add_candidates(cv_results, name="ws")` merges all three workflows
into a single member, `ws_config_001`. It warns ("Candidate 'ws' holds 3
distinct 'wflow_id' values, but candidates are split into members by '.config'
only ... Pass one frame per workflow, each with its own name=.") and does not
raise. Split the saved predictions by `wflow_id` yourself:

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg, decision_tree, rand_forest
from py_workflowsets import WorkflowSet
from py_rsample import vfold_cv
from py_stacks import stacks

np.random.seed(11)
n = 200
x1 = np.random.normal(0, 1, n)
x2 = np.random.normal(0, 1, n)
x3 = np.random.normal(0, 1, n)
y = 3 * x1 - 2 * np.maximum(x2, 0) + 0.5 * x1 * x3 + np.random.normal(0, 1, n)
data = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

models = {
    "linear": linear_reg().set_engine("sklearn"),
    "tree": decision_tree(tree_depth=4).set_engine("sklearn").set_mode("regression"),
    "forest": rand_forest(trees=100).set_engine("sklearn").set_mode("regression"),
}

wf_set = WorkflowSet.from_cross(formulas=["y ~ ."], models=list(models.values()))
cv_results = wf_set.fit_resamples(vfold_cv(data, v=5, seed=1), control={"save_pred": True})
oof = cv_results.collect_predictions()
print(oof.columns.tolist(), len(oof))

cv_stack = stacks()
for wflow_id, frame in oof.groupby("wflow_id", sort=False):
    cv_stack = cv_stack.add_candidates(frame, name=wflow_id)
blended_cv = cv_stack.blend_predictions()
print(blended_cv.get_model_weights())

truth_from_row = data["y"].to_numpy()[oof[".row"].to_numpy()]
print("truth rebuilt from .row matches the saved outcome:", bool(np.allclose(truth_from_row, oof["y"])))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">['.pred', '.resample', '.config', 'y', '.row', 'wflow_id'] 600
                                model    weight  contribution_pct
0     formula_1_linear_reg_config_001  0.672310         62.128041
1    formula_1_rand_forest_config_001  0.273075         25.234790
2  formula_1_decision_tree_config_001  0.136751         12.637169
3                         (Intercept)  0.065178               NaN
truth rebuilt from .row matches the saved outcome: True</div>

With out-of-fold rows from all 200 observations the forest keeps a weight; on
the 50-row holdout above it got none. This stack has no fitted members bound
to it, so `blended_cv.predict()` raises `ValueError: No fitted base models
available for prediction.` until you pass `fitted_models=` (keyed by the member
names shown) or `model_defs=` and call `fit_members()` (Chapter 70).

> **Note:** `.row` in `collect_predictions()` is the row's position in the
> data you resampled, as the last line shows, so `data.iloc[oof[".row"]]`
> recovers the original rows. (Earlier versions stored the position within
> the fold's assessment set, and a join on it fetched unrelated rows.) You
> rarely need the join, because the outcome column is already there.

---

## py_story

**What problem this solves.** `py_story` translates a fitted model's numeric
outputs (coefficients, SHAP values, PDP/ALE curves) into natural-language,
stakeholder-facing narratives and exportable reports -- the "so what" layer on
top of Chapter 18's SHAP explanations and Chapter 26's causal-versus-prediction
distinction. Chapter 27 covers `ModelStory` and its executive summary, and
Chapters 72-75 cover importance and relationships, diagnostics, `StorySet`
with variable reports, and the report files. The focus here is the package's
internal architecture -- the narrative-generation engine `ModelStory`
delegates to -- with a short run of the two export functions that need an
optional dependency.

**Key public API beyond `ModelStory`/`StorySet`** (the focus of Chapters 27 and 72-75):

- `py_story.narrative.feature_narrator.FeatureNarrator` (also importable as
  `py_story.FeatureNarrator`) -- the low-level
  engine `ModelStory.generate_feature_stories()` calls internally. Consumes
  pre-computed importance/relationship/causal rows and formats them into
  prose; does no analysis itself (pure formatting/interpretation layer).
- `py_story.narrative.model_narrator.ModelNarrator` -- the model-level
  counterpart, used by `generate_executive_summary()`. That method defaults to
  `split="test"`, so the headline metrics are out-of-sample; on a fit with no
  test split it warns and falls back to `'train'` (Chapter 27).
- `py_story.llm.narrative_enhancer.NarrativeEnhancer(backend="openai"|
  "anthropic"|None)` -- optional LLM post-processing pass over the
  template-generated prose for more natural phrasing. `backend=None` (or a
  missing API key/package, which adds a `UserWarning`) degrades gracefully to
  returning the original text
  unchanged rather than raising -- safe to leave wired into a pipeline that
  may or may not have LLM credentials configured.
- `py_story.export.generate_html_report()` / `generate_pptx_report()` /
  `generate_pdf_report()` -- the three formats behind `ModelStory
  .export_report()` (HTML only) and the two siblings, callable directly for
  presentation slides or a print-ready PDF.

**How it composes with the rest of the stack.** `ModelStory` wraps
`py_interpret` (Chapter 18, SHAP), `py_sensitivity`-style relationship curves
(via its own `analysis/` submodule: PDP/ALE/ICE), and `py_causal`-adjacent
causal-versus-prediction framing (Chapter 26) into one narrative object per fitted
model; `StorySet` fans that out across a `WorkflowSet`'s multiple fits
(Chapter 11) for consensus reporting.

**Worked example** -- calling `FeatureNarrator` and `NarrativeEnhancer`
directly (the layer under `ModelStory`), then the PPTX and PDF exporters
(Chapter 75 covers what goes into each report):

```python
import numpy as np, pandas as pd, textwrap, warnings
from py_parsnip import linear_reg
from py_story import ModelStory
from py_story.narrative.feature_narrator import FeatureNarrator
from py_story.llm.narrative_enhancer import NarrativeEnhancer
from py_story.export import generate_pptx_report, generate_pdf_report

np.random.seed(9)
n = 200
temperature = np.random.normal(20, 6, n)
promotion = np.random.binomial(1, 0.3, n)
price = np.random.normal(12, 2, n)
sales = 50 + 2.2*temperature + 18*promotion - 3.0*price + np.random.normal(0, 5, n)
data = pd.DataFrame({"sales": sales, "temperature": temperature, "promotion": promotion, "price": price})

fit = linear_reg().fit(data, "sales ~ temperature + promotion + price")
story = ModelStory(fit, data, target_col="sales")
importance = story.analyze_importance(method="auto")
print(importance[["feature", "importance", "rank", "importance_category"]])

narrator = FeatureNarrator(target_col="sales", target_stats={
    "mean": data["sales"].mean(), "std": data["sales"].std(),
    "min": data["sales"].min(), "max": data["sales"].max(),
})
top_row = importance[importance["feature"] == "temperature"].iloc[0]
narrative = narrator.narrate_feature(feature="temperature", importance_row=top_row)
print("\n" + textwrap.fill(narrative, 80))

enhanced = NarrativeEnhancer(backend=None).enhance_summary(narrative)
print("\nunchanged when backend=None:", enhanced == narrative)

try:
    generate_pptx_report(story, "story_report.pptx", title="Sales Driver Story")
except ImportError as e:
    print("\npptx export:", str(e).replace("\n", " "))

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    pdf_path = generate_pdf_report(story, "story_report.pdf", title="Sales Driver Story")
print("pdf export returned path:", pdf_path)
for w in caught:
    if "WeasyPrint" in str(w.message):
        print(textwrap.fill(f"{w.category.__name__}: {w.message}", 80))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">       feature  importance  rank importance_category
0  temperature   10.836033     1            critical
1    promotion    6.778305     2            moderate
2        price    4.770847     3               minor

temperature is a critical feature and ranks as the 1st most important predictor,
accounting for 10.84 of model influence. temperature shows predictive value but
requires further investigation (e.g., randomized experiment or causal analysis)
to confirm interventional impact on sales.

unchanged when backend=None: True

pptx export: python-pptx required for PowerPoint export. Install with: pip install python-pptx
pdf export returned path: story_report.html
UserWarning: WeasyPrint is not available (No module named 'weasyprint'). Install
with: pip install weasyprint (and Pango). Wrote an HTML report to
'story_report.html' instead of 'story_report.pdf'; the returned path is the file
that was written.</div>

> **Note:** Without `weasyprint` (or its Pango libraries), as in this
> environment, `generate_pdf_report()` writes an HTML report instead. It swaps
> the extension of your path for `.html`, so HTML never lands in a file named
> like a PDF, emits the `UserWarning` shown above, and returns the path of the
> file it wrote: `story_report.html`, not the `story_report.pdf` you asked
> for. (Earlier versions did this with no warning.) Code that attaches or
> uploads the result should still check the returned path's suffix rather
> than assume it matches `output_path`. `generate_pptx_report()` is stricter:
> without `python-pptx` it raises an `ImportError` with an install hint
> rather than writing a different format.

---

## py_reconcile

**What problem this solves.** `py_reconcile` makes a set of independently
produced forecasts across a hierarchy (e.g. total sales, per-region, per-store)
*coherent* -- children summing exactly to parents -- which independent
per-series models essentially never satisfy on their own. Chapter 23 covers
the full API (`HierarchySpec`, all four method classes, `reconcile()`,
`NestedWorkflowFit.reconcile()`) in Tier-1 depth. This section adds a
quantitative side-by-side of what the methods actually *buy* you: not just
coherence (all four methods deliver that by construction) but **accuracy**
against a known truth, which is the actual reason to prefer one method over
another.

**Key public API** (`py_reconcile.__all__`): `HierarchySpec.from_groups(data,
levels=[...])` / `.from_matrix(...)` builds the summing matrix `S`;
`BottomUp()`, `TopDown(method=...)`, `MinTrace(variant=...)`,
`OptimalCombination()` (a documented alias for `MinTrace("ols")`) are the four
method classes; `reconcile(base_forecasts, hierarchy, method)` applies one (or
a list, for comparison) and returns a `ReconciliationResults` with
`.coherence_check()` and `.collect_metrics(truth=...)` (a long frame of
`level`/`series`/`metric`/`value`; the default RMSE and MAE rows are labelled
`_rmse` and `_mae`).

**How it composes with the rest of the stack.** `HierarchySpec.from_groups()`
consumes the same group-column convention `py_workflows.Workflow.fit_nested()`
uses for panel data (Chapter 24); `NestedWorkflowFit.reconcile()` (Chapter 23)
is the glue that turns per-group `py_parsnip` forecasts straight into
`reconcile()`'s `base_forecasts` argument without the user building the
DataFrame by hand.

**Worked example** -- a 2-level, 9-series hierarchy (Total, 2 regions, 6
stores) with a known true bottom level and deliberately incoherent, biased
base forecasts (simulating independently-fit per-series models, including a
`Total`-level model with its own systematic bias), comparing all four methods
against the ground truth:

```python
import numpy as np, pandas as pd
from py_reconcile import HierarchySpec, reconcile, BottomUp, TopDown, MinTrace, OptimalCombination

np.random.seed(3)
panel = pd.DataFrame(
    [{"region": r, "store": s} for r, stores in
     {"East": ["E1", "E2", "E3"], "West": ["W1", "W2", "W3"]}.items() for s in stores]
)
spec = HierarchySpec.from_groups(panel, levels=["region", "store"])
print("n_total:", spec.n_total, " n_bottom:", spec.n_bottom)

true_bottom = np.array([120, 95, 140, 80, 60, 100], dtype=float)
true_all = spec.S @ true_bottom
noise = np.random.normal(0, 8, spec.n_total)
base = true_all + noise
base[0] -= 25  # Total's own independently-fit forecast is biased low
base_forecasts = pd.DataFrame({name: [base[i]] for i, name in enumerate(spec.names)})
truth_df = pd.DataFrame({name: [true_all[i]] for i, name in enumerate(spec.names)})
print("base forecast coherent?", spec.coherence_check(base_forecasts))

methods = {
    "BottomUp": BottomUp(),
    "TopDown (average_proportions)": TopDown(method="average_proportions"),
    "MinTrace (ols)": MinTrace("ols"),
    "OptimalCombination": OptimalCombination(),
}
rows = []
for name, method in methods.items():
    result = reconcile(base_forecasts, spec, method)
    rmse = np.sqrt(np.mean((result.forecasts.iloc[0] - truth_df.iloc[0]) ** 2))
    rows.append({"method": name, "coherent": result.coherence_check(),
                 "Total_reconciled": result.forecasts["Total"].iloc[0], "rmse_vs_truth": rmse})
print(pd.DataFrame(rows).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">n_total: 9  n_bottom: 6
base forecast coherent? False
                       method  coherent  Total_reconciled  rmse_vs_truth
                     BottomUp      True        569.006398      12.344873
TopDown (average_proportions)      True        584.309028       6.677035
               MinTrace (ols)      True        587.265274       4.911037
           OptimalCombination      True        587.265274       4.911037</div>

All four methods deliver perfect coherence (as they must, by construction) --
but they disagree substantially on accuracy. `BottomUp` (which discards the
`Total`-level forecast entirely and just sums the bottom series) does worst
here because it throws away information; `MinTrace(ols)` and
`OptimalCombination` -- confirmed numerically identical, validating the
documented alias -- win by combining information across every level via the
summing-matrix-only least-squares solution. This is the practical argument for
`MinTrace`/`OptimalCombination` over `BottomUp`/`TopDown` that Chapter 23's
API-focused walkthrough doesn't quantify.

**Pitfall (OBSERVED, API correction).** The argument names in
this worked example differ from what a plausible first guess would produce:
`TopDown(method=...)` only accepts `"average_proportions"` or
`"proportions_of_averages"` -- `"forecast_proportions"` (a reasonable-sounding
guess) raises `ValueError` immediately. `MinTrace` takes `variant=` (or, as
root `CLAUDE.md` documents and this example confirms, works fine
positionally: `MinTrace("ols")`) -- passing `method="ols"` raises
`TypeError: MinTrace.__init__() got an unexpected keyword argument 'method'`.
`HierarchySpec.from_groups()` likewise takes `levels=[...]`; `group_col=`
raises `TypeError`. All three were found by running the code.

---

## py_causal

**What problem this solves.** `py_causal` estimates treatment effects (ATE
and CATE) with methods designed to hold up under model misspecification in
ways a plain regression coefficient is not. Chapter 26 covers `causal_forest`,
the four meta-learners (T/S/X/R, as classes and as the `tlearner_reg()` ...
`rlearner_reg()` model specs), the convenience functions
(`estimate_ate`/`estimate_cate`), and the diagnostics
(`balance_check`/`overlap_check`/`refutation_test`) in full depth. Two things
are left for this section: how well `RLearner` recovers a *known* individual
effect next to `XLearner`, and the AIPW (Augmented Inverse Propensity
Weighting) estimator, which Chapter 26 does not cover. Chapter 104 picks up
`aipw_ate`'s propensity trimming with `overlap_plot`.

**Key public API used here:**

- `RLearner(base_model=None, n_folds=2, propensity_clip=0.01)` -- the
  Nie & Wager (2021) orthogonal/Neyman learner. Cross-fits nuisance models for
  `E[Y|X]` and `E[W|X]`, forms residuals, and fits the CATE model by
  minimizing the R-loss on the residualized pseudo-outcome. Its defining
  property (unlike T/S/X-Learner) is first-order insensitivity to nuisance
  model *errors* -- at the cost of needing more data to actually realize that
  insensitivity (see the pitfall below).
- `aipw_ate(data, outcome, treatment, covariates, outcome_model=None,
  propensity_C=1.0, trim_lower=0.01, trim_upper=0.99, cross_fit=True,
  n_folds=5, alpha=0.05, random_state=42)`
  -- doubly-robust ATE: correct if *either* the propensity model or the
  outcome model is correctly specified (not both). Returns an `AIPWEstimate`
  with a real influence-function (sandwich) standard error, confidence
  interval, z-stat, and p-value -- not just a point estimate. `outcome_model`
  accepts a plain sklearn regressor *or* a `py_parsnip` `ModelSpec`
  (`linear_reg()`, `boost_tree()`, ...).
- `AIPWEstimate` -- the dataclass result: `.ate`, `.std_error`, `.ate_ci`,
  `.z_stat`, `.p_value`, `.influence_values` (per-observation influence
  scores), `.propensity_scores`/`.treatment_used` (the rows kept),
  `.n_trimmed`/`.n_used` (rows dropped by extreme-propensity trimming) and a
  `.diagnostics` dict.

**How it composes with the rest of the stack.** `aipw_ate`'s `outcome_model=`
parameter is the direct bridge to `py_parsnip` -- any registered model spec
can be the AIPW estimator's outcome nuisance model, so a
`boost_tree()` or `rand_forest()` spec plugs in exactly like a sklearn
regressor would.

**Worked example** -- a heterogeneous-effect simulation (treatment effect
declines with age, propensity itself depends on age -- realistic confounding),
comparing `RLearner` and `XLearner` CATE recovery, then `aipw_ate` for the
population ATE with a real confidence interval:

```python
import numpy as np, pandas as pd
from py_causal import RLearner, XLearner, aipw_ate

np.random.seed(5)
n = 800
age = np.random.uniform(18, 70, n)
income = np.random.normal(50000, 15000, n)
propensity = 1 / (1 + np.exp(-(age - 45) / 10))
treatment = (np.random.uniform(0, 1, n) < propensity).astype(int)
true_cate = 40 - 0.5 * age  # younger customers benefit more
outcome = 200 + 0.002*income - 1.0*age + treatment*true_cate + np.random.normal(0, 15, n)
data = pd.DataFrame({"revenue": outcome, "treatment": treatment, "age": age, "income": income})
covariates = ["age", "income"]
print("True ATE:", true_cate.mean().round(3))

rlearner = RLearner(n_folds=5).fit(data, "revenue", "treatment", covariates)
rcate = rlearner.predict(data)
print("RLearner: mean CATE =", rcate.mean().round(3),
      " corr with true CATE =", np.corrcoef(rcate, true_cate)[0, 1].round(3))

xlearner = XLearner().fit(data, "revenue", "treatment", covariates)
xcate = xlearner.predict(data)
print("XLearner: mean CATE =", xcate.mean().round(3),
      " corr with true CATE =", np.corrcoef(xcate, true_cate)[0, 1].round(3))

result = aipw_ate(data, "revenue", "treatment", covariates, n_folds=5)
print("\nAIPW ATE:", round(result.ate, 3), " std_error:", round(result.std_error, 3))
print("AIPW 95% CI:", tuple(round(v, 3) for v in result.ate_ci))
print("n_trimmed / n_used:", result.n_trimmed, "/", result.n_used)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">True ATE: 18.172
RLearner: mean CATE = 13.857  corr with true CATE = 0.091
XLearner: mean CATE = 16.149  corr with true CATE = 0.436

AIPW ATE: 17.137  std_error: 1.467
AIPW 95% CI: (14.262, 20.012)
n_trimmed / n_used: 0 / 800</div>

The AIPW confidence interval correctly contains the true ATE (18.17), and its
point estimate (17.14) is close. `aipw_ate` also raises a clean, immediate
`ValueError` ("Treatment column 'treatment' must be binary 0/1; found values
[0, 2].") if the treatment column isn't coded 0/1 -- verified by mutating the
column and re-running.

**Decision guidance: RLearner vs. the other meta-learners?** Reach for
`XLearner` (the learner Chapter 26's practical example carries into its
refutation tests) first. `RLearner`'s orthogonality property is a real theoretical
guarantee (first-order insensitivity to nuisance-model error) but is an
*asymptotic* one -- it assumes enough data for the cross-fitting split to
still leave each fold well-estimated.

**Pitfall (OBSERVED).** On this section's n=800 dataset, `RLearner`'s
individual-level CATE recovery is dramatically worse than `XLearner`'s
(correlation with the true per-observation effect: 0.091 vs 0.436) despite
`RLearner` being the theoretically preferred estimator asymptotically. This
is not a bug. Two things work against the R-learner at this size. The R-loss
weights each row by `w_res^2` (the squared treatment residual), which averages
`e(x)(1 - e(x))` and so is smallest where the propensity is extreme -- here
the youngest and oldest customers (fitted propensities run from 0.05 to
0.95), the rows that say most about how the effect changes with age. And
5-fold cross-fitting on 800 rows leaves
each nuisance model trained on only ~640 rows. Do not assume "more
theoretically robust" means "better on your actual dataset size" -- check both
against a validation target (or, when no ground truth is available, against
`refutation_test`, Chapter 26) before trusting one meta-learner's CATE ranking
over another's.

---

## py_sensitivity

**What problem this solves.** `py_sensitivity` answers "how much would the
prediction change if this input were different?" with perturbation-based
methods. `SUPPORTED_METHODS` lists 11: `pfi`, `pdp`, `ice`, `ale`, `oat`,
`tornado`, `elasticity`, `morris`, `pdp_2d`, `ale_2d` and `h_statistic`.
Chapter 34 introduces the dispatcher and PFI, and Chapters 63-68 take the
method families one at a time. The focus here is the architecture layer
underneath the dispatcher -- `PreprocessBridge` and `VariableBinding` -- which
Chapter 69 teaches on a recipe that lags a *predictor*. This section runs the
same layer on a recipe that also lags the *outcome*, the usual shape of this
book's time series recipes, where "the sensitivity of `sales`" has to mean
something even though the model only ever sees `sales_lag_1` and
`sales_lag_7`.

**Key public API used here:**

- `PreprocessBridge(fit, history_buffer=None)` -- one bridge per fit. Walks
  the fit's recipe ancestry to resolve user-facing variable names to the set
  of baked columns descending from them, caching the result. The outcome is
  never given a binding of its own, and it and the date are left off the
  default variable list.
- `VariableBinding` -- the per-variable resolution result:
  `.baked_columns` (all descendant columns), `.primary_column`,
  `.is_deterministic` (calendar-only features like Fourier/date terms, excluded
  from sweeps by default), `.requires_history` (True for lag/rolling/ewm
  descendants), `.origin_steps` (which recipe step classes produced it).
- The `perturb=` argument to `sensitivity()`/`fit.sensitivity()`: `"baked"`
  works on the already-baked model matrix (cheap, but a baked column name
  such as `sales_lag_1` touches only ONE of a lagged variable's descendant
  columns); `"raw"`
  perturbs the *original* column and re-runs the recipe's `bake()`, correctly
  disturbing every descendant column together (more faithful, but requires
  enough history via `history_buffer=` to satisfy lag/rolling warm-up).
- `result.metadata["caveats"]` -- `sensitivity()` runs `sensitivity_caveats`
  for you (`caveats=True` by default) and stores what it finds, for example a
  `small_sample` entry below 100 rows (Chapter 34).

**How it composes with the rest of the stack.** `PreprocessBridge` is what
lets `fit.sensitivity()` accept the same `variables=["price"]` a user would
type into a recipe step, without needing to know the baked column names the
recipe happened to generate (and, under `perturb="raw"`, the outcome name
`"sales"` when the recipe builds a fitted predictor from it) -- the same raw/baked translation problem
`py_story`'s relationship analysis (above) and `py_interpret`'s SHAP explainer
(Chapter 18) each solve independently for their own purposes.

**Worked example** -- a recipe that lags the outcome
(`step_lag(["sales"], lags=[1, 7])`) and a predictor
(`step_lag(["price"], lags=[1])`), inspecting how `"price"` and `"sales"`
resolve, then comparing `perturb="raw"` on `sales` (shuffles the raw column
and re-bakes, so both lag columns move) against `perturb="baked"` on
`sales_lag_1` alone:

```python
import warnings
import numpy as np, pandas as pd
from py_recipes import recipe
from py_parsnip import rand_forest
from py_workflows import workflow
from py_sensitivity.preprocess import PreprocessBridge

np.random.seed(21)
n = 150
dates = pd.date_range("2023-01-01", periods=n, freq="D")
data = pd.DataFrame({
    "date": dates,
    "sales": 100 + np.cumsum(np.random.normal(0.3, 3, n)),
    "price": 10 + np.random.normal(0, 0.5, n),
})
rec = (recipe(data, "sales ~ .")
       .step_lag(["sales"], lags=[1, 7])
       .step_lag(["price"], lags=[1])
       .step_normalize(["price"])
       .step_naomit())
fit = workflow().add_recipe(rec).add_model(rand_forest(trees=200).set_mode("regression")).fit(data)

eval_data = data.tail(30).reset_index(drop=True)
history = data.iloc[:-30]          # the 120 rows immediately before eval_data

bridge = PreprocessBridge(fit, history_buffer=history)
print("required_history():", bridge.required_history())
for b in bridge.resolve_variables(["price", "sales"]):
    print(f"{b.name!r}: baked_columns={b.baked_columns}, requires_history={b.requires_history}, "
          f"origin_steps={b.origin_steps}")
print("default variables:", [b.name for b in bridge.resolve_variables()])

cols = ["feature", "importance", "n_samples_used"]
pfi = dict(method="pfi", n_repeats=5, random_state=0)
raw = fit.sensitivity(eval_data, variables=["sales"], perturb="raw", history_buffer=history, **pfi)
baked = fit.sensitivity(eval_data, variables=["sales_lag_1"], perturb="baked", **pfi)
print("\nraw:\n" + raw.to_frames()[0][cols].to_string(index=False))
print("baked:\n" + baked.to_frames()[0][cols].to_string(index=False))
print("caveats:", [c["code"] for c in raw.metadata["caveats"]])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">required_history(): 7
'price': baked_columns=('price', 'price_lag_1'), requires_history=True, origin_steps=('PreparedStepLag',)
'sales': baked_columns=('sales',), requires_history=False, origin_steps=()
default variables: ['price']

raw:
feature  importance  n_samples_used
  sales    0.685002              30
baked:
    feature  importance  n_samples_used
sales_lag_1    0.725507              23
caveats: ['small_sample']</div>

`price` resolves to both of its baked columns and is flagged
`requires_history`. `sales` is the outcome, so the bridge keeps no binding for
it: the name resolves to itself with no descendants listed, and the columns
the recipe builds from it are reported separately by
`bridge.outcome_derived_columns()` (`['sales_lag_1', 'sales_lag_7']` here).
`sensitivity()` accepts the outcome in `variables=` in exactly one situation:
a raw perturbation on a fit whose recipe derives at least one fitted predictor
from it, as here. The engine then shuffles the raw `sales` column, re-bakes,
and scores against the unshuffled outcome, so `sales_lag_1` and `sales_lag_7`
both move.

**Pitfall (OBSERVED).** Notice `n_samples_used` differs: 30 for `perturb="raw"`
vs. 23 for `perturb="baked"`. `eval_data` alone (30 rows, no antecedent
history) can't compute `sales_lag_7` for its first 7 rows -- baking it in
isolation drops those rows via `step_naomit()`, losing 7 of 30 evaluation rows
(30 - 7 = 23). `perturb="raw"` avoids this because it prepends the last
`required_history()` rows of the buffer (7 here) before baking, so every one
of `eval_data`'s 30 rows keeps a valid lag. This is a concrete, observed reason
to prefer `perturb="raw"` with an explicit `history_buffer=` over the cheaper
`"baked"` whenever the evaluation window is short relative to the
recipe's warm-up requirement -- not just for the "touches every descendant
column together" correctness argument.

**Pitfall (OBSERVED): the buffer must end where the evaluation rows begin.**
The bridge prepends the buffer's tail as it is and does not match dates.
Omitting `history_buffer=` does not raise: the bridge falls back to the
fit's stored training data. That is right when the evaluation rows follow the
training rows. Here they are the last 30 training rows, so the fallback (and
equally `history_buffer=data`) puts the series' final 7 rows in front of the
window, and the first evaluation rows get lags from the wrong dates. The
number still comes back, now with a `UserWarning` (once per call, when the
two frames share a datetime column). The other mismatches between a name and
a perturbation mode are refused:

```python
import warnings
import numpy as np, pandas as pd
from py_recipes import recipe
from py_parsnip import rand_forest
from py_workflows import workflow

np.random.seed(21)
n = 150
dates = pd.date_range("2023-01-01", periods=n, freq="D")
data = pd.DataFrame({
    "date": dates,
    "sales": 100 + np.cumsum(np.random.normal(0.3, 3, n)),
    "price": 10 + np.random.normal(0, 0.5, n),
})
rec = (recipe(data, "sales ~ .")
       .step_lag(["sales"], lags=[1, 7])
       .step_lag(["price"], lags=[1])
       .step_normalize(["price"])
       .step_naomit())
fit = workflow().add_recipe(rec).add_model(rand_forest(trees=200).set_mode("regression")).fit(data)

eval_data = data.tail(30).reset_index(drop=True)
history = data.iloc[:-30]          # the 120 rows immediately before eval_data

pfi = dict(method="pfi", n_repeats=5, random_state=0)

def pfi_row(**kw):
    out = fit.sensitivity(eval_data, **pfi, **kw).to_frames()[0]
    return out[["feature", "importance", "importance_category"]].to_string(index=False, header=False)

def refused(**kw):
    try:
        return pfi_row(**kw)
    except Exception as e:
        return f"{type(e).__name__}: {str(e).split('. ')[0]}"

print("raw, history = rows before the window :", pfi_row(variables=["sales"], perturb="raw", history_buffer=history))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    print("raw, no buffer (training-data fallback):", pfi_row(variables=["sales"], perturb="raw"))
order = [str(x.message) for x in w if "do not precede" in str(x.message)]
print("  UserWarnings:", len(order), "|", order[0].split(": history ends")[0])
print("raw, baked column name :", refused(variables=["sales_lag_1"], perturb="raw", history_buffer=history))
print("baked, outcome name    :", refused(variables=["sales"], perturb="baked"))
print("raw, short buffer      :", refused(variables=["sales"], perturb="raw", history_buffer=data.head(3)))

no_lag = workflow().add_formula("sales ~ price").add_model(rand_forest(trees=20).set_mode("regression")).fit(data)
try:
    no_lag.sensitivity(eval_data, variables=["sales"], perturb="raw", **pfi)
except Exception as e:
    print("outcome, nothing derived from it:", f"{type(e).__name__}: {str(e).split('. ')[0]}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">raw, history = rows before the window : sales 0.685002 critical
raw, no buffer (training-data fallback): sales 0.83959 critical
  UserWarnings: 1 | perturb='raw': the 7 history rows prepended for the lag/rolling steps (the tail of the stored training data) do not precede the evaluation rows
raw, baked column name : SensitivityError: perturb='raw' cannot permute ['sales_lag_1']: they are not columns of the evaluation data (recipe-derived columns exist only after baking)
baked, outcome name    : SensitivityError: variables= names the outcome column ['sales'], which is not a column of the baked feature matrix that method='pfi' with perturb='baked' perturbs
raw, short buffer      : MissingHistoryBufferError: history_buffer has 3 rows but this workflow's lag/rolling steps need at least 7.
outcome, nothing derived from it: SensitivityError: variables= names the outcome column ['sales']</div>

The misaligned fallback moves the importance of `sales` from 0.685 to 0.840,
and the warning says why: the prepended history ends on 2023-05-30 while the
evaluation rows start on 2023-05-01. A baked column name under
`perturb="raw"` and the outcome under `perturb="baked"` both raise
`SensitivityError` (earlier versions returned `NaN` and exactly 0.0, each
labelled `critical`); the second message goes on to name the derived columns
to use, `['sales_lag_1', 'sales_lag_7']`. The outcome is also refused, in
either mode, on a fit that builds no model input from it. So pair
`perturb="raw"` with raw names and `perturb="baked"` with baked names.
`MissingHistoryBufferError` is raised when no buffer can be found at all or
when it is shorter than `required_history()`.

> **Note:** `importance_category` is `critical` for the single variable in
> each run above because rank 1 of one is always inside the top 20%; the label
> says nothing about magnitude. Two cases are taken out of the rank bands: an
> importance that is not finite gets the category `undefined` and a rank of
> `<NA>`, and an importance of 0 or below gets `minor` whatever its rank.

---

## py_optimize

**What problem this solves.** `py_optimize` answers the prescriptive question:
given a fitted model, which values of the inputs you control give the best
predicted outcome, inside bounds and constraints? It searches by calling
`fit.predict()` and never refits. The teaching homes are
[Chapter 50](50-prescriptive-optimisation.md) (function entry points) and
[Chapter 99](99-the-opt-spec-verb-api.md) (the verb interface), with Chapters
56 to 62, 84 and 87 to 89 for input types, constraints, solvers, nested fits,
desirability and horizons. This section is the short map.

**Key public API** (everything `py_optimize` exports):

- `optimize_inputs(fit, baseline, decision_vars, objective="maximize", ...)`
  -- one row, one response.
- `optimize_desirability(fits, desirabilities, ...)` -- several responses
  traded off through desirability ramps.
- `optimize_path(fit, new_data, decision_vars, ...)` -- a decision per step
  over a horizon; `OptimizeResult.path_table()` reads it back long.
- `optimize_shared(fit, baseline, decision_vars, shared_constraints, ...)` --
  several rows that share a budget.
- `opt_spec(fit, ...)` returning an `OptSpec`, then `set_objective` /
  `add_constraint` / `set_engine` / `fit()` -- the same problems built one
  verb at a time. `set_engine` (and the `method` argument of the function
  entry points) accepts `auto`, `tree_milp` (exact mixed-integer search when
  the fitted model is a tree), `slsqp` (SciPy SLSQP), `optuna` (TPE search;
  the `[optimize]` extra) and `cma` (CMA-ES; the same extra). `trust_constr`
  is the other SciPy solver. [Chapter 99](99-the-opt-spec-verb-api.md) walks
  the verbs; this list is only the engine names.
- `OptimizeResult` with `tidy()`, `glance()` and `augment()`.

**How it composes with the rest of the stack.** The first argument is any
fitted `WorkflowFit` (or a `NestedWorkflowFit` with `group=`), so the
formula or recipe is applied to every candidate exactly as it was at training
time. `py_mcp` exposes the same search through its `optimize` module.

**Worked example** -- the same pricing problem solved through the function
and through the verbs, then a misspelt decision variable:

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_optimize import opt_spec, optimize_inputs

rng = np.random.default_rng(99)
n = 240
shop = pd.DataFrame({"demand": rng.normal(100, 10, n), "price": rng.uniform(8, 14, n),
                     "promo": rng.uniform(0, 30, n)})
shop["sales"] = (40 + 0.9 * shop["demand"] - 6.0 * shop["price"] + 1.6 * shop["promo"]
                 - 0.04 * shop["promo"] ** 2 + rng.normal(0, 3, n))
fit = (workflow().add_formula("sales ~ demand + price + promo + I(promo**2)")
       .add_model(linear_reg()).fit(shop))
baseline = {"demand": 100.0, "price": 11.0, "promo": 10.0}
levers = {"price": (8.0, 14.0), "promo": (0.0, 30.0)}

by_function = optimize_inputs(fit, baseline, levers, objective="maximize", seed=1)
by_verbs = (opt_spec(fit, baseline=baseline, decision_vars=levers)
            .set_objective("maximize").set_engine("auto", seed=1).fit())
for name, res in [("optimize_inputs", by_function), ("opt_spec", by_verbs)]:
    print(name, res.method, {k: round(v, 2) for k, v in res.best_inputs.items()},
          round(res.predicted, 2), res.converged)
print(by_verbs.tidy().round(2).to_string(index=False))
print(by_verbs.glance().round(2).to_string(index=False))

typo = opt_spec(fit, baseline=baseline, decision_vars={"pric": (8.0, 14.0)}).fit()
print(typo.converged, round(typo.improvement, 4), typo.best_inputs)
for w in typo.warnings:
    print("-", w[:150])
for w in by_verbs.warnings:
    print("*", w[:150])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">optimize_inputs differential_evolution+polish {'price': 8.0, 'promo': 19.55} 97.82 False
opt_spec differential_evolution+polish {'price': 8.0, 'promo': 19.55} 97.82 False
variable  baseline  recommended
   price      11.0         8.00
   promo      10.0        19.55
                       method  predicted  baseline_predicted  improvement  n_evals  converged  solver_success  n_warnings
differential_evolution+polish      97.82                76.3        21.52      249      False           False           2
True 0.0 {'pric': 11.0}
- decision_vars names column(s) ['pric'] that are not in the fit's training data, so predict() does not read them and they cannot move the prediction. C
- No expected signs were provided; optimisation used bounds and constraints only.
* The fitted prediction is not affine in the decision variables, so method='auto' used the heuristic search.
* No expected signs were provided; optimisation used bounds and constraints only.</div>

The two routes return the same optimum, and `tidy()` shows it against the
baseline. Promotion spend stops near 20 because the fitted curve turns over
there; price goes to its lower bound.

**Pitfall 1 (OBSERVED).** `converged` is `False` here although the answer is
the true optimum of the fitted surface. The model is not affine in `promo`, so
`method="auto"` used the heuristic search (the first `*` line above says
so), and that search reported `converged=False` and `solver_success=False`
after 249 evaluations. Read `improvement` and the `warnings` list as well
as `converged`.

**Pitfall 2 (OBSERVED).** A misspelt decision variable does not raise. The
search runs, moves nothing, and returns `converged=True` with
`improvement` 0.0. The only signal is the first entry of
`result.warnings`, so check it before acting on a result.

## py_signals

**What problem this solves.** `py_signals` compares a model's fair value with
the forward curve for the same delivery period, tracks how that divergence
closes as the period approaches settlement, and scores whether the divergence
was a usable signal. It is a consumer-tier package: among the other `py_*`
packages only `py_mcp` may import it. The teaching homes are Chapters 51 to
55, 76 to 78, 92 and [Chapter 100](100-simulating-trades-from-signals.md).

**Key public API:**

- `VintagedForecast`, `ForwardCurve`, `Settlements` -- the three typed
  inputs, each built with `from_dataframe`.
- `align(fundamentals, forwards, settlements=None, ...)` -> `DivergencePanel`,
  with drop accounting on `panel.alignment_report`.
- `assess_signal(panel, target_period, ...)` -> `AssessmentResult`.
- `py_signals.tidymodels`: `signal_ic`, `convergence_hit_rate`,
  `signals_from_workflow`, `signals_from_workflow_set`,
  `vintaged_forecast_from_predictions`, `entry_exit_pairs`.
  `signals_from_workflow` refits one workflow at each vintage
  ([Chapter 76](76-signals-from-a-workflow.md)). Three parameters that call
  does not show in the list above:
  `group_col` names a series id on the predict frames, forwards and
  settlements (the fit is still once per vintage; metrics are scored per
  group; it requires `assess=False`); `target_period_format` turns prediction
  dates into target periods (default `"%Y-%m"`; `"Q"` writes `YYYYQn` and
  counts `relative_horizon` in quarters); `inference=` forwards to
  `signal_ic` and `convergence_hit_rate` (`inference=True` adds the
  block-bootstrap `p_value`, `conf_low`, `conf_high` and `n_eff` columns;
  `alpha`, `n_resamples` and `seed` travel with it; the default is `False`).
  [Chapter 100](100-simulating-trades-from-signals.md) is the trade simulation.
- `simulate_trades`, `random_entry_baseline`, `default_trade_params`,
  `split_as_of_dates` -- trade simulation (Chapter 100).

**How it composes with the rest of the stack.** `signals_from_workflow` takes
a workflow and a set of vintages and produces the panel
from point-in-time predictions, so the fair value comes from the same
`py_workflows` and `py_backtest` machinery as any other forecast
(Chapter 76).

**Worked example** -- a seeded monthly market where the fair value leads the
spot price, aligned into a panel and scored at a three-month horizon:

```python
import warnings
import numpy as np, pandas as pd
from py_signals import ForwardCurve, Settlements, VintagedForecast, align, assess_signal, simulate_trades
from py_signals.tidymodels import signal_ic, convergence_hit_rate
warnings.filterwarnings("ignore")

rng = np.random.default_rng(100)
obs = pd.period_range("2016-01", "2023-12", freq="M").to_timestamp(how="end").normalize()
n = len(obs)
view, spot = np.zeros(n), np.full(n, 50.0)
for i in range(1, n):
    view[i] = 0.7 * view[i - 1] + rng.normal(0, 1.0)
    spot[i] = spot[i - 1] + 0.8 * view[i - 1] + rng.normal(0, 1.5)
fair, fwd, settle = [], [], []
for i, d in enumerate(obs):
    p0 = d.to_period("M")
    settle.append({"settlement_period": str(p0), "settlement_value": spot[i]})
    for h in range(0, 5):
        key = {"observation_date": d, "target_period": str(p0 + h)}
        fwd.append({**key, "forward_value": spot[i] + (rng.normal(0, 0.3) if h else 0.0)})
        fair.append({**key, "data_vintage": d - pd.Timedelta(days=2),
                     "fair_value": spot[i] + 3.0 * view[i] + rng.normal(0, 0.8)})
keys = {"observation_date": "observation_date", "target_period": "target_period"}
fundamentals = VintagedForecast.from_dataframe(
    pd.DataFrame(fair), value_col="fair_value", data_vintage="data_vintage", **keys)
forwards = ForwardCurve.from_dataframe(pd.DataFrame(fwd), value_col="forward_value", **keys)
settlements = Settlements.from_dataframe(
    pd.DataFrame(settle), settlement_period="settlement_period", value_col="settlement_value")

panel = align(fundamentals, forwards, settlements=settlements)
print(type(panel).__name__, panel.n_rows, panel.horizons, len(panel.target_periods))
print(panel.alignment_report)
ic = signal_ic(panel, horizon=3)
hit = convergence_hit_rate(panel, horizon=3)
print(ic.round(4).to_string(index=False))
print(hit.round(4).to_string(index=False))
res = assess_signal(panel, target_period="2023-12")
print(type(res).__name__, res.horizon, res.direction, round(res.current_divergence, 3))

no_settle = align(fundamentals, forwards)
trades = simulate_trades(no_settle, entry_horizon=3, entry_threshold=1.0)
print(len(trades.ledger), "trades;", trades.skipped_incomplete, "targets skipped as incomplete")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">DivergencePanel 480 [0, 1, 2, 3, 4] 100
{'fundamental_rows': 480, 'forward_rows': 480, 'panel_rows': 480, 'dropped_m0_forward_rows': 0, 'dropped_vintage_lag_rows': 0, 'cleared_premature_settlements': 374}
group    metric  value  n  horizon
  all signal_ic  0.446 93        3
group               metric  value  n  horizon
  all convergence_hit_rate 0.6882 93        3
AssessmentResult 0 SignalDirection.LONG 7.807
0 trades; 96 targets skipped as incomplete</div>

The panel has one row per observation date and delivery period, five
horizons deep. At three months the divergence has a positive information
coefficient and closes in the expected direction about two times in three.

**Pitfall (OBSERVED).** `align()` accepts a missing `settlements` argument,
and `simulate_trades` then returns an empty ledger without raising: every
target is counted in `skipped_incomplete`. An empty result here means "no
settlements", not "no signal".

## py_mcp

**What problem this solves.** `py_mcp` is the agent-facing wrapper around the
entire 8-layer stack plus every advanced package, exposed via the Model
Context Protocol so an LLM (Claude Desktop, Claude Code, or any other MCP
host) can drive py-tidymodels through typed tool calls instead of a human
writing Python. **Chapter 44 is the teaching home** (stateful chain, verified
counts, governance + agent without an in-process cron). This section stays
the catalog / executed-pitfall dive.

**Architecture.** `py_mcp.create_server()` returns a `fastmcp.FastMCP`
instance (`py_mcp/server.py`) configured with:

- **110 `@mcp.tool()`-decorated functions** across **20** modules under
  `py_mcp/tools/` (`metadata`, `data`, `modeling`, `recipes`, `tuning`,
  `evaluation`, `visualization`, `interpretation`, `advanced`, `governance`,
  `composition`, `workflowsets`, `sensitivity`, `search`, `optimize`,
  `planning`, `causal`, `lineage`, `signals`, `readers`) -- counted
  from `@mcp.tool` decorators on this tree.
  The earlier `agent` and `eda` modules are gone.
  Recount with `await mcp.list_tools()` after a module lands.
- **12 `@mcp.resource()` endpoints**: seven catalogs (`models://catalog`,
  `engines://catalog`, `steps://catalog`, `metrics://catalog`,
  `conformal://methods`, `frequencies://catalog`, `presets://automl`), four
  guides (`guide://usage`, `guide://leakage`, `guide://methods`,
  `guide://coverage`) and `health://status` -- read-only, cacheable reference
  data an agent can consult before choosing tool arguments, instead of
  guessing. `tidy_model` also carries the static app resource
  `ui://py-tidymodels/tidy-model` (Chapter 44).
- **10 `@mcp.prompt()` templates** (`quick_comparison`, `full_pipeline`,
  `time_series_forecast`, `panel_analysis`, `uncertainty_quantification`,
  `smart_recipe`, `split_planning`, `causal_analysis`,
  `hierarchical_forecast`, `reproducible_experiment`) -- pre-written
  multi-step instructions for common workflows,
  installable as slash-command-like shortcuts in an MCP host.
- **Per-module import isolation**: each of the 20 tool modules is imported
  inside its own `try/except`, logging a warning and continuing rather than
  taking down the whole server if one module's optional dependency (e.g. an
  interpretation module needing `shap`) is missing -- so a partial-extras
  install still serves every tool that *can* work.
- **`AppState`** (server-lifespan-scoped, reached via `ctx.lifespan_context`,
  *not* `ctx.app_state` -- a real bug fixed in a prior pass, see
  `tests/test_mcp/test_real_client_stateful_tools.py`'s own docstring):
  holds a `DatasetRegistry`, `ModelRegistry`, `ResultsRegistry`, and a
  `RateLimiter`, so datasets/models loaded in one tool call are visible to
  later tool calls **within the same client session** -- this statefulness is
  what lets the standard workflow (`load_dataset` -> `profile_for_modeling`
  -> `build_and_fit_workflow` -> `evaluate_model`) chain across calls at all.

**How it composes with the rest of the stack.** `py_mcp` calls into every
other package almost entirely through the same public APIs this book teaches
elsewhere -- `build_and_fit_workflow` is a thin wrapper around
`py_workflows.Workflow`/`py_parsnip` model specs/`py_recipes` steps;
`sensitivity_run` wraps `py_sensitivity.sensitivity()`;
`generate_model_story` wraps `py_story.ModelStory`. It adds essentially no new
modeling logic of its own -- its value is the typed, discoverable,
stateful tool surface on top. The model-building tools share one helper, `build_model_spec` (`py_mcp/tools/model_params.py`). It takes `mode` and `quantile_levels` either as explicit fields or inside `model_params`, pops them out, and applies them with `ModelSpec.set_mode` rather than as factory keyword arguments. Quantile mode is supported for `quantile_reg` (sklearn) and `boost_tree` (lightgbm, xgboost, catboost).

Tool families added since this section was first written, all taught in
[Chapter 44](44-mcp-for-modelers.md): the five read-only readers in
`readers.py` (`tidy_model`, `glance_model`, `augment_model`,
`multi_predict_model`, `forecast_table_model`), `plan_resamples`
(`planning.py`), `run_nested_tuning` (`tuning.py`), `run_formula_search`
(`search.py`), and the `optimize`, `causal`, `lineage` and `signals`
modules.

A live client on this tree reports 110 tools, 13 resources (the twelve above
plus the `ui://` app resource) and 10 prompts from `list_tools()`,
`list_resources()` and `list_prompts()`.

**Worked example** -- driving the standard load -> profile -> fit -> evaluate
chain through a real in-process `fastmcp.Client`, the same class a real MCP
host (Claude Desktop, Claude Code) uses, exercising the actual protocol
dispatch layer rather than calling the Python functions directly:

```python
import asyncio, re
import numpy as np, pandas as pd
from fastmcp import Client
from py_mcp.server import mcp

np.random.seed(4)
n = 60
dates = pd.date_range("2024-01-01", periods=n, freq="D")
csv_data = pd.DataFrame({
    "date": dates.strftime("%Y-%m-%d"),
    "sales": (100 + np.cumsum(np.random.normal(0.4, 3, n))).round(2),
    "price": (9.99 + np.random.normal(0, 0.3, n)).round(2),
}).to_csv(index=False)

def _extract_id(text, prefix):
    return re.search(rf"`({re.escape(prefix)}_[a-zA-Z0-9_]+)`", text).group(1)

def _show(text):
    # ids carry a random suffix and a timestamp, so mask them to keep the output stable
    print(re.sub(r"`(linear_reg_sklearn|demo_sales)_[a-zA-Z0-9_]+`", r"`\1_<id>`", text))

async def main():
    async with Client(mcp) as client:
        load = await client.call_tool("load_dataset", {"csv_data": csv_data, "name": "demo_sales"})
        dataset_id = _extract_id(load.content[0].text, "demo_sales")

        fit = await client.call_tool("build_and_fit_workflow", {
            "dataset_id": dataset_id, "formula": "sales ~ price", "model_type": "linear_reg",
            "engine": "sklearn",
            "recipe_steps": [{"step": "step_lag", "columns": ["sales"], "params": {"lags": [1, 7]}}],
            "test_prop": 0.2, "date_column": "date",
        })
        _show(fit.content[0].text)
        model_id = _extract_id(fit.content[0].text, "linear_reg")

        ev = await client.call_tool("evaluate_model", {"model_id": model_id, "dataset_id": dataset_id})
        _show(ev.content[0].text)

asyncio.run(main())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">### Model Fitted Successfully

**model_id**: `linear_reg_sklearn_&lt;id&gt;`
**Model**: linear_reg / sklearn
**Formula**: `sales ~ price`
**Train rows**: 48 | **Test rows**: 12
**Recipe steps**: step_lag

#### Test Metrics
| metric    | value   |
|:----------|:--------|
| rmse      | 2.5066  |
| mae       | 1.8155  |
| r_squared | -0.3865 |
### Evaluation Results
**Model**: `linear_reg_sklearn_&lt;id&gt;`
**Dataset**: `demo_sales_&lt;id&gt;`
**Rows**: 60 (60 used after alignment)

### Metrics

| metric    | value   |
|:----------|:--------|
| rmse      | 4.3880  |
| mae       | 2.8100  |
| r_squared | 0.8033  |</div>

**Pitfall 1 (OBSERVED, real defect, the most consequential finding in this
section).** `build_and_fit_workflow`'s own **held-out test split** reports
`r_squared = -0.3865` (a bad out-of-sample fit on this small,
noisy synthetic series). The very next tool call, `evaluate_model(model_id,
dataset_id)` re-using the **same** `dataset_id` the model was trained from,
reports `r_squared = 0.8033` -- because `evaluate_model` scores against
whatever dataset its `dataset_id` argument points to, with no restriction to
a held-out slice; here that means scoring on all 60 rows, 48 of which the
model was fit on. Nothing in either tool's output flags that these two
numbers answer different questions (genuine OOS vs. mostly-in-sample). An
agent -- or a human skimming tool output -- could easily quote the rosier
0.80 as "the model's accuracy" without realizing it is not a held-out number.
When using `evaluate_model` to check real generalization, pass a `dataset_id`
that points to an independently loaded, unseen dataset instead of the one
used for fitting.

**Pitfall 2 (OBSERVED, minor drift).** The `models://catalog` MCP resource's
own registered description string still says *"Full catalog of all 40
py-tidymodels model types"*; reading the resource live and counting its JSON
payload gives **77** entries across 17 categories. A minor, user-visible piece
of documentation drift inside the running server itself, confirmed by
execution rather than docstring-reading.

**Pitfall 3 (OBSERVED).** Recipe step names in `recipe_steps=[{"step": ...}]`
must be the full `step_*` method name (`"step_lag"`), not the bare word
(`"lag"`) -- passing the latter raises a clear `MCPToolError: Unknown recipe
step 'lag'. No method with that name exists on the Recipe class`, which is
good error design (matches the tool's own docstring example, which already
shows the correct `"step_lag"` form), but is an easy first-attempt mistake
worth flagging explicitly since an LLM agent free-associating from the
underlying `py_recipes` step names (`.step_lag(...)`) might drop the prefix.

## py_skills_ai

**What problem this solves.** `py_skills_ai` is the in-repo home for a fit-and-forecast workflow, a recipe-and-tune workflow, a vintage point-in-time skill, and an MCP-host skill. It is part of py-tidymodels. It is not the external repository in [Chapter 90](90-pytidymodels-skills-standalone.md).

**Key public functions**, all importable from `py_skills_ai`:

- `list_items()` returns the skills, workflows, hooks and eval cases.
- `load_skill(name)` reads `vintage_pit_safety` or `mcp_host_usage`.
- `run_workflow(name, **kwargs)` runs `fit_forecast` or `recipe_tune`. A refused case raises `ValueError` before any fit.
- `run_hook(name, event)` runs `pit_leak` or `host_guard`.
- `run_evals()` runs the eight committed cases.

`python -m py_skills_ai.evals` exits 0 when every case passes. The runner stays in process and does not import `py_signals`.
