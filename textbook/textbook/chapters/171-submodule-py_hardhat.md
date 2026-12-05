# Chapter 159: py_hardhat

## Learning Objectives

- Explain the learn-once, replay-identically contract between `mold()` and `forge()`
- Enumerate the public API of `py_hardhat` with `inspect`
- Read a `Blueprint` (roles, factor levels, column order, dtypes) and know what `TSBlueprint` adds
- Predict how `forge()` behaves on an unseen category, a missing column and an outcome-free frame
- Use the formula guard (`UnsafeFormulaError`, `allow_unsafe_formulas`, `validate_formula`) correctly
- Use SQL ingestion and content-hashed dataset snapshots

`py_hardhat` turns a formula plus a training frame into a model-ready design matrix, records every decision in an immutable `Blueprint`, and replays that blueprint on new data. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md).

## Purpose and layer

`py_hardhat` is **Layer 1**. It imports only from `py_core` (for the freeze helpers) and nothing from the layers above it. `py_parsnip` calls `mold()` inside `ModelSpec.fit()` and `forge()` inside `ModelFit.predict()` for every standard-path engine. Raw-path time-series engines (those with `fit_raw`) bypass both, which is why `TSBlueprint` exists with date and order metadata. Recipes do not call `mold()`: a `Recipe` transforms the frame itself, and the model then molds the baked frame.

The invariant everything else leans on: whatever `mold()` learned at training time (column order, dummy levels, dtypes) is replayed by `forge()` at prediction time, even when the new frame has different rows, extra columns or a different column order.

## Public API tour

```python
import inspect, dataclasses, py_hardhat as h

print("__all__ (", len(h.__all__), "names ):")
for name in h.__all__:
    obj = getattr(h, name)
    kind = "class" if inspect.isclass(obj) else "function"
    try:
        sig = str(inspect.signature(obj)) if kind == "function" else ""
    except (TypeError, ValueError):
        sig = ""
    print(f"  {kind:9s}{name}{sig[:95]}")

print("\nBlueprint fields:    ", [f.name for f in dataclasses.fields(h.Blueprint)])
print("TSBlueprint adds:    ", [f.name for f in dataclasses.fields(h.TSBlueprint) if f.name not in {g.name for g in dataclasses.fields(h.Blueprint)}])
print("MoldedData fields:   ", [f.name for f in dataclasses.fields(h.MoldedData)])
print("SnapshotInfo fields: ", [f.name for f in dataclasses.fields(h.SnapshotInfo)])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">__all__ ( 13 names ):
  class    Blueprint
  class    TSBlueprint
  class    MoldedData
  function mold(formula: str, data: pandas.core.frame.DataFrame, intercept: bool = True, indicators: str = 'tr
  function forge(new_data: pandas.core.frame.DataFrame, blueprint: py_hardhat.blueprint.Blueprint, outcomes: bo
  class    UnsafeFormulaError
  function allow_unsafe_formulas() -&gt; 'Iterator[None]'
  function check_formula_expressions(formula: 'str', data_columns: 'Iterable[Any]') -&gt; 'None'
  function read_sql(query: str, connection_or_path: Union[str, Any, NoneType] = None, engine: str = 'duckdb') -&gt; p
  class    SnapshotInfo
  function snapshot_dataset(data: pandas.core.frame.DataFrame, name: str, snapshot_dir: str = '.snapshots') -&gt; py_hardhat.
  function load_snapshot(name: str, version: str = 'latest', snapshot_dir: str = '.snapshots') -&gt; pandas.core.frame.Dat
  function list_snapshots(name: str, snapshot_dir: str = '.snapshots') -&gt; pandas.core.frame.DataFrame

Blueprint fields:     ['formula', 'roles', 'factor_levels', 'column_order', 'ptypes', 'intercept', 'indicators', 'model_spec', 'outcome_spec']
TSBlueprint adds:     ['date_col', 'frequency', 'order', 'seasonal_order', 'training_end_date', 'training_length']
MoldedData fields:    ['outcomes', 'predictors', 'blueprint', 'extras']
SnapshotInfo fields:  ['name', 'version', 'content_hash', 'timestamp', 'n_rows', 'n_cols', 'columns', 'parquet_path', 'sidecar_path']</div>

Two further, non-exported helpers live in `py_hardhat.formula_safety`: `validate_formula(formula, allowed_columns)` (raises) and `check_formula(formula, allowed_columns)` (returns a list of `FormulaFinding`). They are covered below.


```mermaid
flowchart LR
    F["formula + training data"] --> M["mold()"]
    M --> MD["MoldedData: predictors, outcomes, extras"]
    M --> B["Blueprint: formula, levels, column order"]
    N["new_data"] --> FG["forge(new_data, blueprint)"]
    B --> FG
    FG --> P["predictors rebuilt in training layout"]
```

## mold: the training half

`mold(formula, data, intercept=True, indicators="traditional")` returns a `MoldedData` with `.predictors` (the design matrix), `.outcomes`, `.blueprint` and `.extras`. The example uses the refinery margins file shipped in the repository (1,920 rows, ten countries).

```python
import pandas as pd
from py_hardhat import mold

df = pd.read_csv("_md/__data/refinery_margins.csv")
print("rows, columns:", df.shape, "| countries:", df["country"].nunique())

molded = mold("brent_cracking_nw_europe ~ brent + dubai + country", df)
print("predictor columns:", len(molded.predictors.columns))
print(list(molded.predictors.columns))
print("outcome columns:", list(molded.outcomes.columns))
print("extras:", molded.extras)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">rows, columns: (1920, 20) | countries: 10
predictor columns: 12
['Intercept', 'brent', 'dubai', 'country[T.Denmark]', 'country[T.Germany]', 'country[T.Italy]', 'country[T.Netherlands]', 'country[T.Norway]', 'country[T.Romania]', 'country[T.Russian Federation]', 'country[T.Turkey]', 'country[T.United Kingdom]']
outcome columns: ['brent_cracking_nw_europe']
extras: {}</div>

Nine of the ten countries became dummy columns (`country[T.<level>]`); the first level alphabetically, Algeria, is the reference level and is absorbed in the intercept.

`intercept=False` drops the `Intercept` column, and `indicators="none"` skips one-hot encoding, which is what tree-based engines want:

```python
no_int = mold("brent_cracking_nw_europe ~ brent", df, intercept=False)
print("intercept=False ->", list(no_int.predictors.columns))

trees = mold("brent_cracking_nw_europe ~ brent + country", df, indicators="none")
print("indicators='none' ->", list(trees.predictors.columns))
print("country is now integer codes:", trees.predictors["country"].head(4).tolist(),
      "for", df["country"].head(4).tolist())
print("distinct codes:", trees.predictors["country"].nunique(), "| level order kept in blueprint:",
      trees.blueprint.factor_levels["country"][:3], "...")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">intercept=False -&gt; ['brent']
indicators='none' -&gt; ['Intercept', 'brent', 'country']
country is now integer codes: [1, 2, 3, 4] for ['Algeria', 'Denmark', 'Germany', 'Italy']
distinct codes: 10 | level order kept in blueprint: ('Algeria', 'Denmark', 'Germany') ...</div>

Observed here: the integer codes run 1 to 10 (they do not start at 0), and the level order is stored in the blueprint, not rediscovered at predict time.

## The Blueprint

The blueprint is a frozen dataclass. Reading it is the quickest way to see exactly what `forge()` will enforce.

```python
bp = molded.blueprint
print("formula:      ", bp.formula)
print("roles:        ", {k: v[:3] + (("...",) if len(v) > 3 else ()) for k, v in bp.roles.items()})
print("factor_levels:", {k: v[:3] + ("...",) for k, v in bp.factor_levels.items()})
print("column_order: ", bp.column_order[:4], "...")
print("ptypes sample:", dict(list(bp.ptypes.items())[:4]))
print("intercept / indicators:", bp.intercept, "/", bp.indicators)

try:
    bp.formula = "y ~ x"
except Exception as e:
    print("\nassignment blocked:", type(e).__name__, "-", e)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">formula:       brent_cracking_nw_europe ~ brent + dubai + country
roles:         {'outcome': ('brent_cracking_nw_europe',), 'predictor': ('Intercept', 'brent', 'dubai', '...')}
factor_levels: {'country': ('Algeria', 'Denmark', 'Germany', '...')}
column_order:  ('Intercept', 'brent', 'dubai', 'country[T.Denmark]') ...
ptypes sample: {'date': 'object', 'country': 'object', 'refinery_kbd': 'float64', 'brent': 'float64'}
intercept / indicators: True / traditional

assignment blocked: FrozenInstanceError - cannot assign to field 'formula'</div>

`TSBlueprint` extends it with `date_col`, `frequency`, `order`, `seasonal_order`, `training_end_date` and `training_length`. No library module constructs one outside the tests (a text search of the non-test sources for `TSBlueprint(` found none), so I build one the way its docstring does. Passing a list for `order` is frozen to a tuple:

```python
import pandas as pd
from py_hardhat import TSBlueprint

ts_bp = TSBlueprint(
    formula="sales ~ date",
    roles={"outcome": ("sales",), "predictor": (), "time_index": ("date",)},
    factor_levels={},
    column_order=(),
    ptypes={"sales": "float64", "date": "datetime64[ns]"},
    date_col="date", frequency="M",
    order=[1, 1, 1], seasonal_order=[1, 1, 1, 12],
    training_end_date=pd.Timestamp("2024-12-31"), training_length=120,
)
print("order:", ts_bp.order, type(ts_bp.order).__name__)
print("hashable:", isinstance(hash(ts_bp), int))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">order: (1, 1, 1) tuple
hashable: True</div>

## forge: the prediction half

Argument order is `forge(new_data, blueprint)`, the reverse of `mold(formula, data)`. Passing `outcomes=True` also returns the outcome column when it is present.

```python
from py_hardhat import forge

new = df.iloc[[0, 1, 2]].sample(frac=1, random_state=1)   # different row order
f = forge(new, molded.blueprint, outcomes=True)
print("forged columns equal training columns:", list(f.predictors.columns) == list(molded.predictors.columns))
print("outcomes:\n", f.outcomes)

# extra columns in new_data are ignored; the design matrix is rebuilt from the blueprint
print("extra columns in new_data:", len(new.columns), "-> design columns:", f.predictors.shape[1])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">forged columns equal training columns: True
outcomes:
    brent_cracking_nw_europe
0                      3.12
2                      3.12
1                      3.12
extra columns in new_data: 20 -&gt; design columns: 12</div>

Two failure modes matter. A category the blueprint has not seen raises, and a missing base column raises with the list of columns it did find.

```python
unseen = new.copy()
unseen["country"] = "Atlantis"
try:
    forge(unseen, molded.blueprint)
except ValueError as e:
    # the message goes on to list expected levels as a set, whose print order varies
    print("unseen level ->", str(e).split(" Expected levels")[0])

try:
    forge(new.drop(columns="brent"), molded.blueprint)
except ValueError as e:
    print("missing column ->", str(e)[:70], "...")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">unseen level -&gt; New factor levels found in 'country': {'Atlantis'}.
missing column -&gt; Required base columns missing from new_data: {'brent'}. Available colu ...</div>

**Contrast worth knowing.** `forge()` raises on an unseen level. `Recipe.step_dummy()` does not: its default one-hot encoder uses `handle_unknown="ignore"`, emits an all-zero dummy row and a `UserWarning`. Which one you get depends on whether the workflow molds a raw formula or bakes a recipe first.

## The formula guard

formulaic evaluates every term that is not a plain column name (`I(...)`, `log(x)`, `{...}`) as Python. `mold()` therefore runs `check_formula_expressions()` before anything is evaluated. Columns, constants, arithmetic, formulaic transforms and numpy maths pass; any other call, attribute access or subscript raises `UnsafeFormulaError` (a `ValueError`).

```python
import pandas as pd
from py_hardhat import mold, allow_unsafe_formulas, UnsafeFormulaError
from py_hardhat.formula_safety import validate_formula, check_formula

data = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x1": [1.0, 2.0, 3.0, 5.0]})

try:
    mold('y ~ I(print("side effect") or x1)', data)
except UnsafeFormulaError as e:
    print("refused:", str(e).split(". ")[0])
print("is a ValueError:", issubclass(UnsafeFormulaError, ValueError))
print("allowed:", list(mold("y ~ I(x1**2) + log(x1) + np.sqrt(x1)", data).predictors.columns))

try:
    mold("y ~ x1.shift(1)", data)
except UnsafeFormulaError as e:
    print("column method:", str(e).split(". ")[0])
with allow_unsafe_formulas():
    print("opted out:", list(mold("y ~ x1.shift(1)", data).predictors.columns))

# the stricter guard for formulas that come from outside: no I() at all, known columns only
try:
    validate_formula("y ~ I(x1**2)", allowed_columns=["y", "x1"])
except ValueError as e:
    print("validate_formula:", str(e)[:58], "...")
findings = check_formula("y ~ x1 + nope", allowed_columns=["y", "x1"])
print("check_formula returns", type(findings).__name__, "of", [type(f).__name__ for f in findings])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">refused: Formula term `I(print('side effect') or x1)` is not allowed: call to `print` is not permitted
is a ValueError: True
allowed: ['Intercept', 'I(x1 ** 2)', 'log(x1)', 'np.sqrt(x1)']
column method: Formula term `x1.shift(1)` is not allowed: call to `x1.shift` is not permitted
opted out: ['Intercept', 'x1.shift(1)']
validate_formula: Formula uses I() at (1, 4), which causes formulaic to eval ...
check_formula returns list of ['FormulaFinding']</div>

`allow_unsafe_formulas()` is a context variable. Other threads and `n_jobs` worker processes do not see it, so fit with `n_jobs=1` inside it.

## SQL ingestion and dataset snapshots

`read_sql(query, connection_or_path=None, engine="duckdb")` returns a plain DataFrame ready for `mold()`. DuckDB is an optional extra (`pip install "py-tidymodels[sql]"`) and is **not installed** in the environment that built this page, so the default engine would raise `ImportError`; the SQLAlchemy engine works with any DBAPI connection, shown here with an in-memory SQLite database.

```python
import pandas as pd
from sqlalchemy import create_engine
from py_hardhat import read_sql, mold

eng = create_engine("sqlite://")
df.head(40)[["date", "country", "brent", "brent_cracking_nw_europe"]].to_sql("margins", eng, index=False)
sql_df = read_sql("SELECT country, brent, brent_cracking_nw_europe FROM margins WHERE country = 'Algeria'",
                  eng, engine="sqlalchemy")
print(sql_df.shape, "->", list(mold("brent_cracking_nw_europe ~ brent", sql_df).predictors.columns))

try:
    read_sql("SELECT 1")
except ImportError as e:
    print("default duckdb engine here:", type(e).__name__)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">(4, 3) -&gt; ['Intercept', 'brent']
default duckdb engine here: ImportError</div>

`snapshot_dataset()` writes a parquet file and a sidecar under `snapshot_dir` and returns a `SnapshotInfo` whose `version` ends with the first 12 hex characters of the content hash. This is an audit record of exactly what data a fit saw; it plays no part in resampling.

```python
import tempfile
from py_hardhat import snapshot_dataset, load_snapshot, list_snapshots

snap_dir = tempfile.mkdtemp()
base = df.head(5)[["date", "brent", "brent_cracking_nw_europe"]]
info1 = snapshot_dataset(base, name="margins", snapshot_dir=snap_dir)
changed = base.copy(); changed.loc[0, "brent"] = 999.0
info2 = snapshot_dataset(changed, name="margins", snapshot_dir=snap_dir)
snaps = list_snapshots("margins", snapshot_dir=snap_dir)
print(snaps.assign(hash12=snaps["content_hash"].str[:12])[["name", "hash12", "n_rows", "n_cols"]])
print("version ends with hash prefix:", all(v.endswith(h[:12]) for v, h in zip(snaps["version"], snaps["content_hash"])))
print("latest brent[0]:", load_snapshot("margins", snapshot_dir=snap_dir).loc[0, "brent"],
      "| first version brent[0]:", load_snapshot("margins", version=info1.version, snapshot_dir=snap_dir).loc[0, "brent"])
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">      name        hash12  n_rows  n_cols
0  margins  c99a8227e80e       5       3
1  margins  abda6bdee3db       5       3
version ends with hash prefix: True
latest brent[0]: 999.0 | first version brent[0]: 63.57</div>

`list_snapshots(name, snapshot_dir=...)` takes the dataset **name** first. Passing a directory path positionally is read as a name that does not exist.

## Gotchas (verified here)

| Wrong | Right |
|---|---|
| `forge(blueprint, new_data)` | `forge(new_data, blueprint)`: new data first |
| `mold(data, formula)` | `mold(formula, data)`: formula first (the opposite of `ModelSpec.fit(data, formula)`) |
| Expecting `forge()` to zero-fill an unseen level | It raises `ValueError`; only `step_dummy` ignores unknown levels |
| `x1.shift(1)` inside a formula | Raises `UnsafeFormulaError`; use `step_lag` in a recipe, or `allow_unsafe_formulas()` for a formula you wrote |
| `list_snapshots(snap_dir)` | `list_snapshots("name", snapshot_dir=snap_dir)` |

## Dashboard

The dashboard never calls `mold()` itself; it reaches it through `ModelSpec.fit`. Where it does use `py_hardhat` directly is the formula guard. `POST /api/workflow/run` calls `_validate_workflow_formulas` (in `api/routes/workflow.py`), which runs `py_hardhat.formula_safety.validate_formula` against the dataset's columns and answers HTTP 400 on a refusal. `POST /api/formula/validate` (`api/routes/formula.py`) applies the same strict check, so a formula reported valid there is accepted by a run. `api/routes/backtest.py` validates the backtest formula the same way.

The page that sets up the roles a formula is built from is the Data page. The capture below shows its Column Role Assignment panel on `refinery_margins.csv`: target, date and group roles. The formula validation itself has no dedicated screenshot in the catalog.

![Data page, Column Role Assignment on refinery_margins: target refinery_kbd, date column, group column country (10 groups).](../images/dash/dash_data_refinery_loaded.png)

## When to use it, pros and cons

Reach for raw `mold()` / `forge()` when writing an engine, a test or a custom scorer. For preprocessing in analysis code, use a `Recipe` inside a `Workflow`, which sits above this layer.

| Pros | Cons |
|---|---|
| One contract for train and predict: same columns, same order | `forge()` fails hard on unseen levels; you must handle new categories upstream |
| Immutable, picklable blueprint | The formula guard refuses some harmless terms (`x1.shift(1)`) |
| Formula guard stops code execution through formula strings | DuckDB ingestion needs an optional extra |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 158: py_core](170-submodule-py_core.md), where the freeze helpers live
- [Chapter 160: py_parsnip](172-submodule-py_parsnip.md), the consumer of `mold` and `forge`
- [Chapter 163: py_workflows](175-submodule-py_workflows.md), which composes formula or recipe with a model
