# Nested cross-validation for py-tidymodels2: design spec (gaps 1, 2, 4, 5)

Status: design only. Nothing here is implemented. The gap numbers follow the ranked list in
`_md/nestedtune_gap_review.md` §5.

R references point into tidymodels/nestedtune at commit `5fd72843e1f3e27e12d05cfc5cb106f44c8ab08d`
(paths are relative to the package root, for example `R/nested-resamples.R:126`). nestedtune is a
development release (0.0.0.9000), so its contract may still change. The R code is a reference for
behaviour, not something to translate line by line.

## 0. Why build this, and the order

Nested CV can already be written by hand in py: build an outer rset, build an inner rset on each
outer `training(split)`, then call a `tune_*` function, `select_best`, `finalize_workflow`
(`py_tune/tune.py:2042`) and `last_fit` (`py_tune/last_fit.py:143`). That loop runs with all 7 py
tuners, including outer `time_series_cv` x inner `time_series_cv`. What it lacks is:

- a design object that keeps inner indices in terms of the parent data;
- checks that the inner split never touches the outer assessment rows;
- a per-fold record of what was selected, whether the fold completed, and which seed it used;
- an outer estimate reported as mean and standard error.

The four gaps depend on each other: 1 → 2 → 4, and 5 needs all three. A PR should land them in
that order. Gap 5 should not start until 1, 2 and 4 have shipped and been used.

Naming. Both py_rsample (`time_series_nested_cv`, `py_rsample/time_series_cv.py:312`) and the
dashboard ("Nested Time Series CV") already use "nested" to mean *per-group* CV. The new API
therefore uses the prefix `nested_` only for outer x inner designs. Docstrings must state that
`time_series_nested_cv` is per-group single-level CV and not nested CV. Renaming the existing
function is out of scope.

---

## Gap 1. Nested design object with inner-index remap, leak validation and TS pairings

### Proposed API

```python
# py_rsample/nested.py  (new module; exported from py_rsample/__init__.py)

@dataclass(frozen=True)
class NestedResamples:
    data: pd.DataFrame                 # the parent frame; every index below points into it
    outer: Any                         # the outer rset (TimeSeriesCV, SlidingResamples, VFoldCV, ...)
    inner: List[Any]                   # one inner rset per outer split, with indices remapped onto `data`
    outer_ids: List[str]               # split ids of the outer splits, in order
    inside_spec: Dict[str, Any]        # constructor name + kwargs used to build every inner rset

    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[Tuple[RSplit, Any]]: ...   # yields (outer_split, inner_rset)
    def inner_for(self, outer_id: str) -> Any: ...
    def describe(self) -> pd.DataFrame: ...   # one row per (outer_id, inner_id): n_analysis, n_assess, date ranges
    def audit(self, date_column: str | None = None) -> ResampleAudit: ...  # runs the checks below, never raises


def nested_resamples(
    data: pd.DataFrame,
    outside: Callable[..., Any] | Any,     # an rset already built on `data`, or a constructor
    inside: Callable[..., Any],            # constructor called on each outer analysis frame
    *,
    outside_args: dict | None = None,
    inside_args: dict | None = None,
    validate: Literal["raise", "warn", "off"] = "raise",
    date_column: str | None = None,        # needed for the TS ordering check
) -> NestedResamples: ...
```

Usage:

```python
nr = nested_resamples(
    df,
    outside=time_series_cv, outside_args=dict(date_column="date", initial=120, assess=20, slice_limit=3),
    inside=time_series_cv,  inside_args=dict(date_column="date", initial=80, assess=10, slice_limit=4),
    date_column="date",
)
```

### Behaviour

1. **Build.** If `outside` is a callable, call it on `data`. If it is an rset, check that every split's
   `.data` is `data` (same object, or `equals` with the same index). Otherwise raise: an outer design
   built on another frame cannot be remapped.
2. **Inner per outer split.** Call `inside(training(outer_split), **inside_args)` on the analysis
   frame. The analysis frame is reset to `0..n-1` positions, as it is today.
3. **Remap.** For each inner `Split`, replace `in_id` and `out_id` with
   `outer.in_id[inner.in_id]` and `outer.in_id[inner.out_id]`, and set `.data = data`. This puts every
   inner index in parent-row coordinates (`Split` fields: `py_rsample/split.py:38-41`). The tuners
   must then see inner frames identical to the hand-built ones. The test plan checks this.
4. **Validation** (`validate="raise"` by default). Each check names every offending
   `(outer_id, inner_id)` and raises `NestedDesignError(ValueError)`.
   - *Outer overlap:* `in_id ∩ out_id` must be empty for every outer split. Reuse the intersection in
     `py_rsample/audit.py:165-169`.
   - *Inner containment:* every inner index (both `in_id` and `out_id`) must be in the outer `in_id`.
     An inner row inside the outer assessment set is a leak.
   - *Inner overlap:* `in_id ∩ out_id` must be empty for every inner split.
   - *Duplicate rows:* if `data.index` has duplicate labels, refuse. Positional remap is unambiguous,
     but users join back on labels.
   - *Ids:* outer ids must be unique, and inner ids must be unique within each outer split. Today
     `audit_resamples` returns no finding for two splits that share an id.
   - *Index shape:* in_id/out_id must be 1-D integer arrays, NaN-free and within `[0, len(data))`.
     Empty assessment sets are refused.
   - *TS ordering* (when `date_column` is given and either level is a TS design): for every split,
     `max(date[in_id]) < min(date[out_id])`. A `lag>0` design passes, because py `lag` is a forward
     gap and does not create overlap (`time_series_cv.py:131-165`).
   - *Size floor:* every inner rset needs at least 2 splits. Racing needs more (gap 2).
5. **Supported pairings.** The outer level accepts `time_series_cv`, `sliding_window`,
   `sliding_index`, `sliding_period` (`py_rsample/sliding.py:92,155,213`) and `vfold_cv`; the inner
   level accepts the same set. Pairing a TS outer with a `vfold_cv` inner is allowed but emits a
   `UserWarning`: random inner folds on a time-ordered analysis set leak future rows into inner
   training. R refuses bootstraps/loo/apparent designs. Those refusals do not port, because py
   cannot build those designs. If py later adds them, the refusal belongs here.

### Owning package and file

- `py_rsample/nested.py` (new), exported from `py_rsample/__init__.py`.
- The checks are private helpers in the same module. `audit_resamples` (`py_rsample/audit.py:102`)
  gains no new behaviour; `NestedResamples.audit()` reuses it for the outer level.
- No dependency on py_tune. py_rsample stays Layer 3.

### R reference

- `nested_resamples()`: `R/nested-resamples.R:126`; inner built per outer split by
  `inner_resamples_from_split()`: `:256`; index remap: `:385-387`.
- Validation entry point `check_nested()`: `R/checks.R:310`; inner ids `check_inner_ids()`: `:670`;
  outer splits `check_outer_splits()`: `:910`; inner overlap `check_inner_overlap()`: `:1176`;
  outer overlap `check_outer_overlap()`: `:1223`; index shape `check_split_indices()`: `:1335`;
  the `rolling_origin(lag>0)` refusal `lag_hint()`: `:1097` (not ported; see above).

### Test plan (`tests/test_rsample/test_nested_resamples.py`)

All tests use real frames: a synthetic daily series with 240 rows and a vfold frame with 150 rows.

1. Remap equivalence: for every (outer, inner) pair, `data.iloc[inner.in_id]` equals the
   hand-built `training(outer).iloc[hand_inner.in_id]`. Covers TS x TS, sliding_window x TS and
   vfold x vfold.
2. Containment: every inner index is in the outer `in_id` and none is in the outer `out_id`. Tested
   as a property over all three pairings.
3. Each refusal fires and names the offender. Inputs are built by mutating a valid design:
   duplicate outer ids, inner `out_id` moved into the outer assessment rows, an inner overlap, a NaN
   index, an empty assessment set, an outer rset built on another frame, and duplicate index labels.
4. `validate="warn"` turns each refusal into one `UserWarning`; `"off"` is silent.
5. TS ordering passes with `lag=3` and fails when an assessment date precedes a training date.
6. TS outer with a vfold inner emits the warning; vfold x vfold does not.
7. `describe()` gives one row per inner split, with the parent-row count arithmetic.
8. Architecture test: `py_rsample.nested` imports nothing from py_tune, py_workflows or py_workflowsets.

### The case against

The hand loop already runs, including TS x TS. Several nestedtune refusal rules guard designs py
cannot build (bootstraps, loo, apparent, lagged `rolling_origin` overlap), so the porting value is
smaller than the R line count suggests. Holding a remapped copy of every inner rset costs memory on
long series: O(outer folds x inner folds x n) integer arrays. The R contract is pre-release and may
move. If gap 2 is never built, the object helps only users who already write the loop. For them, a
`check_nested(outer, inners)` function alone would give most of the safety for a fraction of the API.

---

## Gap 2. Nested tuner API over all 7 py tuners

### Proposed API

One driver plus thin named wrappers. The wrappers keep each tuner's own keyword arguments, so the
seven signatures are not merged into one.

```python
# py_tune/nested.py  (new module; exported from py_tune/__init__.py)

TUNERS = {"grid", "random", "bayes", "race_anova", "race_win_loss", "sim_anneal", "genetic"}

def nested_tune(
    workflow,
    resamples: NestedResamples,
    *,
    tuner: str = "grid",
    tuner_args: dict | None = None,        # passed through to the tuner unchanged (grid=, param_info=, iter/control, initial=, ...)
    metrics=None,
    select: SelectionRule | None = None,   # default SelectionRule("best", metric=<first metric>)
    seed: int | None = None,               # master seed; per-fold seeds derived from it (see below)
    n_jobs: int | None = None,             # outer-fold parallelism (loky); inner tuner gets n_jobs=1 unless inner_n_jobs given
    inner_n_jobs: int | None = None,
    on_fold_error: Literal["record", "raise"] = "record",
    verbose: bool = False,
) -> NestedTuneResults: ...

def nested_tune_grid(workflow, resamples, *, grid=None, param_info=None, **kw) -> NestedTuneResults
def nested_tune_random(workflow, resamples, *, param_info=None, size=20, **kw) -> NestedTuneResults
def nested_tune_bayes(workflow, resamples, *, param_info, control=None, **kw) -> NestedTuneResults
def nested_tune_race_anova(workflow, resamples, *, grid=None, param_info=None, control=None, **kw) -> NestedTuneResults
def nested_tune_race_win_loss(workflow, resamples, *, grid=None, param_info=None, control=None, **kw) -> NestedTuneResults
def nested_tune_sim_anneal(workflow, resamples, *, param_info, initial=None, control=None, **kw) -> NestedTuneResults
def nested_tune_genetic(workflow, resamples, *, param_info, control=None, **kw) -> NestedTuneResults
def nested_fit_resamples(workflow, resamples, *, metrics=None, seed=None, n_jobs=None) -> NestedTuneResults  # untuned workflow; outer only
```

```python
@dataclass(frozen=True)
class SelectionRule:
    rule: Literal["best", "one_std_err"] = "best"
    metric: str | None = None
    maximize: bool | None = None           # None = infer, as select_best does today
    order_by: Sequence[str] | None = None  # one_std_err only: columns that define "simpler"
    descending: Sequence[bool] | None = None
```

`pct_loss` and per-candidate desirability are left out of v1 (gap 9). `SelectionRule` is
serialisable (`asdict`), so a future `nested_final_fit` can replay it.

### Behaviour per outer fold k

1. **Entry checks, run once before any fit.** `resamples` must be a `NestedResamples`, with
   validation already passed. The workflow must have at least one `tune()` placeholder;
   `nested_fit_resamples` requires none. For the race tuners, every inner rset must have more splits
   than `control.burn_in`. If one does not, raise `ValueError` naming the short folds and the
   minimum. The check runs up front so it cannot surface as fold k's failure halfway through a run.
   If the single-level racers change their behaviour for this case, the nested check follows the
   same choice.
2. **Seeds.** `np.random.SeedSequence(seed).spawn(len(resamples))` gives each fold two child seeds:
   `tuning_seed` (passed as `seed=` to bayes/random/sim_anneal/genetic, ignored by grid and the race
   tuners) and `outer_fit_seed` (used around the final `last_fit`). Both are recorded. The caller's
   global `np.random` state is saved and restored. With `seed=None`, nothing is seeded and the
   seeds are recorded as `None`.
3. **Tune** on `inner_k` with `tuner(workflow, inner_k, metrics=..., n_jobs=inner_n_jobs, **tuner_args)`.
4. **Select** with `select` on the fold's `TuneResults`. This uses `select_best` (`tune.py:622`) or
   `select_by_one_std_err` (`tune.py:658`) with the rule's ordering.
5. **Finalize and refit:** `finalize_workflow(workflow, params)`, then
   `last_fit(final_wf, outer_split_k, metrics=...)`.
6. **Record:** outer metrics, outer predictions, selected params, the fold's `TuneResults`, notes,
   `completed`, both seeds and elapsed time. With `on_fold_error="record"`, an exception at steps
   3-5 marks the fold `completed=False` and stores the message. The run continues and warns once at
   the end with the count of failed folds.
7. **Parallelism.** Outer folds are the parallel unit, through `parallel_map`
   (`py_workflows/parallel_utils.py:295`) with `n_jobs`. Inner tuning defaults to `n_jobs=1`, so the
   two levels do not oversubscribe each other. Results are re-sorted into outer fold order.

### Owning package and file

- `py_tune/nested.py` (new). It depends on `py_rsample.nested`, which respects the layer direction.
- `SelectionRule` goes in `py_tune/selection.py` (new). It is a small value object that both the
  nested driver and, later, `nested_final_fit` use.
- No changes to the seven existing tuner signatures.

### R reference

- Grid entry point `nested_tune_grid()`: `R/nested-tune-grid.R:234`; the shared outer loop
  `nested_loop()`: `:337`; per-fold work `nested_fold_fit()`: `:417`; the fold seed and RNG
  restore: `set_fold_seed()` `:989`, `restore_rng()` `:1003`; failed-fold record `failed_fold()`
  `:879`, `warn_failed_folds()` `:967`.
- Racing: `R/nested-tune-race.R:111,184`, shared `nested_tune_race()` `:261`; burn-in entry check
  `check_race_burn_in()`: `R/checks.R:2866`.
- Bayes: `R/nested-tune-bayes.R:92`. Simulated annealing: `R/nested-tune-sim-anneal.R:95`.
- Tuner abstraction: `R/tuner.R:17-46` (constructors), `run_tuner()` `:222`, `new_procedure()` `:324`.
- Selection rule: `selection_rule()`: `R/selection-rule.R:82`.
- R has no random or genetic tuner; the py wrappers for those two have no R counterpart.

### Test plan (`tests/test_tune/test_nested_tune.py`; slow cases marked `@pytest.mark.slow`)

Data: synthetic `y = 2*x1 - x2 + noise` with 160 rows, `linear_reg(penalty=tune(), mixture=tune())`
on sklearn, and a 3 x 6 design (6 inner folds so the racers run).

1. Equivalence with the hand loop: for each of the 7 tuners, the outer per-fold rmse from
   `nested_tune_*` equals the hand-written loop with the same seeds (`atol=1e-10`). Fast for grid,
   slow for the other six.
2. TS x TS: outer `time_series_cv(initial=120, assess=20, slice_limit=3)` x inner
   `time_series_cv(initial=60, assess=10, slice_limit=4)` runs and records 3 completed folds.
3. Seeds: two runs with `seed=7` are identical; `seed=8` differs for random/bayes/sim_anneal/genetic.
   `np.random.get_state()` is unchanged after the call.
4. Racing with 3 inner folds and `burn_in=3` raises `ValueError` before any fit. The test uses a
   counter on a wrapped engine to show that no fit ran.
5. Failed fold: a design whose second outer analysis set is too short for the inner spec gives
   `completed=[True, False, True]` and one warning. `on_fold_error="raise"` propagates the error.
6. `SelectionRule("one_std_err", order_by=["penalty"], descending=[True])` selects the expected
   row on a fixed grid.
7. `nested_fit_resamples` on an untuned workflow equals `fit_resamples` on the outer rset.
8. `n_jobs=2` gives results identical to `n_jobs=1` (slow).

### The case against

The building blocks already compose in about a dozen lines of user code, so this adds safety and
bookkeeping, not capability. Seven wrappers have to track seven tuner signatures that are still
moving: `sim_anneal`'s `initial` is a dict in py and a count in R, and `tune_grid` takes no seed.
Every future tuner change then has to be made twice. Compute is outer x inner x candidates; a
library entry point makes that cost easy to trigger without noticing. Outer-level parallelism
interacts with the existing OOM guard and with tuners that parallelise internally, which is a new
class of resource bug. If the main need is an honest number, gap 3 (score the MCP winner on the
holdout) plus a documented recipe in the textbook may be enough.

---

## Gap 4. Nested results record and readers

### Proposed API

```python
# py_tune/nested.py

@dataclass(frozen=True)
class NestedFoldRecord:
    outer_id: str
    completed: bool
    selected: dict[str, Any]          # params the rule picked ({} if failed)
    outer_metrics: pd.DataFrame       # metric/value for this fold's last_fit
    outer_predictions: pd.DataFrame
    inner: TuneResults | None
    notes: pd.DataFrame               # stage, message
    tuning_seed: int | None
    outer_fit_seed: int | None
    elapsed_s: float

@dataclass(frozen=True)
class NestedTuneResults:
    folds: tuple[NestedFoldRecord, ...]
    resamples: NestedResamples
    workflow: Any
    procedure: dict                   # tuner name, tuner_args, SelectionRule, metrics names, seed

    def collect_metrics(self, summarize: bool = True, weights: Mapping[str, float] | None = None) -> pd.DataFrame
    def collect_selections(self) -> pd.DataFrame
    def collect_inner_metrics(self) -> pd.DataFrame
    def collect_predictions(self) -> pd.DataFrame
    def collect_notes(self) -> pd.DataFrame
    def agreement(self) -> pd.DataFrame
```

Reader contracts. All use the yardstick column names `metric` and `value`.

| reader | returns |
|---|---|
| `collect_metrics(summarize=True)` | one row per `metric`: `metric`, `mean`, `n`, `std_err`, `std`. `std_err = std / sqrt(n)` over completed folds. With `weights`, `mean` is the weighted mean and `std_err` uses effective n. `summarize=False`: one row per (`outer_id`, `metric`) with `value` |
| `collect_selections()` | one row per completed fold: `outer_id`, then one column per tuned parameter, then the selected candidate's inner mean for the selection metric |
| `collect_inner_metrics()` | concatenation of each fold's `TuneResults.collect_metrics()` with `outer_id` first. Candidate labels are prefixed with `outer_id`, because a label means something only within its own fold |
| `collect_predictions()` | concatenation of outer predictions with `outer_id`. Each TS row appears once, so no averaging is needed. For vfold, each row is also held out exactly once. `summarize=` is not offered in v1 |
| `collect_notes()` | `outer_id`, `stage` (`inner_tune` / `select` / `outer_fit`), `message`, for every fold including failed ones |
| `agreement()` | one row per distinct selected parameter combination: the parameter columns, `n` (folds), `prop` = n / completed folds, sorted by `n` descending, ties in first-seen fold order. A parameter a fold did not select is NaN and counts as its own value. A tuned parameter named `n` or `prop` raises |

Every reader warns once when some folds did not complete, and raises when none did.

### Owning package and file

`py_tune/nested.py`, next to the driver. `agreement` does its own counting with
`DataFrame.value_counts(dropna=False, sort=False)`; the feature-frequency code in
`py_recipes/steps/ts_stability_selection.py:373` has the same shape, but importing it would make
py_tune depend on py_recipes internals. `collect_metrics` returns `std_err`, the same as R. Note the
difference in the docstring: `WorkflowSetResults.collect_metrics(summarize=True)`
(`py_workflowsets/workflow_set_results.py:70`) reports `std`.

### R reference

- Record constructor `new_nested_results()`: `R/nested-results.R:8`; fold weights `fold_weights()`:
  `:98`; `collect_metrics.nested_results()`: `:804`; `weighted_std_err()`: `:1007`.
- `collect_selections.nested_results()`: `R/nested-results-collect.R:76`;
  `collect_inner_metrics.nested_results()`: `:106`; `collect_notes.nested_results()`: `:133`;
  `collect_predictions.nested_results()`: `:261`.
- `agreement.nested_results()`: `R/nested-results-agreement.R:58` (counting and the `n`/`prop`
  name-collision refusal at `:66-76`, stable sort at `:98-99`).
- Set-level summary, for later: `collect_metrics.nested_results_set()`: `R/nested-results-set.R:59`.

### Test plan (in `tests/test_tune/test_nested_tune.py`, reusing gap 2 fixtures)

1. `collect_metrics()`: `mean` and `std_err` equal `np.mean` and `np.std(ddof=1)/sqrt(n)` of
   `summarize=False`. `n` counts completed folds only.
2. Weighted `collect_metrics(weights={...})` matches a hand weighted mean. Unknown fold ids raise.
3. `collect_selections()` has one row per completed fold, and its params equal each fold's
   `inner.select_best(...)`.
4. `agreement()` on a hand-built record whose selections are `[{a:1}, {a:1}, {a:2}]` gives
   `n=[2,1]` and `prop=[2/3,1/3]`. A selection set with a missing parameter counts NaN as its own
   value. A parameter named `n` raises.
5. `collect_inner_metrics()` candidate labels from two folds never collide.
6. With one failed fold, every reader warns once; with all folds failed, every reader raises.
7. `collect_notes()` includes the failed fold's error message.
8. Records are frozen: assignment raises.

### The case against

It is useless without gap 2. Until then, `pd.concat` over per-fold `TuneResults` gives most of it.
With 3-5 outer folds, a standard error is very noisy, and printing it as a headline figure invites
over-reading. `agreement` on continuous parameters, such as a random or bayes `penalty`, will almost
always show every fold distinct, which is correct but uninformative. Binning would be the user's
job. Most of the work is in the contract (failed folds, label scoping, weights), and every decision
there becomes a compatibility promise.

---

## Gap 5. Per-group (panel) nested tuning

### Proposed API

```python
# py_workflowsets/workflow_set.py  (method on WorkflowSet), plus a function for one workflow

def nested_tune_per_group(
    workflow,
    data: pd.DataFrame,
    group_col: str,
    *,
    outside: Callable, outside_args: dict,
    inside: Callable, inside_args: dict,
    tuner: str = "grid", tuner_args: dict | None = None,
    metrics=None, select: SelectionRule | None = None,
    seed: int | None = None,
    per_group_prep: bool = True,
    min_group_size: int = 30,
    n_jobs: int | None = None,             # parallel over groups; outer/inner run sequentially inside a group
    on_group_error: Literal["record", "raise"] = "record",
) -> NestedTuneGroupResults: ...

@dataclass(frozen=True)
class NestedTuneGroupResults:
    by_group: Mapping[str, NestedTuneResults]   # one gap-4 record per group
    skipped: Mapping[str, str]                  # group -> reason (too short, design build failed)

    def collect_metrics(self, summarize: bool = True) -> pd.DataFrame   # adds a leading `group` column
    def collect_selections(self) -> pd.DataFrame
    def agreement(self, by_group: bool = True) -> pd.DataFrame
```

`WorkflowSet.nested_tune_per_group(...)` maps this over the set's workflows. It returns the same
shape with a `wflow_id` column, the same way `fit_nested_resamples` (`workflow_set.py:2591`) wraps
per-group CV today.

### Behaviour

1. Split `data` by `group_col`. For each group, build
   `nested_resamples(group_df, outside, inside, ...)` (gap 1) on that group's rows only. No pooled
   design: a fold never mixes series.
2. Groups with fewer than `min_group_size` rows, or whose design cannot produce at least 2 outer
   and 2 inner splits, are **skipped** and listed in `skipped` with the reason. There is no pooled
   fallback. This matches the policy of `fit_nested` (`allow_pooled_fallback=False`): another
   group's rows must never reach this group's tuning.
3. Within a group, run `nested_tune` (gap 2). Recipes are prepped on each inner analysis set, which
   already happens inside the tuners, so `per_group_prep` only controls whether a supervised recipe
   step may see other groups at all. Default `True` (it may not).
4. Seeds: the master `SeedSequence(seed)` spawns one child per group in sorted group order, and each
   child spawns per-fold seeds as in gap 2. Results therefore do not depend on `n_jobs`.
5. Compute guard: before running, compute `groups x outer x inner x candidates` and warn above a
   threshold (default 50,000 fits). Apply the existing large-group worker cap
   (`cap_workers_for_large_groups`, `py_workflows/parallel_utils.py`).

### Owning package and file

- `py_workflowsets/nested_tune.py` (new) for the function and results class, and a thin method on
  `WorkflowSet` in `py_workflowsets/workflow_set.py`.
- py_tune stays group-agnostic. Today `grep -nE "group_col|group_by|per_group|fit_nested" py_tune/*.py`
  returns nothing, and the design keeps it that way: grouping is orchestration and belongs in Layer 8.

### R reference

nestedtune has no per-series (panel) tuning. Its "group" handling refers to rsample's grouped
resampling designs as the outer or inner level, which is a different idea (for example the
`group_bootstraps()` refusal in `R/nested-resamples.R:27`). The nearest R structures to reuse are:

- the per-workflow results set `collect_metrics.nested_results_set()`: `R/nested-results-set.R:59`,
  which is the shape model for stacking one record per group;
- `nested_workflow_map` (`R/nested-workflow-map.R`), which shows how to drive many units through one
  design while sharing seeds.

The py precedent is `WorkflowSet.fit_nested_resamples` (`py_workflowsets/workflow_set.py:2591`):
per-group fit and score, untuned.

### Test plan (`tests/test_workflowsets/test_nested_tune_per_group.py`; mostly slow)

Data: 3 synthetic daily series of 200 rows each with different slopes, plus 1 series of 25 rows.

1. Each group's record equals `nested_tune` run on that group's rows alone with the derived seed.
2. The 25-row group appears in `skipped` with a reason, and no fit runs on it.
3. No leakage: wrap the engine to record the `group` values in every training frame. Each fit sees
   exactly one group.
4. `n_jobs=1` and `n_jobs=2` give identical results.
5. `collect_metrics()` has a leading `group` column, one row per (group, metric) when summarised.
6. `agreement(by_group=False)` pools selections across groups, and its `n` equals the total number
   of completed folds across all groups.
7. The compute warning fires above the threshold and not below it.
8. `WorkflowSet.nested_tune_per_group` on two workflows adds `wflow_id` and matches two
   single-workflow calls.

### The case against

It needs gaps 1, 2 and 4 first, plus a layer on top. Fit count is groups x outer x inner x
candidates. A 100-series panel with a 3 x 5 design and a 20-point grid is 30,000 fits per workflow.
Many real panels have series too short for two nested TS levels. Under the skip policy they would
be silently absent from the result, unless the user reads `skipped`. Per-group tuning on short
series also tends to select noise. A common honest alternative is to tune once on the pooled panel
with a group-aware outer design, then fit per group. That needs only gaps 1 and 2. The simplest
workaround, a loop over `df[df[g] == k]` calling `nested_tune`, is about five lines once gap 2
exists. That may be all most users need, and it argues for documenting the loop rather than
shipping this API.

---

## Out of scope for this spec

`nested_workflow_map` (gap 6), `nested_final_fit` and `extract_procedure` (gap 7), `pct_loss` and
desirability selection (gap 9), MCP and dashboard surfaces, `compute_metrics` / `augment` /
`collect_extracts`, and plotting. The `procedure` dict in gap 4 and the serialisable
`SelectionRule` are there so that gap 7 can be added later without changing the record.
