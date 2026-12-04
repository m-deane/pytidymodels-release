# Spec: One metric-direction source for py_backtest, py_tune and py_workflowsets

Created: 2026-11-08
Status: APPROVED (2026-11-08, user-stated)
Class: Architectural (changes ranking behaviour in three packages; a new shared table becomes the contract in py_yardstick)
Source: `.claude/reviews/2026-11-08-tidy-interop-signals-backtest-optimize-sensitivity.md`, finding A2-01

## Problem Statement

Whether a higher metric value is better is decided in three places, and they disagree.

| Package | Where | Rule today |
|---|---|---|
| py_backtest | `backtest_results_grouped.py:189,201,254,276`, `identify_problem_groups`, `analyze_group_stability`; `backtest_results.py` `rank_results(maximize=False)`, `extract_best_workflow`, `detect_performance_degradation` | Lower is always better. `get_metric_direction` is never called. |
| py_workflowsets | `ranking.py:12-38` `_MINIMIZE_METRICS` + `_is_lower_better` | Registry first, then the minimise list; anything else is maximised. |
| py_tune | `racing.py:40` `_MAXIMIZE_METRICS`, `tune.py:54` aliases + `_resolve_maximize` | Registry first, then the maximise list; anything else is minimised. |
| py_yardstick | `directions.py` `_DIRECTIONS` | Registry only, empty by default. |

The consequences, checked at HEAD `e817f75a`:

- **py_backtest:** a workflow with `r_squared` -1.0 ranks above one with 0.9, per group and overall. `compare_groups` names the bad workflow as best, and `extract_best_workflow("r_squared")` returns the bad workflow (`ac/` fixtures).
- **py_workflowsets vs py_tune:** they disagree on 7 of 38 known names. `aic`, `bic`, `deviance`, `pinball`, `quantile_loss`, `rmsle` and any unregistered name are maximised by `WorkflowSet.rank_results` but minimised by py_tune. For the six named metrics, lower is better, so `WorkflowSet.rank_results` currently ranks them backwards.

## Scope (in)

- `py_yardstick/directions.py` gains:
  - a public `BUILTIN_METRIC_DIRECTIONS: Mapping[str, str]`, the union of the existing py_workflowsets and py_tune lists with each name's correct direction;
  - `resolve_metric_direction(name) -> "maximize" | "minimize"`. It checks the registry first, then a `.direction` attribute on the matching `py_yardstick.metrics` function (the existing py_tune step at `py_tune/racing.py:88-95`; e.g. `rank_ic.direction`, `weighted_interval_score.direction`), then the built-in table. An unknown name returns `"minimize"` and emits one `UserWarning` that names the metric and `register_metric_direction`.
  - `get_metric_direction` keeps its current contract: registry only, `None` when not registered.
- **py_backtest:** every method that orders, picks a best or worst, ranks groups, computes percentiles or flags degradation resolves direction through `resolve_metric_direction`. That covers `BacktestResultsGrouped.rank_results`, `compare_groups`, `identify_problem_groups`, `analyze_group_stability`, and `BacktestResults.rank_results`, `extract_best_workflow` and `detect_performance_degradation`.
- `BacktestResults.rank_results(maximize=...)` becomes `Optional[bool] = None`: `None` infers the direction, and an explicit bool overrides it. Grouped methods get the same `maximize: Optional[bool] = None` argument.
- **py_workflowsets** `_is_lower_better` and **py_tune** `_resolve_maximize` / `_is_maximize_metric` delegate to `resolve_metric_direction`. Their private tables are deleted. Each package's explicit `maximize=` arguments still override.
- `CHANGELOG.md` entry listing the behaviour changes below.

Behaviour changes, deliberate and listed in the changelog:

- `WorkflowSet.rank_results` now minimises `aic`, `bic`, `deviance`, `pinball`, `quantile_loss` and `rmsle`, and minimises unknown names with a warning.
- py_backtest now maximises `r_squared`, `rsq`, `accuracy`, `roc_auc` and other higher-is-better metrics when `maximize` is not passed.

## Scope (out)

- Other packages that order metrics: py_stacks, py_visualize, py_optimize desirability, py_story, the React dashboard. They are listed as a follow-up audit.
- New metrics, or renaming metric columns (`metric`/`value` stays).
- Changing `get_metric_direction`'s return contract.
- Composite or multi-metric ranking (`_weighted_rank`), beyond what follows from `_is_lower_better` delegating.
- A deprecation period for the changed defaults. The old behaviour was wrong for the affected names, so it is fixed outright and recorded in the changelog.

## Acceptance Criteria

Each criterion is decided by one script in `.claude/specs/unified-metric-direction/ac/`. Run with `python3 -B <script>`; exit 0 means pass. All four exit 1 at HEAD `e817f75a` (checked 2026-11-08; output in the falsification log below).

1. `ac1_resolve_direction.py`: `resolve_metric_direction` returns the right direction for 12 named metrics without warning (`r_squared`, `rsq`, `accuracy` and `roc_auc` maximise; `rmse`, `mae`, `aic`, `bic`, `deviance`, `rmsle`, `pinball` and `quantile_loss` minimise). An unknown name returns `"minimize"` and the warning names both the metric and `register_metric_direction`. A registered direction overrides.
2. `ac2_grouped_direction.py`: with `r_squared` of 0.9 for "good" and -1.0 / -0.5 for "bad":
   - per-group and overall `rank_results` put "good" first;
   - `compare_groups` names "good" best and "bad" worst in every group, and ranks group B (higher mean: 0.15 vs -0.05) first;
   - `identify_problem_groups` flags A and not B;
   - `analyze_group_stability` gives "good" mean rank 1.0.
3. `ac3_ungrouped_direction.py`:
   - `extract_best_workflow("r_squared")` and `rank_results("r_squared")` pick "good";
   - `rank_results(..., maximize=False)` still picks "bad";
   - `detect_performance_degradation("r_squared")` flags a fall from 0.9 to 0.3.
4. `ac4_repo_agreement.py`: for every name in `BUILTIN_METRIC_DIRECTIONS`, plus the six names that currently disagree and one unknown name, py_yardstick, py_workflowsets and py_tune give the same direction.

Regression gates. These pass today and must still pass, except for tests that assert the old wrong behaviour for the names listed under Behaviour changes. Such tests are updated, and each update is named in the PR:

- `python -m pytest tests/test_backtest tests/test_yardstick -m "not slow" -q`
- `python -m pytest tests/test_workflowsets tests/test_tune -m "not slow" -q`

### Falsification log (HEAD e817f75a)

```
ac1_resolve_direction.py    exit=1 :: ImportError: cannot import name 'resolve_metric_direction' from 'py_yardstick.directions'
ac2_grouped_direction.py    exit=1 :: AssertionError: (per-group rank 1 is 'bad' in groups A and B)
ac3_ungrouped_direction.py  exit=1 :: AssertionError: bad
ac4_repo_agreement.py       exit=1 :: ImportError: cannot import name 'BUILTIN_METRIC_DIRECTIONS' from 'py_yardstick.directions'
```

## Amendments

- 2026-11-08, after approval and before planning: resolution order now includes the metric-function `.direction` attribute between the registry and the built-in table. Without it, delegating py_tune to `resolve_metric_direction` would drop an existing resolution path. AC scripts are unchanged.
- 2026-11-08, during wave 2: AC2 had an arithmetic error. The fixture's group means are A = -0.05 and B = 0.15, so B is the best group and A the problem group. The backtest-direction agent found it. The script and this section now say B first and A as the problem group. The corrected AC2 still exits 1 on origin/main code (checked).

## Open Questions

1. **None of the six disagreeing names is in `_MINIMIZE_METRICS`** (`py_workflowsets/ranking.py:12`). Is that an omission, or does a test pin the current maximising behaviour on purpose? Check with `grep -rnE "aic|bic|deviance|pinball|quantile_loss|rmsle" tests/test_workflowsets` before deleting the table.
2. **Warning frequency.** An unknown metric warns on every call. In a long `tune_*` loop that could be noisy. Should it warn once per name per process?
3. **Gate runtime.** The fast gates for `test_tune` and `test_workflowsets` were not timed in this session. If they are slow, the PR can name a narrower `-k rank` subset.
