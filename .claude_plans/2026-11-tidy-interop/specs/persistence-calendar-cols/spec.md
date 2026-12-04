# Spec: persistence-calendar-cols
Status: DRAFT (autopilot, sign-off deferred to merge review)

## Problem Statement
Review gap N1. `VintageCV(future_predictors="persistence")` fills every column that strict mode blanks with the last non-null training value. That includes deterministic calendar columns. With a fold whose training ends 2023-01-31 and a test window of Feb 1-3, a `month` column is persisted as 1 where the true month is 2 (verified on main: all six test rows show `month=1.0`). The docs do not warn. No argument exists that names columns known at forecast time: strict mode blanks all columns outside the key, as-of and outcome columns (`vintage_split.py`, `_point_in_time_test_predictors`), and `_persistence_values` copies the training tail.

## Design (smallest correct fix) and justification
Add `known_columns` (str or list of str, default `None`) to `VintageSplit`, `VintageCV` and `vintage_cv()`. For test keys with no revision published by the vintage date, these columns are excluded from the blanked set, so persistence and callable fills never see them, and they take the key's final (realized) revision value. Keys with a published revision keep their point-in-time values.
- Why an explicit argument, not auto-detection: the library cannot tell `month` (deterministic) from `x` (a measurement) by name or values; date-derivation heuristics would misfire on lagged or rolling columns and silently change results. An explicit list is auditable.
- Why final revision: calendar values are identical across revisions; for planned/scenario inputs the final revision is the realized plan, matching how the outcome is overlaid.
- Applies to `unavailable`, `persistence`, callables. `first_release` already keeps first releases for all columns, so it is unchanged.
- Validation: names must be columns of `data` and not the date, as-of, outcome or `group_by` columns; a callable returning a known column raises `ValueError`.
- Default behaviour: UNCHANGED. Evidence the default is not simply wrong: strict mode (the default policy) correctly blanks everything; persistence is opt-in and is a documented naive baseline. A docstring WARNING is added instead (VintageCV, VintageCV.__init__, vintage_cv, VintageSplit).

## Scope (in)
`py_backtest/vintage_split.py` (field, `validate_known_columns`, blanking, callable output check, docstrings), `py_backtest/vintage_cv.py` (arg, attribute, forwarding, docstrings), `tests/test_backtest/test_persistence_calendar.py`.

## Scope (out)
Auto-detection of calendar columns; warning at runtime when a persisted column looks calendar-like; `first_release` semantics; `promotion_gate`-style docs elsewhere; `fit_backtests*` signatures (they take a built `VintageCV`); notebooks/textbook (see Open Questions).

## Acceptance Criteria
Scripts: `.claude/specs/persistence-calendar-cols/ac/acN_*.py` (exit 0 = pass), run with `bash run_all.sh` under `PYTHONPATH=<code root>`.
| AC | Kind | Statement |
|----|------|-----------|
| 1 | falsifying | split, persistence + `known_columns=['month']`: every test month equals `date.month`; `x` still persisted |
| 2 | falsifying | split, `unavailable` + known month: month true, other predictors NaN |
| 3 | falsifying | `VintageCV` and `vintage_cv` folds: month true in every fold, incl. Jan-ending train / Feb test; str normalised to list |
| 4 | falsifying | panel with `group_by`: month true; each group's `x` persisted from its own training tail |
| 5 | falsifying | known column keeps the published value for published keys, final revision for unpublished (oracle from raw frame) |
| 6 | falsifying | invalid names/types raise `ValueError`; callable returning a known column raises |
| 7 | falsifying | docstrings name `known_columns` and warn about calendar persistence |
| 8 | PRESERVATION | with no new argument: persistence still persists month/x/plan, strict still blanks, `known_columns` is empty |

## Falsification log (unchanged origin/main 6337d94b, PYTHONPATH worktree)
AC1-AC5: exit 1, `TypeError: ... unexpected keyword argument 'known_columns'` (the capability is absent). AC6: exit 1 (TypeError instead of ValueError). AC7: exit 1 (`VintageCV docstring lacks known_columns`). AC8: exit 0 (preservation). The bug itself was shown directly on main: `persistence` without the argument returns `month=1.0` for Jan 29 through Feb 3 rows (Feb is month 2).
Branch: AC1-AC8 all exit 0.

## Open Questions
- Gdist notebooks (`gdistlib.py:295`, `chapter_sources_asof.py:493,715`) use `future_predictors="persistence"` without `known_columns`. The default is unchanged, so their printed output cannot change; no notebook or chapter edit made. Whether to opt those notebooks into `known_columns` is a separate content decision.
- Should a runtime warning fire when persistence fills a column whose training values are a clean function of the date? Deferred (heuristic risk).
