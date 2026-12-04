# Plan: One name each for the date and group column arguments

Spec: `.claude/specs/unify-date-group-args/spec.md` (APPROVED 2026-11-09)

## Global Constraints

- Done means AC1-AC5 in `ac/` exit 0 (from the repo root, `PYTHONPATH=.claude/specs/unify-date-group-args/ac python3 -B <script>`), and the four regression gates in the spec pass, with no failure beyond `main`'s baseline.
- Alias rule everywhere: old name works, one `DeprecationWarning` naming the new parameter (stacklevel pointing at the caller), both names → `TypeError`. Follow the existing `VintageCV` `date_col` pattern (`py_backtest/vintage_cv.py:179-193`); put the shared logic in one private helper in `py_backtest/vintage_utils.py` rather than copying it nine times.
- Attributes (`cv.date_col`, `cv.group_by`, `results.date_col`) do not change.
- Label-valued `group=` (py_optimize, `get_group_results`) does not change.
- Results must be identical under old and new names.
- Out of scope, carried from the spec: py_recipes, py_signals, py_rsample, py_workflows, MCP/dashboard API field names, removing old names.
- Never use `git stash`, `checkout` or `reset` while another agent is running.

## Tasks

### Task 1: Library signatures (py_backtest, py_workflowsets)
Interfaces:
- Consumes: the AC1 list (`ac1_canonical_params.py` prints every offender)
- Produces: canonical `group_col` / `date_column` parameters with deprecated aliases on all 13 callables listed in the spec; `vintage_cv()` accepts `date_column`
Notes:
- `vintage_cv()` takes `date_col` positionally today. Make `date_column` the positional slot and accept `date_col` by keyword only, so positional callers keep working.
- Update the internal callers in these packages (AC5 lists them), including docstring examples.

### Task 2: Callers outside the library
Interfaces:
- Consumes: Task 1
- Produces: `py_mcp`, `react-dashboard/backend` and `notebooks/gdist` builders moved to the new names; affected notebooks rebuilt with `python3 notebooks/gdist/build_notebooks.py`, and re-executed only if their stored output changes.

### Task 3: Docs
Interfaces:
- Consumes: Task 1
- Produces: textbook chapters 07, 28, 37 and 93 (canonical `textbook/textbook/chapters/` and `textbook-site/docs/chapters/` byte-identical), Sphinx `docs/api/{backtest,workflowsets}.rst`, `docs/user_guide/backtesting.rst` and their `textbook/textbook/sphinx/` copies, CHANGELOG entry.

### Task 4: Tests
Interfaces:
- Consumes: Tasks 1-3
- Produces: `tests/test_backtest/test_canonical_arg_names.py` with pytest versions of AC1-AC4 and a both-names `TypeError` test per function; existing tests left on the old names (they now cover the aliases).

Order: 1, then 2 and 3 in parallel, then 4. Ship after `backtest-signals-adapter` or independently; the two specs touch different files except `CHANGELOG.md`.
