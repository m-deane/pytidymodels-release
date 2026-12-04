# py_optimize architecture review, December 2026

Reviewed on `3ae628157` (origin/main, PR #606) and on this branch. The contract is the composition table in `py_optimize/__init__.py`: a refused combination raises `ValueError` and names the argument to change. The search never refits the stored model.

`optimize.py` is 1,659 lines. It still holds both entry points, the path linear program, and the shared warning text. It stays one file. The defects below were wrong answers or refusals that named the wrong argument. Each one has a regression in `tests/test_optimize/test_review_2026_12.py`. That file fails on origin/main (11 failed) and passes here (11 passed).

## Findings

| id | severity | file:line | evidence | status |
| --- | --- | --- | --- | --- |
| F1 | high | `py_optimize/space.py:163` | Bounds `(1.2, 3.8, "integer")` decoded a search value of 1.2 to the integer 1, which sits below 1.2. `int()` truncated after clipping to the float bounds. On this branch `decode_vector` returns 2. | fixed |
| F2 | high | `py_optimize/space.py:176` | `(0.2, 0.8, "integer")` parsed. The interval contains no integer. Parse now raises `ValueError` and names `n`. | fixed |
| F3 | high | `py_optimize/grammar.py:210` | `OptSpec.fit` routed a shared constraint before `new_data`, so a horizon frame was dropped and `optimize_shared` ran. The composition table says that pair is refused. `fit()` now raises and names `new_data`. | fixed |
| F4 | high | `py_optimize/optimize.py:1007` | `optimize_path(..., method="milp")` on a straight-line `linear_reg` returned `method="linprog"`. `optimize_inputs` already refuses that pair (`method='milp' does not apply`, chapter 58). The path call now raises and names `method`. | fixed |
| F5 | medium | `py_optimize/optimize.py:1502` | `optimize_path(..., method="linprog")` with an integer lever raised "it needs a linear_reg fit ... affine", which was the wrong cause. The error now says the lever is integer and that `method='linprog'` needs continuous bounds. A one-value lever gets the same single-value note the scalar solver already uses. | fixed |
| F6 | medium | `py_optimize/optimize.py:1230` and `:1538` | A curved `linear_reg` path (`y ~ x + I(x**2)`) fell through to differential evolution with only the missing-signs warning. The scalar search adds `_NOT_AFFINE` in that case. The path search now adds the same warning, and `method='linprog'` raises with "not affine". | fixed |
| F7 | medium | `py_optimize/constraints.py:36` | A ramp dict passed to `optimize_inputs` raised "each constraint must be a callable ... or a dict {'coef': ...}". The design note says `parse_constraints` rejects a ramp because it has no `coef`. The message now names `optimize_path` and `new_data`. | fixed |
| F8 | low | `py_optimize/signs.py:33` | `expected_signs=["x"]` raised `TypeError`. The composition table says refusals are `ValueError`. It is a `ValueError` now, and it still names `expected_signs`. | fixed |
| F9 | medium | `py_optimize/search.py:36` | `seed=True` is an `int` in Python, so the old check accepted it and searched with seed 1. `n_starts=1.5` was truncated with `int()` to 1. `require_count` and `require_seed` reject both. Whole values such as `8` and `8.0` still pass. `OptSpec.set_engine` uses the same two functions. | fixed |
| F10 | medium | `py_optimize/desirability.py:482` | `optimize_desirability(..., new_data=..., method="not_a_solver")` said the method must be one of `auto`, `differential_evolution`, `linprog`, `milp`. The public function already refuses `linprog` and `milp` before the horizon helper runs. The horizon message now allows only `auto` and `differential_evolution`. | fixed |

F1 also shows up on a fitted call: a baseline `x=1.2` with bounds `(1.2, 3.8, "integer")` was stored as `baseline_inputs["x"]=1`. It is stored as 2 or 3. `linear_exact.py:204` and `solvers/tree_milp.py:119` round with the same `snap_integer`, so an exact solve returns an integer inside the bounds.

## Public API

Exported from `py_optimize/__init__.py`. The export list is the same seven names.

- `optimize_inputs`: one baseline row on a stored fit. A nested fit stacks groups unless `group=` picks one.
- `optimize_path`: one horizon frame (`new_data`). A nested fit needs `group=`. Raw-path series need `scorer="forecast"` or `roll_forward=True`.
- `optimize_desirability`: weighted geometric mean of one Derringer ramp per response. `new_data=` makes it a horizon search. `group=` is required when any fit is nested.
- `optimize_shared`: one nested fit, one shared linear budget, one baseline row.
- `opt_spec` / `OptSpec`: frozen builder. `fit()` calls one of the four functions above and does not refit the model.
- `OptimizeResult`: `tidy`, `glance`, `augment`, `path_table`, `to_dict`. `path_table` reads a horizon. `augment` marks one `.best` row per group on a stack, and one row on a shared budget.

`list_engines` and `surface_kind` live in `py_optimize/engines.py`. They stay out of `__all__`. `parse_decision_vars`, `expand_path_vars`, `encode_path` and `decode_path` live in `py_optimize/space.py` and stay out of `__all__` too. Tests lock that.

## What WS3 must update

No function signature changed. The textbook has to describe these behaviour changes. `docs/api/optimisation.rst` and `docs/user_guide/optimisation.rst` belong to WS3. This review leaves them alone.

1. An integer lever must contain at least one integer. `(0.2, 0.8, "integer")` raises. A value inside the float bounds is snapped to an integer that is still inside them. `(1.2, 3.8, "integer")` can return 2 or 3, and cannot return 1.
2. `opt_spec(..., new_data=...).add_constraint(..., shared=True).fit()` raises. Drop `new_data` or drop the shared constraint. Desirability plus a shared constraint still raises the older message, which names `add_constraint(..., shared=True)`.
3. `optimize_path(..., method="milp")` raises. The horizon exact solver is continuous. Use `method="linprog"` or `method="auto"`. Chapter 58's scalar sentence (`method='milp' does not apply` when the lever is continuous) now has a path twin.
4. `optimize_path(..., method="linprog")` on an integer, categorical, or single-value lever names that lever.
5. A curved `linear_reg` path with `method="auto"` warns with the same "not affine" sentence the scalar search uses, then runs differential evolution.
6. A `ramp` or `cumulative` constraint on `optimize_inputs` or `optimize_shared` names `optimize_path` and `new_data`.
7. `expected_signs` must be a dict. A list raises `ValueError`. The old exception was `TypeError`.
8. `seed=True` raises. `n_starts` and `max_evals` must be whole numbers `>= 1`. `1.5` raises. `8.0` is accepted.
9. On a horizon, `optimize_desirability` accepts `method="auto"` or `method="differential_evolution"`.

## Deferred recommendations

Ranked. Left for a later change. The existing suite is the check if someone picks one up.

1. Split `optimize.py` into the scalar entry, the path entry, and the path linear program. Effort: a few files, mostly moves. Risk: medium. The missing "not affine" warning on the path (F6) is what you get when two copies of the same decision drift. Move code only while `tests/test_optimize` stays green. Leave the search algorithm alone in that change.
2. One dispatch table for solvers. `engines.list_engines` names them, `_search` (`optimize.py:527`) and `_optimize_path_one` (`optimize.py:1112`) branch on the name, and `solvers/` holds four backends while `linear_exact.py` and `tree_milp` sit beside that package. `_exact_method_ok` is copied in `optimize.py:786` and `nested.py:274`. `_horizon_frame` is copied in `optimize.py:1044` and `desirability.py:672`. Effort: one registry module. Risk: medium, because `method="auto"` has a different fallback on a scalar row, a path, a shared budget, and a desirability composite.
3. An integer horizon program. Effort: large. Risk: high. An integer path warns (F5) and uses differential evolution. Scalar `milp` already has per-variable integrality in `linear_exact.py:169`. A path version also has to carry ramp and cumulative rows. Wait until a chapter needs an exact integer plan.
4. Put `baseline_inputs` on `to_dict`. Effort: small. Risk: low for readers, high for the locked key set. `tests/test_optimize/test_result_tidy.py` and `test_path_table.py` assert the exact keys. `tidy()` already reads `baseline_inputs`. Change the payload together with the dashboard and the MCP renderer, which are outside this review.
5. `OptSpec.set_engine` replaces `seed`, `max_evals` and `n_starts` when a later call omits them (`grammar.py:196`). Effort: small. Risk: low. Callers in the tests set the engine once. Document the replacement. Leave it until a caller needs the previous seed to survive a second `set_engine`.
6. The `except Exception` around slope probes and `linprog` (for example `optimize.py:1527` and `linear_exact.py:193`). Effort: one site is small, the set is not. Risk: medium. A narrower handler can turn today's fallback into a crash. The fallback is how "not affine" and "predict failed" are told apart. Leave it.

What I did extract: `require_count` and `require_seed` in `search.py`, and `snap_integer` in `space.py`. Scalar, path, shared, desirability, and `set_engine` share the budget checks. The three rounders share the integer snap.

## Module boundaries, as they stand

`grammar.py` only routes. `optimize.py` runs one row and one path. `nested.py` runs the shared budget. `desirability.py` builds the composite and, on a horizon, repeats a slice of the path scorer. `result.py` is the broom object (`tidy`, `glance`, `augment`, `path_table`, `to_dict`). `space.py` parses bounds. `constraints.py` parses rows and path constraints. `signs.py` is the expected-sign shortcut and the sign table. `predict.py` is the one-row and horizon score. `linear_exact.py` is the scalar LP and MILP. `solvers/` is SLSQP, trust-constr, Optuna, CMA-ES, and the tree MILP. `engines.py` is the name table. Dispatch stays in the entry points.

`py_mcp/tools/optimize.py` is unchanged. The public signatures are the same, so the wrapper stays where it is. It already turns a `ValueError` into `MCPToolError`. A horizon call with `method="milp"` now takes that path. The tool docstring still lists `milp` next to the scalar engines without saying the horizon call rejects it. That docstring is outside this review's file list.

## Out of scope

- `docs/api/optimisation.rst`, `docs/user_guide/optimisation.rst`, and the textbook chapters. WS3 owns them. The list above is the input.
- The React dashboard's optimize route, which calls `to_dict()`.
- The MCP docstring note in the previous section.
