# SW7 textbook impact: py_skills_ai

The in-repo skills package grew from 2 skills, 2 hooks and 8 eval cases to 5 skills, 3 hooks and 20 eval cases. The two workflows are still `fit_forecast` and `recipe_tune`.

## What changed

Public names, read from the files on this branch:

- `list_items()` returns skills, workflows, hooks, then eval cases. A run on 3 Dec 2026 printed `Counter({'eval': 20, 'skill': 5, 'hook': 3, 'workflow': 2})`.
- `load_skill(name)` reads `vintage_pit_safety`, `mcp_host_usage`, `backtest_pit`, `story_safety`, or `interpret_shap_guard`. An unknown name raises `ValueError` and lists those five.
- `run_hook(name, event)` runs `pit_leak`, `host_guard`, or `prep_leak`. Each returns `allow` and `reason`.
- `run_workflow(name, **kwargs)` is unchanged: `fit_forecast` or `recipe_tune`.
- `run_evals()` ran 20 cases, 20 passed and 0 failed (`python -m py_skills_ai.evals`).
- `py_skills_ai.hooks.pit_leak.blank_after_as_of(frame, as_of, date_column="date", value_column="y")` builds a vintage with `py_backtest.create_vintage_data` and blanks every column except the observation date and `as_of_date` on rows published after `as_of`. On the 40-row daily frame used by the evals, with the cutoff at row 20, later rows had 0 non-null `x` values and 0 non-null `y` values.
- `py_skills_ai.hooks.pit_leak.check(event)` still refuses `{"split": "random", "dated": True}` with the reason `a random fold on a dated series uses the future as if it were the past`. It also refuses a `Predictor` role (any capitalisation) when `revision_date` is after `as_of`, a shuffled fold name (`vfold`, `kfold`, `shuffle`, `shuffled`, `boot`) on a dated series, a mixed timezone pair, an unparseable date, a `known_in_advance` entry that is the outcome, the date, or the as-of column, and a `data_vintage` after `observation_date`.
- `py_skills_ai.hooks.host_guard.check(event)` allows `{"tool": "list_models", "limit": 5}`. It refuses `password`, `api-key`, a key with trailing space, a live function, the value `lambda`, and `AskOmega` with no separator.
- `py_skills_ai.hooks.prep_leak.check(event)` refuses `prep="full"`, `prep_rows` greater than `train_rows`, a non-positive lag, and a normalize, center, or scale step whose columns include the outcome. The one-row near miss `prep_rows=161`, `train_rows=160` returned `prep rows include rows past the training slice`.

No public name was removed or renamed.

## Chapters, quickstarts and API pages that are now wrong or incomplete

`textbook/textbook/chapters/105-what-the-skills-can-do.md` still describes the old inventory. The README sentence it quotes ("two skills, two workflows and two hooks, plus eight eval cases") is no longer what `py_skills_ai/README.md` says. The printed counter is `Counter({'eval': 8, 'skill': 2, 'workflow': 2, 'hook': 2})`, and the printed eval line is `evals passed/failed: 8 0`. Both were re-run: the counter is now eval 20, skill 5, hook 3, workflow 2, and the eval line is `20 passed, 0 failed`. The paragraph that names only `vintage_pit_safety` and `mcp_host_usage`, the table cell that says the package cannot cover more than two narrow skills, and the summary line "2 skills, 2 workflows, 2 hooks, 8 evals" are the same gap. The random-fold hook print in that chapter is still the string above.

`textbook/textbook/chapters/37-submodule-deep-dives.md` (the `py_skills_ai` section) says `load_skill(name)` reads `vintage_pit_safety` or `mcp_host_usage`, `run_hook` runs `pit_leak` or `host_guard`, and `run_evals()` runs the eight committed cases. The runner still stays in process and still does not import `py_signals`.

`textbook/textbook/sphinx/api/skills_ai.md` opens with "two skills, `fit_forecast` and `recipe_tune`, and the `pit_leak` and `host_guard` hooks." That page is generated from the package. It will need a rebuild after this change. The hook list there is short by `prep_leak`, and the skill list is short by three names.

Chapters 90, 96 and 97 describe the standalone skills repository. They do not inventory this package, so this change does not make a sentence in them false. Chapter 90's template (When to use, Requires, Workflow, Example, Gotchas, Textbook, Related skills) is the standalone checker. The in-repo `SKILL.md` files are shorter and are not that template.

## New sections worth writing

**Vintage backtest, held-out story numbers, and the SHAP guard.** One section, probably next to the `py_skills_ai` block in chapter 37 or the inventory in chapter 105. It should say: build folds with `py_backtest.VintageCV` and leave `future_predictors` at `"unavailable"`; pass `outcome_col` so that column cannot sit in `known_in_advance`; call `ModelStory.generate_executive_summary` with the default `split="test"`; call `analyze_relationships` before `relationships_to_dataframe`; and expect `ModelFit.explain` to raise `NotImplementedError` on a raw-path fit and `ImportError` when shap is not installed.

The check that was run: a 30-row daily frame, `create_vintage_data(..., n_revisions=2, seed=1, noise_cols=["y"])`, then `VintageCV(..., initial=10, assess=5, outcome_col="y", known_in_advance=["y"])`. It raised `ValueError: known_in_advance must list predictor columns only; got 'y' (outcome column)`. A 20-row `linear_reg` fit of `y ~ x`, with shap not installed, then `fit.explain(df)`, raised `ImportError: SHAP package not installed. Install with: pip install shap>=0.43.0`. That pin is older than the `[interpret]` extra in `pyproject.toml` (`shap>=0.49.1`). The skill tells you the error says to install shap. It does not repeat the 0.43 pin.

Two titles to write later, after the optimisation and sensitivity APIs settle:

- Optimise a fitted model's inputs without refitting it (`opt_spec`, then `fit()` on the spec).
- Read a sensitivity score without treating a non-positive importance as a strong effect.

## Figures that would help

A three-row table, one hook per row, with one allowed event and one refused event. The refused `pit_leak` cell can keep the random-fold reason already printed in chapter 105. The allowed `host_guard` cell is `{"tool": "list_models", "limit": 5}`. The refused `prep_leak` cell is `prep_rows` one above `train_rows`. No new chart.
