# WS3 checkpoint: Part XI prescriptive optimisation textbook

Status: ready for review. Branch `textbook-refresh/ws3-part11-optimisation-textbook` off `3ae628157` (`origin/main`, PR #606). Local validation passed (snippet runner 136 fences, pytest 428 passed / 6 skipped, both MkDocs `--strict` builds, Sphinx `make html`).

## Plan

- Currency-check owned chapters by running their python fences in order and comparing stdout to the following text block.
- Fix the mismatches: chapter 58 (`tree_milp` on trees, the method list), chapter 99 (`add_constraint` annotation, `set_args` / `add_decision`), chapter 60 (pandas header spacing).
- Add chapters 106-111 for solvers, surface kind, result readers, grammar guards, MCP tools, and the entry-point cookbook.
- Extend the user guide and the prescriptive example. Refresh the API page so the composition section stays and the result readers are named.
- Regenerate figures from `textbook/scripts/generate_part11_optim_figures.py`.
- Copy changed chapters to `textbook-site/docs/chapters/` and the new user-guide mirror to both sphinx trees.

## Already taught (no new chapter)

- Forecast scoring and `roll_forward`: chapters 84 and 87. Sequential re-run of 84 matched every text block except one fence that imports `xgboost` (not installed in this environment). 87 matched.
- Shared budgets: chapter 84 (`optimize_shared`) and chapter 60.
- `path_table` on a horizon: chapters 50 and 60. Chapter 108 shows the reader shapes those chapters do not put in one place (scalar refusal, broom columns, one `.best` per group).
- Chapter 62 is a full refusals chapter. New failure modes (scalar-only engines, `slsqp` on a tree, `cma` on a category) go in 106 and 111.

## Out-of-scope findings

- `docs/reviews/2026-12-py-optimize-architecture-review.md` is not on `origin/main`. WS1 has not merged. Work is from `origin/main` at `3ae628157`.
- `textbook/textbook/quickstart/OPTIMISATION_QUICKSTART.md` does not exist. WS5 owns quickstarts. Chapters name that path in code formatting. A markdown link would fail `mkdocs build --strict` until the file exists.
- `textbook-site/docs/nav-exclusions.yml` excludes all of `sphinx/user_guide/`. A user-guide nav line on that site would fail `test_page_presence`. The Optimisation user-guide line is added only in `textbook/mkdocs.yml`. The mirror file is still copied under `textbook-site/docs/sphinx/user_guide/`.
- Chapters 88 and 89 sit in the Part XI nav and are not in this workstream's file list.
- `py_optimize/**` is WS1. No library edits.

## File list

Owned chapters 50, 56-62, 84, 87, 99 (edits only where the re-run disagreed, plus 50's forward pointer if the nav list is updated). New 106-111. Docs and sphinx mirrors. Figure script and new `ch106`-`ch111` PNGs. This checkpoint.
