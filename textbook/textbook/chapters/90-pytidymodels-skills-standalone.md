# Chapter 188: The py-tidymodels skills repository

You ask Claude Code to build a time series cross-validation for a 7-day forecast. It reaches for `time_series_cv(df, v=5)`, a call that does not exist, because the R function it learned from has a different signature. The `m-deane/pytidymodels-skills-standalone` repository exists to stop that. It is a set of Claude Code skills that carry the real call signatures of py-tidymodels, plus the machinery that checks each claim against the installed library.

If you use py-tidymodels, this chapter shows how to install the skills and what they will and will not do for you. If you maintain them, it shows what each directory is for and which commands gate a change. The chapter reads the repository as it sits in a clone at commit `fff94cf`, runs its static checks, and reports what they print.

> **Note:** This chapter is a snapshot of the repository at `fff94cf`. Its counts have grown since: at the time of writing the checks report 333 of 333 items covered, 2,361 calls with no unknown symbols, and 201 of 201 examples passing. Chapter 185 shows how to use the skills, with worked examples. Chapter 187 explains how they are built and verified, including the loop that rebuilt the library's notebooks from the skills alone.

## Learning Objectives

- State what the repository contains and how it relates to py-tidymodels and to the R skills at skills.tidymodels.org
- Say which directory serves which reader: users, developers, skill authors and evaluators
- Install the two plugins with the repository's own commands, and install the library at the commit in `PINNED_SHA`
- Read the anatomy of one skill: the template sections, the workflow steps and the `wrong usage → correct usage` gotchas
- Run the static checks and read their output, and know which checks need the library installed
- Explain the two kinds of eval, and read the efficacy table without overstating it

## What the repository is

The README opens with one sentence of scope: Claude Code skills for running py-tidymodels workflows end to end. py-tidymodels is the Python port of R's tidymodels, spread over 22 `py_*` packages. The skills teach an agent three things: the real call signatures, the three-DataFrame output contract, and the leakage rules (a sealed test set, per-group preprocessing, point-in-time data).

The deliverable is Markdown. `CLAUDE.md` in the repository says so directly: a `SKILL.md` file per skill, with references, runnable examples and evals, and no package to build. The Python under `scripts/` exists to check the skills against an installed copy of the library.

The repository follows the layout of skills.tidymodels.org, which ships skills for the R packages: a plugin marketplace with a `users` plugin and a `developers` plugin, one directory per skill. It is an independent project. It does not belong to tidymodels, and its skills are written against py-tidymodels 1.1.0.

There are 28 skills. The checker confirms the count, and the next block shows the command.

```bash
python3 scripts/check_skill_format.py
```

```text
28 skills listed, 28 on disk, 0 problems
```

That line says every skill directory is listed in `.claude-plugin/marketplace.json`, every listed skill exists, and each one passes the format rules. The rules appear below.

## The layout

The top of the tree is short. Five files sit at the root (`README.md`, `CLAUDE.md`, `CHANGELOG.md`, `PINNED_SHA`, `inventory.json`), then the plugin manifest, the two skill directories, a template folder, the scripts, the efficacy evals and the CI workflow.

![Directory layout of the skills repository with counts of skills, examples and references per directory](../images/ch90_repo_layout.png)

The counts in the figure come from globbing the clone. `users/` holds 24 skills with 88 example scripts and 41 reference files. `developers/` holds 4 skills with 5 examples and 4 references. Every skill carries an `evals/evals.json`, 28 files in all, with 84 evals between them.

The directories map to readers like this.

| Directory | Who it serves | What is in it |
|---|---|---|
| `users/` | People running models | 24 skills, from `core-workflow` to `forecast-signals` |
| `developers/` | People extending py-tidymodels | 4 skills: `add-parsnip-model`, `add-parsnip-engine`, `add-recipe-step`, `add-yardstick-metric` |
| `skill-development/` | People writing a skill | `SKILL-TEMPLATE.md`, the structure every skill follows |
| `scripts/` | Maintainers and CI | Nine files: the checks, the inventory builder and the efficacy runner |
| `evals/skills/` | Whoever asks whether the skills help | 22 task files, `scores.json` and a token-level score file |
| `.claude/` | The maintainers' own working record | Specs, reviews, checkpoints and prompts, and not part of the plugins |

The `users` plugin covers the whole stack. Its skills include `core-workflow`, `model-catalog`, `classification-workflows`, `recipes-feature-engineering`, `feature-selection`, `resampling`, `yardstick-metrics`, `hyperparameter-tuning` and `model-screening`. It goes on to `time-series-forecasting`, `panel-nested-forecasting`, `hierarchical-reconciliation`, `vintage-backtesting` and `bayesian-modeling`. The tail has `model-ensembles`, `model-interpretation`, `sensitivity-analysis`, `causal-inference`, `prescriptive-optimisation`, `model-storytelling`, `visualization-dashboards`, `experiment-tracking`, `forecast-signals` and `mcp-server`.

## Install and invoke

Inside Claude Code, the README gives three commands.

```text
/plugin marketplace add <owner>/pytidymodels-skills-standalone
/plugin install pytidymodels-users@pytidymodels-skills
/plugin install pytidymodels-developers@pytidymodels-skills
```

Replace `<owner>` with the GitHub account that hosts the repository. Install only the plugin you need. `pytidymodels-users` is for people running models, and `pytidymodels-developers` is for people extending the library.

The skills assume the library is present. It is not on PyPI, so you install it from git at the commit in `PINNED_SHA`.

```bash
cat PINNED_SHA
```

```text
4c363bfcbdc42830fb03f9659662d6c2eb9626b3
```

```bash
pip install "py-tidymodels[timeseries,bayes,gam,mlflow,interpret,sensitivity,causal] @ git+https://github.com/m-deane/py-tidymodels2@4c363bfcbdc42830fb03f9659662d6c2eb9626b3"
```

Drop extras you do not need. The core install already covers scikit-learn, statsmodels, XGBoost, LightGBM and CatBoost. The `bayes` extra compiles C code through PyTensor, so on Linux it needs `python3-dev` and a C++ compiler.

You do not call a skill by name. The format checker requires every description to contain "Use when", followed by the phrases a user would type: "split data, cross-validate, set up time_series_cv" for `resampling`, for example. Those phrases give the agent something to match your request against, so close wording helps.

## Anatomy of a skill

Every skill follows `skill-development/SKILL-TEMPLATE.md`. The checker fails on a missing section. The sections are, in order, When to use, Requires, Workflow, Example, Gotchas, Textbook and Related skills. A `SKILL.md` may run to 500 lines and no longer, and the longer material goes to `references/`.

Take `resampling`. Its Workflow section has ten numbered steps, and each one names the exact signature it uses. Step 4 reads:

```text
time_series_cv(train, date_column="date", initial="120 days", assess="30 days",
               skip=0, cumulative=True, lag=0, slice_limit=None, target=None,
               drop_na_target=...)
```

Step 2 seals the test set: do not predict on it until the user confirms that model development is finished, and ask first. Step 10 tells the agent to run the code it proposes and show the printed output.

The Gotchas section is where the library's traps live. Each entry reads `wrong usage → correct usage`, then a note on how it was verified. The first two for `resampling`:

```text
- initial_split(df) on i.i.d. data → it is chronological here (first 75 percent train,
  last rows test), not random; shuffle with a seed first, or use vfold_cv
- time_series_cv(df, v=5) → no v; use initial=, assess=, slice_limit=
```

The second entry is the call from the opening of this chapter.

The `developers` skills follow the same template but target a different task. `add-recipe-step`, for instance, covers a prep/bake dataclass pair, a `Recipe.step_*` front-door method and supervised steps that declare `is_supervised`. The task file `dev-add-recipe-step.json` asks for a custom `StepKeepTopCorr` and checks that `_step_is_supervised` returns `True` for it.

## The pin

`PINNED_SHA` holds the library commit every skill was verified against. `CLAUDE.md` calls it the contract and states four rules.

- Do not edit a skill to match library HEAD. If a claim holds at the pin but is stale at HEAD, keep it, mark it "at 4c363bf" and add a one-line HEAD note.
- Re-pinning is a separate, deliberate change.
- Run every script with an interpreter that has py-tidymodels installed at the pin. A HEAD install gives different results, and the coverage gate fails on it.
- Before you write a signature or default into a skill, execute it with `inspect.signature`.

The last rule matters because of what the machine checks cannot see. `check_api_surface.py` catches unknown names and keyword arguments. It catches wrong defaults only with `--check-defaults`, and it cannot catch wrong behaviour at all. Behaviour is the job of the examples.

`inventory.json` is the pinned library's public surface as a committed snapshot. It is generated by `scripts/build_inventory.py` and never edited by hand. The next block reads it.

<!-- notrun: needs a clone of the standalone skills repository, which is not attached to this checkout -->
```python
import json
from collections import Counter

inv = json.load(open("inventory.json"))
print("library version:", inv["version"])
print("packages:", len(inv["packages"]), "| recipe steps:", len(inv["recipe_steps"]), "| engines:", len(inv["engines"]))
counts = {p: len(d["symbols"]) for p, d in inv["packages"].items()}
for p, n in sorted(counts.items(), key=lambda kv: -kv[1])[:5]:
    print(f"{p:<14}{n:>4}")
print("total public symbols:", sum(counts.values()))
print("model types with an engine:", len({e.split(':')[0] for e in inv["engines"]}))
print(Counter(e.split(':')[0] for e in inv["engines"]).most_common(3))
```

```text
library version: 1.1.0
packages: 22 | recipe steps: 180 | engines: 85
py_recipes      97
py_parsnip      82
py_yardstick    60
py_rsample      31
py_tune         28
total public symbols: 515
model types with an engine: 72
[('boost_tree', 4), ('linear_reg', 4), ('arima_reg', 3)]
```

The snapshot lists 515 public symbols across 22 packages, 180 recipe steps and 85 engines spread over 72 model types. Recipes and parsnip dominate, which matches where the skills spend their pages.

![Horizontal bar chart of public symbols per package in inventory.json, with py_recipes at 97 and py_parsnip at 82 at the top](../images/ch90_inventory_symbols.png)

## The static checks

Four scripts read the skills and the inventory without importing the library. I ran them in the clone, and the output is below.

```bash
python3 scripts/coverage_matrix.py --inventory inventory.json --fail-under 1.0
```

```text
(i) packages: 22/22 (100.0%)
(ii) model types in users/model-catalog: 72/72 (100.0%)
(iii) textbook chapters: 55/55 (100.0%)
(iv) core-layer __all__ symbols: 301/342 (88.0%)  [informational]
OK
```

The first three rows gate the run at 1.0. The fourth is informational: 41 core-layer symbols, mostly `Step*` classes in `py_recipes`, are not named in any skill. The recipe steps are covered through their `step_*` methods instead.

```bash
python3 scripts/check_item_coverage.py --inventory inventory.json --fail-under 1.0 --allow scripts/item_coverage_allow.txt
```

```text
recipe steps: 180/180 (100.0%)
model types: 72/72 (100.0%)
methods of Workflow: 14/14 (100.0%)
methods of WorkflowFit: 19/19 (100.0%)
methods of NestedWorkflowFit: 20/20 (100.0%)
methods of WorkflowSet: 18/18 (100.0%)
methods of WorkflowSetResults: 9/9 (100.0%)
total: 332/332 (100.0%); allowed omissions not counted: 3 (of which uncovered: 3)
```

A method counts only when a skill names its class too, and a row of a Wrong | Right gotcha table does not count. Three omissions are allowed in `scripts/item_coverage_allow.txt`: `WorkflowFit.save_mlflow`, `NestedWorkflowFit.save_mlflow` and `WorkflowSet.fit_backtests_grouped`. Each has a one-line reason.

```bash
python3 scripts/check_api_surface.py --inventory inventory.json
```

```text
files=166 python_blocks=35 calls_checked=1139 imported_symbols=728 unknown_symbols=0 unknown_kwargs=0 private_imports=0 syntax_errors=0
```

This scan walked 166 files and 1,139 calls. None used an unknown symbol or keyword, and none imported a private name. A line that demonstrates a wrong call on purpose ends with `# api-check: ignore`, which is how the gotcha examples survive the scan.

One check does need the library. `python scripts/run_examples.py` runs every `## Example` block and every `examples/*.py` in a fresh temp directory with `MPLBACKEND=Agg` and `PYTHONHASHSEED=0`, and prints a PASS/FAIL table. It executes the library, so it needs the pinned install. The chapter does not reproduce its table. Run it yourself, with `--skill resampling` to try one skill.

## The two evals

The repository holds two things called evals, and they answer different questions.

```mermaid
flowchart LR
    S["SKILL.md + evals.json"] --> PE["Per-skill evals: graded by a person or agent"]
    T["evals/skills/tasks/*.json"] --> R["run_task_eval.py"]
    R --> B["Baseline arm: no skills"]
    R --> PL["Plugin arm: skills copied in"]
    B --> K["Run solution.py, apply check"]
    PL --> K
    K --> SC["scores.json"]
```

**Per-skill evals.** Each `evals/evals.json` holds prompts with `expected_output` and a list of assertions. For `resampling`, the third prompt is a trap: it asks for `time_series_cv(df, v=5)`, a `vfold_cv` on dated data, and test-set RMSE per model. The expected output corrects all three. No script grades these. A person or an agent does.

**Efficacy tasks.** `evals/skills/tasks/*.json` holds 22 tasks, each with an `id`, a `prompt` and a `check`. `scripts/run_task_eval.py` runs `claude -p` on each task twice: once with no skills, and once with the skills copied into the temp project's `.claude/skills/`. The agent writes `solution.py`, and the harness runs it and applies the check. A check should test the pitfall the skill documents, so a correct solution passes and a solution that falls in the trap fails. The `rsample-time-series-cv` task, for one, requires zero findings from `audit_resamples` for a 7-step horizon.

A dry run validates every task and prints the commands without calling the model.

```bash
python3 scripts/run_task_eval.py --dry-run --limit 3
```

```text
dry run: 3 tasks x 2 arms x 1 repeats = 6 claude calls (none made)
```

A real run makes paid model calls, and `--max-budget-usd` sets a spending cap. I did not run one. The repository already commits its results in `evals/skills/scores.json`, and the next block reads them.

<!-- notrun: needs a clone of the standalone skills repository, which is not attached to this checkout -->
```python
import json, pathlib
R = pathlib.Path(".")
s = json.load(open(R / "evals/skills/scores.json"))
print(f"{'metric':<22}{'baseline med':>14}{'plugin med':>12}{'plugin lower':>14}{'p':>9}  lift")
for m, d in s["lift"].items():
    if isinstance(d, dict) and "wilcoxon_p" in d:
        print(f"{m:<22}{d['median_baseline']:>14.4g}{d['median_plugin']:>12.4g}"
              f"{d['plugin_lower']:>8}/{d['tasks_with_difference']:<5}{d['wilcoxon_p']:>9.4f}  {d['lift']}")
print("pass rate baseline/plugin:", s["lift"]["baseline_pass_rate"], s["lift"]["plugin_pass_rate"])
n = sum(len(json.load(open(p))["evals"]) for p in R.glob("*/*/evals/evals.json"))
print("per-skill evals:", n, "in", len(list(R.glob("*/*/evals/evals.json"))), "skills")
```

```text
metric                  baseline med  plugin med  plugin lower        p  lift
cost_usd                      0.1336      0.1797       4/22      0.0066  False
turns                              5           5       6/14      0.7435  False
duration_ms                3.956e+04   3.041e+04      16/22      0.0013  True
failed_solution_runs               0           0       0/0       1.0000  False
pass rate baseline/plugin: 1.0 1.0
per-skill evals: 84 in 28 skills
```

The rule for a lift, stated in the file, is that the plugin median is lower on at least 60% of the tasks that differ and an exact Wilcoxon test gives p below 0.05. Only duration clears it: the plugin arm was lower on 16 of 22 tasks, with a median of about 30 seconds against 40.

Read the table plainly. Both arms passed every task, so pass rate does not separate them: a capable agent self-corrects, and these 22 tasks are within its reach without help. Cost went the other way. The plugin arm cost more, with a median of 0.1797 dollars against 0.1336, and the Wilcoxon p of 0.0066 says that gap is not noise. The evidence supports "same correctness, faster", and it does not support "cheaper". It also covers 22 tasks, so a repeat with more runs per task would tighten it.

## Contributing a skill

Copy the structure in `skill-development/SKILL-TEMPLATE.md` and add the directory to `.claude-plugin/marketplace.json`. A directory under `users/` or `developers/` that the marketplace omits fails the format check. Then run the checks above, and run `scripts/build_inventory.py` first if you changed the library pin. Link and summarise textbook chapters in your own words and never copy them.

## Summary

- The repository is 28 Claude Code skills in two plugins, `pytidymodels-users` (24 skills) and `pytidymodels-developers` (4), written against py-tidymodels 1.1.0 and independent of the R tidymodels skills it imitates.
- Each skill is `SKILL.md` plus `references/`, `examples/` and `evals/evals.json`, in the template order from When to use to Related skills. Gotchas are written `wrong usage → correct usage`.
- Install with `/plugin marketplace add`, then `/plugin install` for each plugin, and install the library from git at the commit in `PINNED_SHA`, `4c363bf`.
- `inventory.json` snapshots the pinned library: 515 public symbols, 180 recipe steps and 85 engines over 72 model types. The static checks passed in the clone: 28 skills with 0 problems, 332 of 332 items covered and 0 unknown symbols across 1,139 calls.
- `scripts/run_examples.py` needs the pinned library and checks behaviour. The static scripts cannot.
- The efficacy eval shows equal pass rates (1.0 and 1.0), a faster plugin arm and a costlier one. Report it that way.

## Scope of the numbers in this chapter

The standalone repository is not attached to the checkout this textbook is built from. The counts, commit hashes and command output above are the chapter's snapshot of that repository; they were not re-run when Chapters 86, 87, 90, 91, 92 and 93 were written. The code that does ship in this checkout is `py_skills_ai` (five skills, two workflows, three hooks, 20 eval cases), covered with real output in [Chapter 91](160-in-repo-skills-files.md), [Chapter 92](161-workflows-and-hooks.md) and [Chapter 93](162-evals-and-gen-ai-integration.md). Two code blocks in this chapter need a clone of the standalone repository and are marked as not executed in the source.
