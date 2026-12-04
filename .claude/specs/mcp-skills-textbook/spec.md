# Spec: Sprint M MCP coverage, py_skills_ai, and textbook navigation

Created: 2026-11-12
Status: APPROVED 2026-11-12
Approved by: Helwyr55
Baseline: m-deane/py-tidymodels2 `8dd8f4183d8a86b2666ecad4bc766ef7a0ccdd12` (py_optimize ML Wave 4, #537). A later main tip is allowed only if it still contains #426, #438, #533, #535, #536 and #537.
Successor: one sprint, three sequential waves. M1, then M2, then M3. Do not hand the waves to parallel sprints.

## Problem Statement

The MCP server on this baseline registers 107 tools in 19 modules, including `list_optimize_engines` and `run_signal_workflow`. The public reader functions `tidy`, `glance`, `augment` and `multi_predict` are in the textbook and the tests, and no MCP tool calls them. `guide://coverage` still says `py_signals` has no tools. Chapters 44 and 48 still say 102 tools and 18 modules.

FastMCP Apps exist inside the pinned range, with an import path that changes by version. The pin stays `fastmcp>=3.0.0,<4.1`. This sprint uses the Apps surface that import works on every version inside that range.

There is no in-repo package for a fit-forecast workflow, a recipe-and-tune workflow, a vintage point-in-time skill, or an MCP-host skill. Chapter 90 documents a different repository, `m-deane/pytidymodels-skills-standalone`, pinned at `4c363bf`.

`textbook-site/mkdocs.yml` lists three pages that are not under `textbook-site/docs/`, and the review notes under `textbook-site/docs/reviews/` are unpublished with no recorded reason. `tests/test_textbook/test_site_chapter_parity.py` hard-codes `CANON_CHAPTER_COUNT = 95`.

Users are people fitting a workflow from an MCP host, and readers of the textbook site.

## Decisions locked in this draft

Helwyr55 approved these on 2026-11-12. Open decision 1 is the cap of 5. Decisions 2 through 6 are the recommended defaults.

1. The shortlist method is `sprint-m-shortlist-1`, defined below. The cap is 5. The tools are `augment_model`, `glance_model`, `multi_predict_model`, `tidy_model` and `forecast_table_model`.
2. Bounds run before any library call that allocates or fits. The tools refuse callables, secrets and any Ask Omega token. There is no Ask Omega tool, resource, prompt or route.
3. The only App is `tidy_model`, with `AppConfig(resource_uri="ui://py-tidymodels/tidy-model")`. The HTML is a static document in the repo. The tool still returns markdown.
4. `py_skills_ai` is a top-level importable package in this repo. It is not a git submodule and not a second repository. Chapter 90 stays the external skills repository.
5. Textbook pages are included from the filesystem. An excluded page carries a reason. Chapter counts are counted, not typed in as a constant.
6. Tidymodels Studio owns `react-dashboard/`, including both Dockerfiles. This sprint does not edit that tree. It records the COPY lines Studio must add, and a pending exception so this repo's pytest stays green.

## Scope (in)

- `py_mcp/coverage_audit.json` written by the shortlist method, and four read-only tools in `py_mcp/tools/readers.py`.
- One `ui://` resource and the `AppConfig` import shim. `guide://coverage` names `run_signal_workflow` and the five new tools. `docs/api/mcp.rst` and the `py_mcp` row in `CLAUDE.md` follow the live tool and module counts. Five added tools move the baseline 107 tools / 19 modules to 112 tools / 20 modules when the decorator count agrees.
- `py_skills_ai/` with the public API, README, two skills, two workflows, two hooks and eight eval cases. One positive and one negative case for each seeded item.
- The coverage source list, the wheel-smoke quotes, the black line, `ALL_PY_PACKAGES`, the `CLAUDE.md` package-count sentence, and `STUDIO_PENDING_COPY` in the two architecture tests.
- `textbook-site/docs/nav-exclusions.yml`, byte copies of the three nav targets that already exist under `textbook/textbook/`, a page-presence test, and a chapter-parity test that counts chapters from the filesystem.
- Refresh of canonical chapters 37, 44 and 48, then a byte copy over `textbook-site/docs/chapters/`.

## Scope (out)

- Any edit under `react-dashboard/`.
- A change to the `fastmcp` requirement, a new `[apps]` extra, or a `prefab-ui` dependency.
- `PrefabAppConfig`, `FastMCPApp`, and `app=True`.
- New MCP tools for desirability or shared budgets. Those stayed out of the optimize sprint. This shortlist does not select them.
- An Ask Omega surface, a Chroma index, a brokerage call, or any tool that reads `MCP_AUTH_TOKEN`, `ANTHROPIC_API_KEY` or `HF_TOKEN`.
- Refitting, updating or `fit_nested` on a fit stored in the MCP registry. Editing `ModelSpec` or `Blueprint`. Editing `py_optimize` or `tests/test_optimize`.
- Replacing chapter 90, deleting chapters 79–81, or dropping a nav entry added by #426.
- A new chapter number. `textbook/mkdocs.yml` and a reorder of `streamlit_docs/app.py`.
- PyPI publishing, tags, secrets, or billing changes.
- Implementation during M-0. This pull request contains the spec and the check scripts only.

## Locked API shortlist

Method id: `sprint-m-shortlist-1`. The executable copy is `ac_checks/ac_m1_01_shortlist.py`. M1 writes `py_mcp/coverage_audit.json` with `"method": "sprint-m-shortlist-1"` and a `shortlist` array equal to what that script ranks. Re-running the script on the same tree must reproduce the file.

A candidate is a public name in a package `__all__` other than `py_mcp`. It is lowercase, it is not a class, it does not start with `plot_`, `all_` or `step_`, it does not end with `_reg` or `Error`, and it is not `ALL_CAPS`. It is defined as a function in that package. It is not already imported or called from `py_mcp`, and it is not a model factory or recipe step already named in `py_mcp/tools/_model_constants.py`. Imports and calls that live only in `py_mcp/tools/readers.py` do not count: that file is the shortlist's own tool module. A reference from any other `py_mcp` file still removes the candidate. Re-running the method after M1 must still return these five names.

Drop a candidate whose parameters include `fn`, `func`, `callable`, `code`, `script`, `command` or `callback`. Drop a candidate whose function body contains `os.environ`, `requests.`, `httpx.`, `anthropic`, `openai`, `chromadb`, `ask_omega`, `ask omega`, `mlflow`, `.refit(`, `.update(` or `fit_nested(`. That is a body rule. It is not a ban on the `py_mlflow` package. A pure function in that package can still rank.

Score: +100 when the name appears as a word in `textbook/textbook/chapters/*.md`, +40 when `tests/test_<package>/` mentions it, +20 when the name matches `^(tidy|glance|augment|multi_predict|forecast|forecast_table|collect_|audit_|plan_)`. Sort by score descending, then package name, then function name. Keep the first 5.

On `8dd8f418` the ranked five, all score 160, are:

| Order | Package | Function | MCP tool |
|---|---|---|---|
| 1 | `py_parsnip` | `augment` | `augment_model` |
| 2 | `py_parsnip` | `glance` | `glance_model` |
| 3 | `py_parsnip` | `multi_predict` | `multi_predict_model` |
| 4 | `py_parsnip` | `tidy` | `tidy_model` |
| 5 | `py_workflows` | `forecast_table` | `forecast_table_model` |

Package order places the four `py_parsnip` names ahead of `forecast_table`. The next score is 140: `create_vintage_data`, `final_revision_metrics`, `get_latest_vintage_data`.

M1 may register only these five new tools, in `py_mcp/tools/readers.py`. Each tool calls the function it is named for. `forecast_table_model` calls `forecast_table`. `py_mcp/server.py` adds `"py_mcp.tools.readers"` to `_TOOL_MODULES`, which becomes 20 modules. Each name goes in `READ_ONLY_TOOLS` and in no mutating set. `docs/api/mcp.rst` keeps both the intro `through N MCP tools` and the bold `**N MCP Tools across M Modules:**` line equal to the live registration count from `tests/test_mcp/test_annotations_and_counts.py`. Add `.. automodule:: py_mcp.tools.readers`. Leave the other automodule entries as they are.

## Tool validation and bounds

Copy the shape of `py_mcp/tools/optimize.py` (refuse a callable before the search), `py_mcp/tools/sensitivity.py` (`_validate_bounds` before an engine) and `py_mcp/tools/tuning.py` (`_check_tuning_limits` before the run).

`validate_reader_bounds` runs at the start of each of the five tools, before `tidy(`, `glance(`, `augment(`, `multi_predict(` or `forecast_table(`. A failure raises `MCPToolError`. The helper:

- Requires a non-empty `model_id` that already names a fit in the registry.
- Rejects a JSON key `api_key`, `secret`, `token`, `authorization` or `ask_omega`.
- Rejects a value whose type or marker is `callable`, `function` or `code`, using the same idea as `_marks_callable` in `optimize.py`.
- Rejects the text `ask_omega` or `ask omega` anywhere in the JSON.
- Does not read `os.environ`. Does not call `exec` or `eval`.

Row and value caps, also before the library call:

| Tool | Bound | When it fires |
|---|---|---|
| `augment_model` | `max_rows` default 200, hard cap 500 | Before `augment`. If `new_data` is omitted and the training frame is longer than `max_rows`, raise before the call. |
| `multi_predict_model` | A list of 1 to 20 finite numbers. Booleans are rejected. | Before `multi_predict`. |
| `tidy_model`, `glance_model` | The registered fit exists, and the payload has no banned key. | Before `tidy` or `glance`. |
| `forecast_table_model` | 1 to 20 registered model ids. A descriptions list, when present, has that same length. | Before `forecast_table`. The tool does not calibrate and does not call `predict`. It returns the model id and description rows. |

The tool body does not call `.fit(`, `.refit(`, `.update(` or `fit_nested(`. `multi_predict` may refit a clone inside `py_parsnip`. The tool must not write that clone back. After the call, the object in the registry is the same object the call started with.

`SERVER_INSTRUCTIONS` stays at or under 2048 characters (`tests/test_mcp/test_hardening.py`). Name the new tools in `guide://usage` and `guide://coverage`, not in the instruction string. Replace the `py_signals` row `| py_signals | no tools |` with a row that names `run_signal_workflow`.

`_AnnotatedFastMCP.tool` already forwards `**kwargs`, so `app=` reaches FastMCP. Keep that forwarding.

## FastMCP Apps

Inspected on 2026-11-12 from the PyPI wheels, not from a guessed API. The pin in `[mcp]` and `[all]` is `fastmcp>=3.0.0,<4.1`. `py_mcp/server.py` refuses a version below `(3, 0, 0)` and at or above `(4, 1, 0)`.

| Wheel | Where `AppConfig` lives | What else is true |
|---|---|---|
| 3.0.0, 3.0.2, 3.1.0 | `fastmcp/server/apps.py` only | `FastMCP.tool(..., app=)` accepts `AppConfig`, a dict, `True` or `None`. `app is True` sets `meta["ui"] = True` and attaches no resource. Any other value goes through `app_config_to_meta_dict`. `UI_MIME_TYPE` is `text/html;profile=mcp-app`. A resource must leave `resource_uri` unset. |
| 3.2.0 | `fastmcp.apps` (`AppConfig`, `PrefabAppConfig`, `FastMCPApp`) | `fastmcp.server.apps` is a re-export deprecated in 3.2.0. |
| 4.0.0 and 4.0.10 meta-packages | No app modules in the meta wheel | They depend on `fastmcp-slim[client,server]` of the same version. |
| `fastmcp-slim` 4.0.10 | `fastmcp/apps/` including `AppConfig` | `fastmcp/server/apps.py` is absent. `FastMCP.tool` still takes `app=`, and `app is True` still sets `meta["ui"] = True`. The `[apps]` extra of this wheel is `prefab-ui>=0.18.0` and nothing else. |

The pin resolves to fastmcp 4.0.11 in a fresh install on 2026-11-12. That build still imports `AppConfig` from `fastmcp.apps`, has no `fastmcp.server.apps`, and `FastMCP.tool` still takes `app`. The shim covers it. The pin string stays `fastmcp>=3.0.0,<4.1`.

`PrefabAppConfig` and `FastMCPApp` are absent before 3.2.0, so they are not available on the whole pin. `app=True` never points at a `ui://` resource. The `[apps]` extra pulls Prefab, which this sprint does not use.

The import that works on every version in the pin is:

```python
try:
    from fastmcp.apps import AppConfig
except ImportError:
    from fastmcp.server.apps import AppConfig
```

The first branch covers 3.2 through 4.0.10. The second covers 3.0.0 through 3.1.x. Reversing them breaks 4.0, where `fastmcp.server.apps` does not exist.

M1 registers the resource `ui://py-tidymodels/tidy-model` with mime type `text/html;profile=mcp-app`, and passes `app=AppConfig(resource_uri="ui://py-tidymodels/tidy-model")` on `tidy_model` only. Leave `csp`, `permissions`, `domain` and `visibility` unset. The HTML is a constant in the repo. It names the tidy columns and says the numbers are in the tool's text result. It has no `script src`, no CDN host, no `fetch(`, and no WebSocket. The tool's return value remains markdown, so a host that ignores `ui://` still gets the table.

Do not change the `fastmcp` string. `tests/test_architecture/test_mcp_extra_pins.py` asserts the substring `<4` (which `<4.1` satisfies) and asserts that some `py_mcp` source still contains `fastmcp.prompts.prompt`. `py_mcp/prompts/workflows.py` already tries `fastmcp.prompts.prompt` and then `fastmcp.prompts.base`. Leave that import in place.

## py_skills_ai

Layout:

```
py_skills_ai/__init__.py
py_skills_ai/README.md
py_skills_ai/skills/vintage_pit_safety/SKILL.md
py_skills_ai/skills/mcp_host_usage/SKILL.md
py_skills_ai/workflows/fit_forecast.py
py_skills_ai/workflows/recipe_tune.py
py_skills_ai/hooks/pit_leak.py
py_skills_ai/hooks/host_guard.py
py_skills_ai/evals/cases.py
py_skills_ai/evals/__main__.py
```

`setuptools` already discovers `py_*`, so the package is installed with the repo. No new extra.

Public API, all importable from `py_skills_ai`:

| Function | Contract |
|---|---|
| `list_items()` | A list of dicts with `kind`, `name` and `path`. `kind` is `skill`, `workflow`, `hook` or `eval`. |
| `load_skill(name)` | `vintage_pit_safety` or `mcp_host_usage`. Returns the frontmatter and the body. No network. |
| `run_workflow(name, **kwargs)` | `fit_forecast` or `recipe_tune`. A refused case raises `ValueError` before any fit. |
| `run_hook(name, event)` | `pit_leak` or `host_guard`. Returns `{"allow": bool, "reason": str}`. |
| `run_evals()` | Runs the eight committed cases. Returns `passed`, `failed` and `cases`. |

Workflow entry points, so the lead and the workflow files do not share an editor:

- `py_skills_ai.workflows.fit_forecast.run(frame, horizon, date_column, outcome)`
- `py_skills_ai.workflows.recipe_tune.run(frame, outcome, grid)`
- `py_skills_ai.hooks.pit_leak.check(event)`
- `py_skills_ai.hooks.host_guard.check(event)`

`fit_forecast` fits `linear_reg` on a synthetic dated frame of about 40 rows, holding out the last horizon. Horizon is an integer from 1 to 12, checked before `fit`. A random fold on a dated series is the negative case: the hook returns `allow=False` and the workflow does not fit.

`recipe_tune` builds a recipe that keeps the outcome out of the predictors, with a grid of at most 8 configs and at most 3 folds, both checked before `fit`. Prepping on the full frame, including the assessment rows, is the negative case and does not fit.

`vintage_pit_safety` blanks a revision dated after the as-of date before any model sees it. The positive case may call `py_backtest.create_vintage_data` on an in-memory frame. It does not import `py_signals`. `tests/test_architecture/test_signals_layer.py` allows that import only from `py_mcp/tools/signals.py`. Using a future revision as a predictor is the negative case and does not fit.

`mcp_host_usage` tells a host to call catalog and reader tools with bounded arguments. `host_guard` allows a bounded catalog-style event and refuses a callable, a secret key, or an Ask Omega token. Neither case fits a model.

The README states that this package is part of py-tidymodels, that it is not `m-deane/pytidymodels-skills-standalone`, and how to run `python -m py_skills_ai.evals`.

Nothing outside `py_skills_ai` and `tests/test_skills_ai` imports the package, except the textbook chapters that name it in prose. The package may import other `py_*` packages. It may not import `py_signals`.

M2 is the only wave that edits `pyproject.toml`, and the only edit is adding `"py_skills_ai"` to `[tool.coverage.run] source`. The `fastmcp` lines stay exactly `fastmcp>=3.0.0,<4.1`, both of them.

M2 also adds the package to:

- the quoted smoke-import list in `.github/workflows/test.yml`
- the `black --check` package list on the following line of that file
- `ALL_PY_PACKAGES` in `tests/test_architecture/test_dependencies.py`
- the `across N packages` sentence in `CLAUDE.md`, so the number stays equal to the number of importable `py_*` directories
- a new `py_skills_ai` row in the `CLAUDE.md` package table

`py_signals` stays off the black line. Its line length is 88, because it mirrors the standalone repo.

## CI eval design

`run_evals()` runs all eight cases in-process on synthetic frames. `failed` is 0. Each case result has `id`, `expect` (`allow` or `deny`), `ok` and `fit_called`.

| Case id | Expect | Fit |
|---|---|---|
| `fit_forecast_keeps_the_test_period_out` | allow | yes |
| `fit_forecast_refuses_a_random_fold_on_a_dated_series` | deny | no |
| `recipe_tune_excludes_the_outcome` | allow | yes |
| `recipe_tune_refuses_prep_on_the_full_frame` | deny | no |
| `vintage_pit_blanks_a_later_revision` | allow | no |
| `vintage_pit_refuses_a_future_revision_as_a_predictor` | deny | no |
| `mcp_host_allows_a_bounded_catalog_call` | allow | no |
| `mcp_host_refuses_a_callable_and_a_secret` | deny | no |

`python -m py_skills_ai.evals` exits 0 only when `failed == 0`. `tests/test_skills_ai/test_evals.py` calls `run_evals()` and also runs it with `socket.socket` patched to raise, and that run still passes. No module under `py_skills_ai/` imports `requests`, `httpx`, `socket` or `urllib`, and none of them mention `ANTHROPIC_API_KEY`, `HF_TOKEN`, `MCP_AUTH_TOKEN` or `os.environ`. The cases ride the existing pytest job. They do not need a new CI job, a network, or a credential.

The existing `py_mcp/evals/` LLM mode stays out of CI. This package does not call it.

## Textbook navigation

Canonical chapters live in `textbook/textbook/chapters`. `textbook-site/docs/chapters` stays byte-identical, which `test_site_chapters_match_canon_byte_for_byte` already checks. Edit the canonical file, then copy it over the site file.

`textbook-site/mkdocs.yml` is the published sidebar (`docs_dir: docs`). `textbook/mkdocs.yml` is a different site. Do not edit it. `streamlit_docs/app.py` already lists chapters 37, 44 and 48. A chapter edit is visible there because the path is already in `NAVIGATION`. Do not reorder that list.

Page-presence rule, enforced by `tests/test_textbook/test_page_presence.py` and by AC-M3-1:

- Every `*.md` under `textbook-site/docs/` appears exactly once in `textbook-site/mkdocs.yml`, unless its path matches one rule in `textbook-site/docs/nav-exclusions.yml`.
- Every exclusion has a non-empty one-line `reason`.
- A path that is excluded does not also appear in the nav.
- Every nav path ending in `.md` exists as a file. No nav path appears twice.

Initial exclusions:

```yaml
exclusions:
  - path: reviews/
    reason: Working audit notes, not teaching pages. textbook-site/CLAUDE.md says reviews are not in the nav.
  - path: assets/course-illustration-guide.md
    reason: Author diagram note for the course illustration scripts, not a teaching page.
```

Three nav targets are already in the sidebar and have no file under `textbook-site/docs/`. Copy them byte for byte from `textbook/textbook/`. Do not delete the nav entries. #426 put them there.

- `subject-matter-gaps.md`
- `quickstart/FEATURE_SELECTION_PLAYBOOK.md`
- `quickstart/AGENTIC_WORKFLOWS.md`

`test_site_chapter_parity.py` drops `CANON_CHAPTER_COUNT = 95` and the assertion that compares `len(canon)` to that constant. It keeps the set equality with `SITE_ONLY = {"appendix-debugging.md"}` and the `read_bytes()` comparison. The number of chapters is whatever the canonical directory contains.

Chapter edits, canonical file then site copy:

- `44-mcp-for-modelers.md`. State the live tool count and the live `len(_TOOL_MODULES)`, counted the same way as `tests/test_mcp/test_annotations_and_counts.py` (decorators and `mcp.tool()(fn)` call form). Name `list_optimize_engines`, `run_signal_workflow`, `ui://py-tidymodels/tidy-model`, and `py_skills_ai`. The diagram alt text uses the same live counts. On this baseline the chapter says 102 tools and 18 modules, which is behind the server.
- `48-agentic-workflows.md`. Same live counts. Add `py_skills_ai` as a real in-repo piece, with a cross-link to chapter 90 for the external repository. Keep the sentence that the library has no scheduler (`run_agent_tick` and the other removed names stay absent).
- `37-submodule-deep-dives.md`. Add `## py_skills_ai`. Replace the sentence `All 20 py_* packages` with a sentence that does not state a fixed package total. Keep the pointer that `py_optimize` is taught in chapters 34 and 50.
- `90-pytidymodels-skills-standalone.md`. Leave it. It still names `m-deane/pytidymodels-skills-standalone` and `4c363bf`.

Do not edit chapters 79, 80, 81, the parity homes, or the optimize chapters 50, 56–62, 84 and 87–89.

## Invariants

- The stored registry fit is never refit, updated, or passed to `fit_nested`. `ModelSpec` and `Blueprint` stay immutable.
- The 16 py_optimize ML checks are `planning/20261110-py-optimize-ml/ac_checks/ac01_engines_registry.py` through `ac16_cma.py`. Sprint M does not edit them or `py_optimize`. They stay exit 0.
- There is no directory of 44 time-series acceptance scripts. Those criteria are assertions inside `tests/test_optimize`. The highest number cited on this baseline is AC 44 in `tests/test_optimize/test_horizon_objectives.py` (`spec ACs 13, 14, 15, 16, 44`). Related files include `test_forecast_engines.py`, `test_optimisation_docs.py`, `test_desirability_horizon.py`, `test_shared_budgets.py` and `test_mcp_optimize_path.py`. Sprint M does not edit that tree. `pytest tests/test_optimize` gains no new failures.
- Existing `@mcp.tool` names stay. M1 adds tools. It does not rename or delete one. `list_optimize_engines` stays.
- #426, #438, #533, #535, #536 and #537 stay in the history. Do not revert their docs, nav entries, chapters 79–81, or the optimize MCP tools.

## Acceptance Criteria

Each command is run from the repo root. It exits non-zero on `8dd8f418`. Log: `ac_falsification.txt` next to this file. AC-S1 is not a merge gate for this repository. It is still red at the end of M3, until Studio lands the COPY lines.

| AC | What must be true | Command | Owns | Depends on | Wave |
|---|---|---|---|---|---|
| AC-M1-1 | `py_mcp/coverage_audit.json` matches `sprint-m-shortlist-1`, and `readers.py` defines exactly the five ranked tools | `python .claude/specs/mcp-skills-textbook/ac_checks/ac_m1_01_shortlist.py` | `py_mcp/coverage_audit.json`, `py_mcp/tools/readers.py` | none | M1 |
| AC-M1-2 | Each reader tool calls `validate_reader_bounds` before the library function, and refuses a callable, a secret and Ask Omega | `python .claude/specs/mcp-skills-textbook/ac_checks/ac_m1_02_bounds.py` | `py_mcp/tools/readers.py` | AC-M1-1 | M1 |
| AC-M1-3 | The `AppConfig` shim and `ui://py-tidymodels/` exist, the pin is unchanged, and Prefab, `FastMCPApp`, `app=True` and remote scripts are absent | `python .claude/specs/mcp-skills-textbook/ac_checks/ac_m1_03_apps.py` | `py_mcp` app resource, `pyproject.toml` (untouched) | none | M1 |
| AC-M1-4 | `guide://coverage` names `run_signal_workflow` and the five reader tools, and the `py_signals` row is no longer `no tools` | `python .claude/specs/mcp-skills-textbook/ac_checks/ac_m1_04_coverage_guide.py` | `py_mcp/resources/guide.py` | AC-M1-1 | M1 |
| AC-M2-1 | The package layout, the five public functions and the eight case ids exist | `python .claude/specs/mcp-skills-textbook/ac_checks/ac_m2_01_package.py` | `py_skills_ai/` | none | M2 |
| AC-M2-2 | `run_evals()` reports 8 passed and 0 failed, negatives do not fit, and the package has no network or credential access | `python .claude/specs/mcp-skills-textbook/ac_checks/ac_m2_02_evals.py` | `py_skills_ai/evals/`, `py_skills_ai/hooks/` | AC-M2-1 | M2 |
| AC-M2-3 | Coverage, smoke import, black, `ALL_PY_PACKAGES` and `CLAUDE.md` include `py_skills_ai`, and both architecture tests set `STUDIO_PENDING_COPY` to exactly that name | `python .claude/specs/mcp-skills-textbook/ac_checks/ac_m2_03_architecture.py` | `pyproject.toml` coverage source, `test.yml`, architecture tests, `CLAUDE.md` | AC-M2-1 | M2 |
| AC-M3-1 | Every docs page is in the sidebar once or excluded with a reason, nav targets exist, the three copied pages match `textbook/textbook/`, and the parity test no longer hard-codes 95 | `python .claude/specs/mcp-skills-textbook/ac_checks/ac_m3_01_nav.py` | `textbook-site/mkdocs.yml`, `nav-exclusions.yml`, `tests/test_textbook/` | none | M3 |
| AC-M3-2 | Chapters 37, 44 and 48 match their site copies, state the live tool and module counts, teach `py_skills_ai`, and chapter 90 still names the external repository | `python .claude/specs/mcp-skills-textbook/ac_checks/ac_m3_02_chapters.py` | canonical chapters 37, 44, 48 and their site copies | AC-M1-1, AC-M2-1 | M3 |
| AC-S1 | Both Dockerfiles contain the COPY line in the Studio section. Not a merge gate. | `python .claude/specs/mcp-skills-textbook/ac_checks/ac_s1_studio_copy.py` | `react-dashboard/` (Studio, not this sprint) | none | Studio |

Falsify:

- AC-M1-1. Delete `py_mcp/coverage_audit.json`, or define a sixth `*_model` tool in `readers.py`.
- AC-M1-2. Call `multi_predict` before `validate_reader_bounds`, or `exec` a string the caller passed in.
- AC-M1-3. Import `FastMCPApp`, set `app=True`, or change the `fastmcp` pin.
- AC-M1-4. Restore `| py_signals | no tools |`.
- AC-M2-1. Delete `skills/vintage_pit_safety/SKILL.md` or `run_evals` from `__init__.py`.
- AC-M2-2. Let a deny case call `fit`, or import `requests`.
- AC-M2-3. Remove `py_skills_ai` from the black line, or add a second name to `STUDIO_PENDING_COPY`.
- AC-M3-1. Leave a markdown file out of both the nav and `nav-exclusions.yml`, or list one nav path twice.
- AC-M3-2. Put `102 tools` back into chapter 44 as the current total, or delete the external repository name from chapter 90.
- AC-S1. Remove either COPY line. This check is red on purpose until Studio merges those lines.

### Guards, not acceptance criteria

- `pytest tests/test_optimize` and the 16 planning scripts stay green. They already pass on this baseline, so they are not sprint ACs. An AC that passes on the baseline does not belong in the table.
- Python 3.12 and Python 3.10 `pytest` gains no new failures against main. Known baseline noise, which is not a new failure: fastmcp MCP collection failures, the knockoff signature lock, mlflow collection errors, and the flaky `race_anova` `early_stopping` test.
- `import py_skills_ai` does not import `py_signals`, `requests`, `httpx` or `anthropic`.

## Wave plan and file ownership

The waves are sequential. M2 starts after M1's ACs exit 0. M3 starts after M2's ACs exit 0. AC-S1 is not in that sequence.

**M1, one lead.** The registration files have to move together, so this wave is not split.

- `py_mcp/server.py` (`_TOOL_MODULES`, and the side-effect import for the app resource)
- `py_mcp/annotations.py` (`READ_ONLY_TOOLS`)
- `py_mcp/tools/readers.py`
- the app resource module under `py_mcp/resources/`
- `py_mcp/resources/guide.py`
- `py_mcp/coverage_audit.json`
- `docs/api/mcp.rst` (the two count sentences and the readers automodule)
- the `py_mcp` row in `CLAUDE.md` (the tool count and the module count only)
- new tests under `tests/test_mcp/`

M1 does not edit `pyproject.toml`, `py_optimize`, `react-dashboard/`, or the textbook.

**M2.** Four writers, one shared contract, no shared file.

| Writer | Files |
|---|---|
| Lead | `py_skills_ai/__init__.py`, `py_skills_ai/README.md`, the coverage source line in `pyproject.toml`, the smoke quotes and the black line in `.github/workflows/test.yml`, `ALL_PY_PACKAGES`, the `across N packages` sentence and the new row in `CLAUDE.md`, `STUDIO_PENDING_COPY` in `tests/test_architecture/test_deploy_manifest.py` and `tests/test_architecture/test_package_list_drift.py` |
| Workflows | `py_skills_ai/workflows/fit_forecast.py`, `py_skills_ai/workflows/recipe_tune.py` |
| Skills | `py_skills_ai/skills/vintage_pit_safety/SKILL.md`, `py_skills_ai/skills/mcp_host_usage/SKILL.md` |
| Hooks and evals | `py_skills_ai/hooks/`, `py_skills_ai/evals/`, `tests/test_skills_ai/` |

`CLAUDE.md` is the file two waves both touch. M1 edits the `py_mcp` row. M2 edits the package-count sentence and adds the `py_skills_ai` row. They do not edit it in the same wave.

**M3.** Two writers.

| Writer | Files |
|---|---|
| Chapter author | `textbook/textbook/chapters/37-submodule-deep-dives.md`, `44-mcp-for-modelers.md`, `48-agentic-workflows.md`, then the byte copy of those three into `textbook-site/docs/chapters/` |
| Nav author | `textbook-site/docs/nav-exclusions.yml`, the three byte copies from `textbook/textbook/` (`subject-matter-gaps.md` and the two quickstarts), `tests/test_textbook/test_page_presence.py`, and the count change in `tests/test_textbook/test_site_chapter_parity.py` |

The nav author does not edit chapter bodies. The chapter author does not edit `mkdocs.yml`. `textbook/mkdocs.yml` and `streamlit_docs/app.py` stay as they are.

## Studio change request

**Ownership conflict.** Tidymodels Studio owns `react-dashboard/`, including `react-dashboard/deploy/Dockerfile` and `react-dashboard/Dockerfile`. Sprint M adds `py_skills_ai`, and both images copy every `py_*` package with an explicit `COPY` line. The two architecture tests fail closed when a package is missing. This sprint must not edit `react-dashboard/` to make those tests pass, and it must not leave pytest red for a file this repo is not allowed to change.

**Pending exception, in this repo, owned by the M2 lead.** Both tests subtract one named set before the "every package is copied" assertion:

```python
STUDIO_PENDING_COPY = frozenset({"py_skills_ai"})
```

`tests/test_architecture/test_deploy_manifest.py` uses the missing set `repo_pkgs - copied - STUDIO_PENDING_COPY`. `tests/test_architecture/test_package_list_drift.py` uses `(PACKAGES - STUDIO_PENDING_COPY) <= copied`. The assertion message points at this section. The set is exactly `py_skills_ai`. Remove the set in a later commit, after Studio has landed both COPY lines and AC-S1 exits 0. Do not add other packages to it.

**What Studio changes.** Two Dockerfiles, two syntaxes. The deploy test matches `^COPY (py_[a-z_]+)/`. The root-image test matches `^COPY (py_[a-z_]+) ` with a space.

In `react-dashboard/deploy/Dockerfile`, after the existing `COPY py_signals/ ./py_signals/` line:

```dockerfile
COPY py_skills_ai/ ./py_skills_ai/
```

In `react-dashboard/Dockerfile`, after the existing `COPY py_signals /tmp/pytm-src/py_signals` line:

```dockerfile
COPY py_skills_ai /tmp/pytm-src/py_skills_ai
```

**Acceptance test.** `python .claude/specs/mcp-skills-textbook/ac_checks/ac_s1_studio_copy.py` exits 0 only when both lines are present. It prints that it is not a merge gate. On this baseline it exits 1. It still exits 1 at the end of M3. This repository's merge bar is AC-M1-1 through AC-M3-2, the guards, and the full gate. It is not AC-S1.

## Full gate

Run on Python 3.12 and Python 3.10, after M3, against this baseline.

- `black==26.10.1`, line length 100, on the same package list CI already checks, plus `py_skills_ai` and `tests`. `py_signals` stays excluded.
- `flake8 py_hardhat py_parsnip py_recipes py_workflows py_rsample py_yardstick py_tune py_workflowsets --count --select=E9,F63,F7,F82 --show-source --statistics` with no new findings. The flake8 scope does not grow.
- `mypy py_hardhat py_parsnip --ignore-missing-imports` with no new errors. Baseline is 62 errors on 3.12 and 60 errors on 3.10. M-0 does not re-measure that baseline.
- Full `pytest` with zero new failures against main. The known noise listed under Guards is the baseline, not a regression.

M1 records the 3.12 and 3.10 pytest result before its first test commit, the same way the optimize spec required a baseline before W1 tests.

## Open decisions

Resolved 2026-11-12 by Helwyr55. The check scripts encode these answers.

1. **Shortlist length.** Approved: 5. The fifth tool is `forecast_table_model`, calling `py_workflows.forecast_table`.
2. **`multi_predict` clone.** Approved: in scope, if the registered object's identity is unchanged and the value list is capped at 20 before the call.
3. **Which tool carries the App.** Approved: `tidy_model` only. The other reader tools stay markdown.
4. **Broken nav targets.** Approved: copy `subject-matter-gaps.md` and the two quickstart pages from `textbook/textbook/` into `textbook-site/docs/`. Keep the nav entries from #426. This is M3.
5. **Studio COPY lines.** Approved: `STUDIO_PENDING_COPY = frozenset({"py_skills_ai"})` so this repo's pytest stays green, and AC-S1 stays a Studio test rather than a merge gate. This is M2. M1 does not edit `react-dashboard/`.
6. **Where `py_skills_ai` is taught.** Approved: a section in chapter 37 and a section in chapter 48. No new chapter number. Chapter 90 remains the external `pytidymodels-skills-standalone` repository at `4c363bf`. This is M3.
