# Filofax projects, part 2: design memos

2026-12-02. Branch `filofax/pt2-design-docs-2026-12-02`, cut from `origin/main` at `3d786655` (after `git fetch origin main`; local `main` had been two commits behind). Markdown only. No code, notebooks, `react-dashboard/` edits, or dependency changes.

## What changed

| File | Inbox | Decision the memo asks for |
| --- | --- | --- |
| `docs/design/consulting-and-monetisation.md` | `piacb844dfb4ee7b7c14394e4` | Paid implementation against the current MIT library. Publishing and relicensing are separate. No rates, no clients. |
| `docs/design/pypricing-bayesian-elasticity.md` | `cmtwlzzp20015f0v5czoi3xoi` | Use the existing log-log hierarchical fit, raw-price elasticity check, and `optimize_inputs`. Do not open a second repository until a client boundary requires it. |
| `docs/design/plotly-dash-review.md` | `pi6d429f205dc19242d755fc5` | Keep the optional Dash viewer and add no features. Do not merge it into the React studio. Do not retire it in this round. |
| `docs/design/tabular-foundation-models.md` | `piea9684bb787f0135e2e232b` | R20 still excludes TabPFN. Chronos is already `chronos_reg`. Leave SAINT, TabICL, ResNet, AutoInt, and RLN deferred. |

Each memo ends with `## Decisions needed from the user`.

## Per-item prior to posterior

Scores stay ordinal 1–5. Confidence is a word. EV = V × F / E. The deliverable for every row is a memo, so effort fell once a reading of the tree was enough and no package had to be built. Nothing was skipped: the last item's memo is still required, and its build recommendation is to stop.

| Inbox | Item | Prior V/E/F (EV) | Posterior V/E/F (EV) | Because | Confidence |
| --- | --- | --- | --- | --- | --- |
| `piacb844dfb4ee7b7c14394e4` | Consulting and monetisation | 3/2/3 (4.5) | 2/1/4 (8 for the memo; the public funnel itself is F2) | No consulting document in the tree. `gh repo view` reports the GitHub repo private. `https://pypi.org/pypi/py-tidymodels/json` returned 404. MIT in `LICENSE` allows paid work for people who receive a copy. A public consulting site has no distribution channel on these facts, so value of a launch drops and the memo is the cheap route. | Medium on the business value. High on private repo, PyPI 404, and the absence of a consulting doc. |
| `cmtwlzzp20015f0v5czoi3xoi` | Bayesian price elasticity | 3/3/4 (4.0) | 3/2/5 (7.5 for the memo) | `py_bayes` hierarchical and plain PyMC linear engines, `py_sensitivity` `run_elasticity`, `dynamic_reg`, and `optimize_inputs` are in the tree. No `pypricing` package. Chapter 63 is PDP/ICE/ALE. The elasticity reader is chapter 64 and `scenario.py`. Design inside this repo is enough. A new estimator would be the old E3. | High that the pieces exist. Medium that a pricing product is wanted. |
| `pi6d429f205dc19242d755fc5` | Plotly Dash review | 2/2/4 (4.0) | 2/1/5 (10 for the memo) | `py_visualize/dash/` is a four-tab viewer on `extract_outputs()`, extra `dash>=2.14.0`, lazy import, tests under `tests/test_visualize/`. Comparison callback is 7,038 lines. React is the main UI in `README.md` and `CLAUDE.md`. Footer still points at `https://github.com/your-repo/py-tidymodels`. | High. |
| `piea9684bb787f0135e2e232b` | Tabular foundation models | 2/4/4 (2.0) | 1/1/5 (5 for the memo; the build stays L and is not recommended) | `use-case-coverage.md` still says R20 TabPFN, user-excluded, and there is no TabPFN wrapper. `chronos_reg` already exists, so the October gap review is stale on Chronos. TabPFN weights for 2.5 through 3.5 are non-commercial on https://docs.priorlabs.ai/models. SAINT's GitHub repo is archived. Building a wrapper would spend the old E4 for a lower value. | High on Chronos and on the R20 sentence. Medium on the weight-licence reading (models page and repo `LICENSE`, not a legal opinion). |

Re-rank after each memo: consulting stayed first because the private-repo fact changed the offer, not the need for a decision. Pricing stayed second because the library already answers the technical question and the remaining choice is the repository home. Dash stayed third because the inventory was a file reading. Foundation models stayed last, and the posterior says do not build. Marginal value of code on that item is low, so this pass stopped at the memo.

## Assumptions taken

- `pypricing-home`: design inside py-tidymodels2. Taken. The memo still lists a standalone repository that depends on this package and does not copy engines, and the trade-off (separate licence and client boundary, against a pin and a second test suite). If the assumption is wrong, choose the standalone home in decision 2 of that memo. The API sketch does not change.
- `tfm-exclusion`: R20 still stands. Taken. The memo's recommendation is to leave TabPFN out. If the assumption is wrong, the recommendation changes to an optional extra, off `[all]`, weights not MIT, no download on import, dashboard unchanged, and still no SAINT/ResNet/AutoInt/RLN port. Both branches are in the memo.
- One author on `pyproject.toml` means one maintainer's capacity. Labelled assumption in the consulting memo. Capacity beyond that name was not verified.
- The ordinary reading of `LICENSE` is that a later licence edit does not rewrite copies already given out. Labelled as that reading, not a legal opinion.
- `CLAUDE.md`'s React tab list was used for overlap. `react-dashboard/` was not re-read and was not edited.
- Hugging Face Space visibility and cost were not checked. `TODO.md` and the deploy READMEs are repository statements only.
- Chronos Hub model-card licence, TabICL Hub weight terms, and the full text of each TabPFN weight licence were not re-read. The memos cite the pages that were fetched.

## Commands run, with results

```text
git fetch origin main
# 1bd554c5..3d786655  main -> origin/main

git checkout -b filofax/pt2-design-docs-2026-12-02 origin/main
# HEAD 3d786655 style(tests): black-format eight test_signals files (#601)

git branch --unset-upstream
# so a bare push cannot follow the origin/main upstream this branch inherited

gh repo view m-deane/py-tidymodels2 --json visibility,isPrivate,licenseInfo
# visibility PRIVATE, isPrivate true, license MIT

# https://pypi.org/pypi/py-tidymodels/json
# fetch returned page_not_found, status 404

wc -l py_visualize/dash/callbacks/*.py py_visualize/dash/layouts/*.py py_visualize/dash/components/*.py
# model_comparison_cb.py 7038; layouts/model_comparison.py 2780; total of those globs 21566

git diff --check
# exit 0

python3 structural check (headings and required phrases)
# four memos, each last heading '## Decisions needed from the user'
# STRUCTURAL PASS

git add docs/design/*.md && git diff --cached --check
# exit 0, printed CACHED_CHECK_PASS
```

Applicable CI lint for these paths: `.github/workflows/test.yml` runs `black --check` on the `py_*` packages and `tests/`. It does not list `docs/`. There is no markdown lint job in that workflow (search for `markdown` under `.github/workflows` found none). `docs/design/` is not pulled into a Sphinx toctree by a search for `docs/design` under `docs/`. Pytest was not run. No test file collects these markdown paths, and the full gate is the wrong check for a docs-only change. The checks that apply to these files are `git diff --cached --check` (exit 0) and the structural heading check (PASS).

No new dependencies.

## Open questions for Matthew

1. Consulting: accept paid implementation on the current library, and leave a rate unset until you set one? Should the GitHub repository stay private?
2. Pricing: in-repo recipe, or a standalone repository that only depends on this package? Is any series you care about a demand equation?
3. Dash: accept keep-and-freeze? Is `create_dashboard` used in a notebook outside this tree?
4. Tabular models: does R20 still exclude TabPFN? If you have reversed it, do you accept an optional extra whose weights are not MIT?
