# SW3 ledger: py_story

Branch: `submodule-swarm/sw3-story`
Base: `origin/main` at `3ae628157` (`fix(ci): mypy, dashboard pytest, interpret install and optional-dep test skips (#606)`)
Ownership: `py_story/**`, `tests/test_story/**`, this file, `docs/reviews/2026-12-submodule-swarm/sw3-textbook-impact.md`

Credences are a working heuristic, not calibrated probabilities. The word after each number is how sure that number is (low / medium / high). A "this is fine" prior stays capped at 0.75. New hypotheses start at 0.25 or lower.

Package on this base: 36 Python files under `py_story` (13,940 lines by `wc -l`), 19 `tests/test_story/test_*.py` files. Visualisations 5,516 lines. `py_story/dash` 531 lines. `py_visualize` 33,789 lines, of which `py_visualize/dash` is 27,260.

## Status

Phase 0 written before any read of `py_story`. Phases 1 and 2 are done. No library fix has been written yet. This commit is the pre-fix ledger.

Implementation order, if the line budget holds: C1 (number tokens), C2 (HTML escaping), C34 (sensitivity notes plus a JSON record). Everything else is culled or deferred.

## Phase 0 priors

Written before opening `py_story`. Grounding at that point was the brief, `CLAUDE.md`, and `origin/main` at the SHA above.

| # | Prior | Credence | Confidence in the number |
|---|---|---|---|
| P1 | The narrative guard misses at least one way a number in generated text can disagree with the fitted data | 0.40 | medium |
| P2 | `py_story` analysis calls to `py_sensitivity` use a keyword or default that changed in #495 / #519 / #520 | 0.35 | low |
| P3 | Exports (HTML / PDF / PPTX) have untested failure modes (missing optional dependency, empty story) | 0.55 | medium |
| P4 | Visualisation functions in `py_story` duplicate plot code available in `py_visualize` (residuals, importance, comparison) | 0.60 | medium |
| P5 | `py_story` makes no network call unless an LLM client is passed explicitly | 0.70 | medium (capped: "this is fine") |
| P6 | Importing `py_story` pulls `py_visualize` at import time, so the theme import plus the dash callback that imports `ModelStory` can fail a clean import | 0.25 | low (own prior) |
| P7 | There is no machine-readable story export, so a caller that wants structured claims has to parse prose | 0.25 | low (own prior) |

## Prior updates

Grades: Strong = ran it. Moderate = direct reading of the code. Weak = names, sizes, plausibility. Moderate moves a credence by 0.3 at most. Weak by 0.1 at most.

| # | Claim | Prior | Posterior | Evidence | Disconfirming search |
|---|---|---|---|---|---|
| P1 | Guard misses a disagreeing number | 0.40 | **0.88** | **Strong.** Loaded `narrative_guard.py` with `importlib` (no pandas) and called `check_enhanced_narrative`. Source `R-squared 0.82.` rewritten as `R-squared .99.` returned `ok=True`, `new_numbers=[]`. Source `RMSE 1.25.` rewritten as `RMSE 1.25e3.` returned `ok=True`. Source `change of -0.5.` rewritten as `change of -.9.` returned `ok=True`. Source `range 5-10 and 0.82.` rewritten as `range 5-10 and .99.` returned `ok=True`. `extract_numbers('.99 and 1.25e3 and -.9 and 1_250')` returned only `{'1.25': '1.25', '1.0': '1'}`. | Chapter 75 already names two misses (spelled numbers such as "ninety percent", and dropped qualifiers). Those are real, and they are not the ones above. The regex holes are not in that section. Comma grouping still matches: `1,250.50` vs `1250.5` was `ok=True`. List markers `1. x1` stayed `ok=True`. |
| P2 | Sensitivity keywords drifted | 0.35 | **0.08** | **Moderate.** Five call sites (`importance.py` pfi, `relationships.py` pdp/ice/ale, `ale_curves.py` ale). Keywords that are not dispatcher arguments: `grid_resolution` (pdp, ice), `n_bins` (both ale calls), `min_samples_per_bin` (ale_curves only). `allowed_method_kwargs` in `py_sensitivity/core.py` unions the engine signature with `_SHARED_BAG_KWARGS` (`grid_resolution`, `n_bins`, `n_trajectories`, `shock_pct`). `min_samples_per_bin` is a named parameter of `py_sensitivity/engines/ale.py`. `caveats`, `exclude_features`, `exclude_deterministic`, `n_repeats`, `sample_size`, `random_state`, `target` are parameters of `sensitivity()` itself. No call passes a key outside that set. Move capped at 0.3 for a reading. A live `sensitivity()` call is still owed in Phase 4; if it raises `SensitivityError`, this posterior goes back up. | Searched the five calls for a keyword absent from `sensitivity()` / `allowed_method_kwargs`. Found none. |
| P3 | Export failure modes untested | 0.55 | **0.28** | **Moderate.** PDF without weasyprint warns and writes HTML: `tests/test_story/test_design_calls.py` `test_g17_generate_pdf_report_warns_and_returns_the_written_path` and `test_variable_report.py`. Offline HTML inlines plotly.js: `test_g47_offline_report_inlines_plotly`. PPTX without `python-pptx` raises `ImportError` naming the package (`pptx_report.py` lines 53-59). That raise is the docstring, and no test locks it. `weasyprint` and `pptx` are both absent in this environment (`importlib.util.find_spec` is false). | The named "missing dependency" path for PDF is tested. The untested piece that is still a defect is HTML injection, scored as H1, not as this prior. |
| P4 | Plot helpers duplicate `py_visualize` | 0.60 | **0.72** | **Moderate.** Residuals: `py_story/visualizations/residual_plots.py` (838 lines) takes an outputs frame (`plot_residuals_vs_fitted`, `plot_qq`, `plot_residual_histogram`, `plot_scale_location`, `plot_residual_diagnostics_panel`). `py_visualize/residuals.py` `plot_residuals` (960 lines in that file) takes a fit and `plot_type`. Comparison: `plot_model_metrics_comparison` takes `dict[model_id, stats]`; `py_visualize/comparison.py` `plot_model_comparison` takes a list of stats frames. Importance: `plot_importance` exists only under `py_story` (no `def plot_importance` under `py_visualize`). Themes: `py_story/visualizations/themes.py` already re-exports `py_visualize.themes`. | Searched `py_visualize` for `plot_importance` and found no definition. The overlap is the job (residuals, comparison), not a copy of the same function. |
| P5 | No network call unless an LLM client is passed | 0.70 | **0.75** | **Moderate, then capped.** `rg` for `socket`, `urlopen`, `requests.`, `httpx` under `py_story` matched nothing. The only client constructors are `openai.OpenAI` and `anthropic.Anthropic` inside `NarrativeEnhancer._init_client` when `backend` is set. HTML reports embed `<script src="https://cdn.plot.ly/plotly-2.26.0.min.js">` (`html_report.py`). That is a URL in a file, fetched by a browser later. `offline=True` replaces it, and `test_g47` locks both sides. Cap on a "this is fine" claim stays 0.75. | A Python socket monkeypatch has not been run yet (no project env at review time). Phase 4 runs it. The CDN tag is the disconfirming observation for "no network anywhere", and it is not a call this process makes. |
| P6 | Import cycle on `import py_story` | 0.25 | **0.06** | **Moderate.** `py_story/__init__.py` imports `story`, `narrative`, `variable_report`. It does not import `visualizations`. `py_visualize/__init__.py` does not import `dash`; `create_dashboard` imports `py_visualize.dash.app` only when called. `model_comparison_cb.py` imports `ModelStory` at module level, and that module loads with the dash app, not with `import py_story`. `themes.py` imports `py_visualize.themes` when visualisations are imported. One direction at a time. | Looked for `py_visualize` imported from `py_story/__init__.py`. It is not. |
| P7 | No machine-readable story export | 0.25 | **0.55** | **Moderate.** `rg` for `json` / `to_dict` / `as_dict` under `py_story` hits counterfactual rows and a VIF frame, not a story record. `py_story/__all__` is `ModelStory`, `StorySet`, `FeatureNarrator`, `ModelNarrator`, `variable_report`, `variable_reports`. `py_mcp/tools/advanced.py` builds a markdown string from `analyze_importance` / `analyze_relationships` / `distinguish_causal_predictive`. Move capped at +0.3. | Searched `py_story/export` for a JSON writer. The package exports HTML, PDF, and PPTX only. |
| H1 | HTML export inserts narrative and feature text as raw markup | 0.25 | **0.90** | **Strong.** Executed the real `_format_narrative_to_html` and `_create_feature_stories_html` (AST extract, annotations stripped, no pandas). Input `RMSE < 0.5.\n\n<script>alert(1)</script>` rendered as `<p><script>alert(1)</script></p>` (`RAW_SCRIPT True`). Feature `a<b>` with body `<img src=x onerror=alert(1)>` rendered the img tag and `data-feature="a<b>"`. | Searched `html_report.py` for `html.escape`. No matches. |

P2's live call and P5's socket check stay open until Phase 4. If both pass, the posteriors above stand.

## Surviving change set ranked by fitness

`fitness = 1.2*F1 + 1.2*F2 + 1.0*F3 + 0.8*F4 - 2*blast - 1*gap + 1.5*realised`

Axes 0 to 5. Blast 0 to 5 (a public name starts at 3). Gap 0 to 5 (0 = Strong). Realised 0 to 5.

### Gen 0 seeds

One line each. Claim, axis, seed.

| Id | Claim | Axis | Seed |
|---|---|---|---|
| C1 | Leading-dot, scientific notation, and `1_250` are not the values they spell, so the guard accepts a different figure when the mantissa or the leading digit is already in the source | F1 | prior P1, and the run above |
| C2 | HTML report builders splice narratives, feature names, and recommendations in as markup | F2 | prior P3, then H1 |
| C3 | A caller cannot get a JSON record of the story; MCP rebuilds markdown | F4 | prior P7, absence |
| C4 | Story analysis passes `caveats=False`, so correlation and small-sample notes from `sensitivity_caveats` never reach a report | F2 | absence, plus `caveats.py` (read only) and the five call sites |
| C5 | Replace residual plots with a call to `py_visualize.plot_residuals` | F3 | prior P4 |
| C6 | Make PPTX fall back to a warning the way PDF does | F2 | prior P3, lineage of G17 |
| C7 | Add a story for a signals result | F4 | absence |
| C8 | Add a story for a backtest result | F4 | absence |
| C9 | Add an optimisation-result story ("why this decision") | F4 | absence; `py_optimize` is not owned here |
| C10 | Parse spelled numbers ("ninety percent") | F2 | chapter 75, "What the guard misses" |
| C11 | Turn `caveats=True` on the five `sensitivity()` calls | F2 | same root as C4, wider |
| C12 | Sensitivity keywords are wrong and must be renamed | F1 | prior P2 |
| C13 | `import py_story` cycles with `py_visualize` and needs a shim | F1 | prior P6 |
| C14 | Block sockets inside story import and guard checks | F2 | prior P5 |
| C15 | Empty-story HTML/PPTX crashes | F1 | prior P3 |
| C16 | Delegate `plot_model_metrics_comparison` to `plot_model_comparison` | F3 | prior P4 |

Gen 0 fitness (arithmetic):

- C1: F1=5, F2=4, F3=1, F4=1, blast=3 (public `check_enhanced_narrative`), gap=0, realised=5. `6.0+4.8+1.0+0.8 - 6 - 0 + 7.5 = 14.1`
- C2: F1=3, F2=5, F3=1, F4=1, blast=2 (HTML text changes; plain names stay plain), gap=0, realised=5. `3.6+6.0+1.0+0.8 - 4 - 0 + 7.5 = 14.9`
- C3: F1=2, F2=2, F3=1, F4=4, blast=2, gap=2, realised=2. `2.4+2.4+1.0+3.2 - 4 - 2 + 3.0 = 6.0`
- C4: F1=2, F2=4, F3=1, F4=3, blast=2, gap=1, realised=3. `2.4+4.8+1.0+2.4 - 4 - 1 + 4.5 = 10.1`
- C5: F1=1, F2=1, F3=3, F4=0, blast=4, gap=2, realised=1. `1.2+1.2+3.0+0 - 8 - 2 + 1.5 = -3.1`
- C6: F1=1, F2=2, F3=1, F4=2, blast=3, gap=1, realised=1. `1.2+2.4+1.0+1.6 - 6 - 1 + 1.5 = 0.7`
- C7: F1=1, F2=1, F3=0, F4=4, blast=5, gap=4, realised=1. `1.2+1.2+0+3.2 - 10 - 4 + 1.5 = -7.1`
- C8: same shape as C7. `-7.1`
- C9: F1=1, F2=1, F3=0, F4=3, blast=5, gap=4, realised=1. `1.2+1.2+0+2.4 - 10 - 4 + 1.5 = -7.9`
- C10: F1=2, F2=2, F3=0, F4=1, blast=3, gap=3, realised=1. `2.4+2.4+0+0.8 - 6 - 3 + 1.5 = -1.9`
- C11: F1=1, F2=3, F3=0, F4=1, blast=4, gap=2, realised=2. `1.2+3.6+0+0.8 - 8 - 2 + 3.0 = -1.4`
- C12: F1=1, F2=1, F3=0, F4=0, blast=3, gap=2, realised=0. `1.2+1.2+0+0 - 6 - 2 + 0 = -5.6`
- C13: F1=1, F2=1, F3=1, F4=0, blast=3, gap=2, realised=0. `1.2+1.2+1.0+0 - 6 - 2 + 0 = -4.6`
- C14: F1=1, F2=2, F3=0, F4=0, blast=2, gap=2, realised=0. `1.2+2.4+0+0 - 4 - 2 + 0 = -2.4` (the grep already shows no socket use; a test of that would pass on unchanged code)
- C15: not scored as a defect until a run shows a crash. Placeholder fitness 0, gap 4. Drop unless Phase 4 reproduces a crash.
- C16: F1=1, F2=1, F3=3, F4=0, blast=4, gap=2, realised=1. `1.2+1.2+3.0+0 - 8 - 2 + 1.5 = -3.1`

Median of the sixteen scores: the ordered list is 14.9, 14.1, 10.1, 6.0, 0.7, 0, -1.4, -1.9, -2.4, -3.1, -3.1, -4.6, -5.6, -7.1, -7.1, -7.9. Median sits between 0 and -1.4, so the cutoff is 0. Survivors above the cutoff: C2, C1, C4, C3, C6. Elitism keeps the best on each axis even below the cutoff. Best F3 is C5 and C16 at 3, both below the cutoff. The rule asks for at least two F3 survivors or deliberate omissions. C6 is a behaviour change to a documented `ImportError` (chapter 75 tells the reader PPTX needs `python-pptx` and that there is no `export_pptx` method). Kept as an omission, not a change.

### Gen 1 (narrower)

- C1a: fix only the token grammar (leading dot, exponent, underscore groups of three). Do not parse words. Do not treat `82%` as `0.82` (chapter 75 says that refusal is on purpose).
- C2a: escape text nodes and attributes in `html_report.py` only. Do not HTML-escape PPTX text frames (that would show entities in the deck).
- C4a: a method that calls `sensitivity_caveats` on `self.data`. Leave the five `sensitivity(..., caveats=False)` calls alone so a long importance run does not grow a quadratic scan.
- C3a: `story_to_dict` / `generate_json_report` / `ModelStory.export_json`. No figures in the record.
- C6 dropped at this generation: the raise is the contract. A test that expects `ImportError` would pass on unchanged code.

### Gen 2 (crossover)

C3 and C4 share a reader. Merged as **C34**: `ModelStory.sensitivity_caveats()` is the reader; the HTML report prints its messages; the JSON record includes the same list. C1 and C2 stay separate. Nothing in Gen 2 beat C2's 14.9, so the loop stops.

Merged C34 fitness: F1=3, F2=4, F3=2, F4=4, blast=3 (new public method and export names), gap=1, realised=3. `3.6+4.8+2.0+3.2 - 6 - 1 + 4.5 = 11.1`

### Ranked set to implement

1. **C2a, fitness 14.9.** Escape narratives, feature names, recommendations, the title, and the target meta attribute in the HTML report. Whitelist the importance CSS class (`critical` / `moderate` / `minor`). Drop the HTML comment that repeats the raw feature name (a `-->` in the name closes it).
2. **C1a, fitness 14.1.** Teach `extract_numbers` / `_negative_keys` to read `.99`, `1.25e3`, `1.25e-3`, `-.9`, and `1_250` as the floats they spell. Keep the sign check. Keep rejecting `82%` when the source says `0.82`.
3. **C34, fitness 11.1.** `ModelStory.sensitivity_caveats()`, the same notes in the HTML report, and `story_to_dict` / `generate_json_report` / `ModelStory.export_json`.

Stop if library diff passes about 600 lines. C34 is the one to defer if the first two run long.

## Culled candidates

| Id | Why it stopped |
|---|---|
| C5, C16 | Fitness about -3. Signatures differ (frame vs fit, dict vs list). Replacing one would break callers. Deliberate omission: tabulate the overlap, do not delegate. Themes already delegate. |
| C6 | PDF fallback is done (G17). PPTX raising `ImportError` is what the module docstring and chapter 75 say. Changing it would surprise callers who catch `ImportError`. |
| C7, C8 | A signals story or a backtest story needs types this package does not own. Out of scope for SW3. Recorded for a later workstream. |
| C9 | An optimisation story needs hooks on `py_optimize` results. That package is WS1 / SW10 territory. Need recorded, not built. |
| C10 | Chapter 75 already tells the reader that "ninety percent" is invisible, and that this is deliberate. A word list false-fires on "one". |
| C11 | Wider than C4a and slower. The scan stays opt-in. |
| C12 | No illegal keyword on the five calls. A test that only restates the allow-list would pass today. |
| C13 | `import py_story` does not import `py_visualize`. No shim. |
| C14 | No socket use found. A regression test would pass on unchanged code, so it is not a defect fix. Phase 4 still runs the monkeypatch and writes the result here. |
| C15 | Not reproduced. Revisit only if a real empty export raises during Phase 4. |

## Calibration statement

Phase 4 checks, after the three changes:

| Posterior | Falsifier | What the check did |
|---|---|---|
| P1 at 0.88, the old guard missed spellings | Those spellings were already rejected | Before the edit, `.99`, `1.25e3` against a source of `1.25`, `-.9`, and `1_250` against a source of `1` were accepted (`pytest` 12 failed, including those five guard tests). After the edit they are rejected, and `1250` vs `1.25e3` is accepted. Spelled "ninety" is still accepted. The prior holds for the code that was reviewed. |
| P2 at 0.08, keywords are legal | A live `sensitivity()` call raises `SensitivityError` | **Strong.** `story_to_dict` on a 40-row `linear_reg` fell through SHAP (not installed) into permutation importance, which calls `sensitivity(method="pfi", ...)`. The test passed. Notes came back for `pfi`, `pdp`, and `ale`. Posterior stays 0.08. Least-confident item in the review, and the live call did not revive it. |
| P5 at 0.75, no socket unless a client is passed | Patching `socket.create_connection` and `socket.socket.connect` to raise, then running the guard and `NarrativeEnhancer(backend=None)` | **Strong.** Both ran. The guard rejected `1.25` rewritten as `1.25e3`. The enhancer returned the source. No `Boom` from the patch. The CDN URL is still written into online HTML. That is a browser fetch, and `offline=True` is already tested by `test_g47`. Cap stays 0.75. |
| H1 at 0.90, raw HTML | The builders already escaped `<script>` | Before the edit the real `_format_narrative_to_html` emitted `<script>`. After it, the same input is `&lt;script&gt;`. |

`pytest tests/test_story -q`: 475 passed, 73 skipped, in 25.91s. Skips are pre-existing placeholders plus missing `shap`, `pptx`, `weasyprint`, and NetworkX. `pytest tests/test_architecture -q`: 309 passed, 3 skipped, after `fastapi`, `pydantic-settings`, `hypothesis`, and `mapie` were installed in the local env. `tests/test_architecture/test_dependencies.py` and `test_signals_layer.py`: 52 passed. `black --check py_story` with black 26.10.1: unchanged. `mypy` on `py_story/export/json_report.py` and `py_story/llm/narrative_guard.py`: no errors. `mkdocs build --strict --config-file textbook/mkdocs.yml`: built in 25.20s. `ruff check py_story` with no project config reports 853 findings. That is the default ruleset on the existing package. CI lints with black and with flake8 `E9,F63,F7,F82` on other packages, not ruff on `py_story`.

What was seen: the false accepts, the raw tags, the permutation call, the socket patch, the test counts. What was inferred: plot functions were not executed side by side, so the overlap table is from signatures and line counts, not from a pixel diff. Least-confident finding: P2. The starting priors were not uniformly confirmed. P1, P4, and P7 got stronger. P2, P3, P5, and P6 got weaker. H1 was new and was the HTML defect.
