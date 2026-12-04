# Textbook: decisions needed before more work

Date: 2026-11-15. Branch checked: `evo/evo-notes-2026-11-w3/base`.

This note covers the textbook items that were left unchanged because each one needs a choice from you first. Every path below was opened or listed in the repository on the date above. Paths are relative to the repository root.

Summary of the decisions:

| # | Item | Decision you have to make |
|---|------|---------------------------|
| 1 | "Redo py-tidymodels whiteboard" | Which artefact is the whiteboard, and what is wrong with it |
| 2 | Missing figure generators | Whether to rebuild the lost Style A generator scripts |
| 3 | Voice pass beyond the chapters | Which non-chapter pages get the pass |
| 4 | Chapter 105 registration | Whether chapter 105 goes on the deployed textbook |
| 5 | Chapters with one figure | Whether one figure per chapter is enough |
| 6 | New py_signals chapters | Which new topics, if any |

---

## 1. "Redo py-tidymodels whiteboard"

### What exists today

No file or page in the repository is called "the py-tidymodels whiteboard". The word appears in two places, both about a figure style:

- `textbook/textbook/CHAPTER_ASSETS.md` line 15: "Canonical whiteboard figures from the native DDODS API".
- `textbook/textbook/visual-atlas.md` line 9: "Style A canonical whiteboard".

So "whiteboard" in this repository means the Style A figure family: flat diagrams with gray hairlines and pastel boxes. The pieces are:

- 59 image files in `textbook/textbook/images/style-a/` (for example `sa_ch01_eight_layers.png`, `sa_ch03_mold_forge.png`).
- The drawing library `textbook/ddods_styling_guide/graphics/ddods_figures.py` (`flow_diagram`, `comparison`, `partition_bars`, `width_comparison`, `transformation`).
- A command-line wrapper, `textbook/ddods_styling_guide/cli.py`, with subcommands `preview`, `flow`, `comparison`, `partition`, `width`, `transform` and `code`. `tests/test_textbook/test_ddods_cli.py` covers it.
- The style rules in `textbook/ddods_styling_guide/STYLE_A_CANON.md` and `STYLING_GUIDE.md`.
- The index of figures in `textbook/textbook/CHAPTER_ASSETS.md`.

Four existing figures could each be read as "the" overview of py-tidymodels:

| Figure | Used in | What it shows |
|--------|---------|---------------|
| `textbook/textbook/images/visual_pipeline_carousel.png` | `index.md` line 7, `visual-atlas.md` line 25, chapter 7 line 46 | The modeling story in seven beats: Hook, Problem, Shift, System, Tune, Forecast, Proof |
| `textbook/textbook/images/style-a/sa_ch01_eight_layers.png` | chapter 1 line 52 | The layer stack in Style A |
| `textbook/textbook/images/ch37_eight_layer_stack.png` | chapter 37 line 17 | The dependency direction from `py_core` up to workflowsets |
| `textbook/textbook/images/ch01_package_dependency_map.png` | chapter 1 line 48 | Packages grouped into four tiers |

One of these is out of date against the project's own description. The caption on `ch01_package_dependency_map.png` names four tiers (Foundation, Processing, Orchestration and so on), while the root `CLAUDE.md` describes eight layers plus `py_core` and about a dozen advanced packages (`py_signals`, `py_optimize`, `py_sensitivity`, `py_skills_ai` and others). Chapter 1 shows this figure and `sa_ch01_eight_layers.png` four lines apart, so the reader meets two different pictures of the same structure.

### Options

**A. Redraw one overview figure.** Pick one of the four figures above (or commission a new one), redraw it in Style A through `ddods_figures.py`, and replace the old file under the same name so every page that embeds it picks it up.
- For: small, reviewable in one sitting, no chapter text changes.
- Against: it only helps if the note meant a single picture. It needs a generator script first (see item 2).

**B. Redraw the whole Style A family.** Regenerate all 59 files in `images/style-a/` to one updated look.
- For: one consistent look across the book.
- Against: large. The scripts that drew these files are gone (item 2), so this means rewriting each figure's content by reading the existing image. The note does not say what is wrong with the current look, so there is no brief to redraw to.

**C. Make one new "whole library" whiteboard.** A single new Style A figure showing layers 0 to 8 and the advanced packages around them, placed on `textbook/textbook/index.md` and chapter 1. Retire `ch01_package_dependency_map.png` at the same time, since it is the out-of-date one.
- For: fixes the one observable defect (two conflicting structure pictures in chapter 1) and gives the home page a current map.
- Against: it is a guess at what the note meant. The seven-beat carousel on the home page would then sit next to a second overview.

**D. Leave it.** Treat the note as too vague to act on.

### Recommendation

Option C, but only after you confirm the target. It is the only option that repairs something I can point at in the repository, and it stays small. If the note meant the carousel or the whole family, say so and the plan changes to A or B.

### Decision

1. Which artefact did the note mean: the Style A family, the seven-beat carousel, the layer stack, the package map, or something outside this repository (a FigJam, Excalidraw or tldraw board, for example)?
2. What is wrong with it: out-of-date content, the look, or the layout?

---

## 2. The Style A generator scripts are missing

This turned up while checking item 1 and it limits every option there.

### What exists today

`textbook/textbook/CHAPTER_ASSETS.md` tells the reader to regenerate figures with eight scripts that are absent from the repository:

| Line in `CHAPTER_ASSETS.md` | Script it names | Status |
|---|---|---|
| 18 | `textbook/scripts/generate_style_a_chapter_figures.py` | absent |
| 45 | `textbook/scripts/generate_g5_subject_figures.py` | absent |
| 176 | `textbook/scripts/generate_g1_operator_hub_figures.py` | absent |
| 95 to 101 | `generate_g2_figures.py`, `generate_g3_figures.py`, `generate_g4_figures.py`, `generate_visual_upgrade_figures.py`, `generate_wave_c_figures.py` | absent |

`textbook/scripts/` holds 14 files; none of the eight is among them, and `git log --all` shows no commit that ever contained the three I checked by name (`generate_style_a_chapter_figures.py`, `generate_g5_subject_figures.py`, `generate_visual_upgrade_figures.py`). The images they produced are committed; the code that drew them is lost.

One knock-on effect: `textbook/scripts/generate_quickstart_figures.py` line 22 imports from `generate_wave_c_figures`. Importing that module in the project venv raises `ModuleNotFoundError`, so the QuickStart figure script cannot run either.

The drawing library itself is intact. `ddods_figures.py` still exposes the figure functions, and its preview gallery lists 12 working stems.

The scripts for the data plots in chapters 44 to 93 are all present (`generate_ch44_ch48_figures.py` through `generate_part13_story_figures.py`). The gap is limited to the diagram figures.

### Options

**A. Rebuild a generator only for what gets redrawn.** Write a script for the figure or figures chosen in item 1, and correct the matching "Regenerate with" line in `CHAPTER_ASSETS.md`.
- For: smallest change that makes item 1 repeatable.
- Against: the other "Regenerate with" lines stay wrong.

**B. Rebuild one script for all 59 Style A figures.** Recreate each figure's content from the committed image and the tables in `CHAPTER_ASSETS.md`.
- For: the whole family becomes reproducible, and a later restyle becomes a one-line change.
- Against: about 59 figures of manual re-entry. Small pixel differences from the committed files are likely, so every image would need a visual check.

**C. Correct the documentation only.** Edit `CHAPTER_ASSETS.md` to say these figures have no generator and are edited by hand, and fix or remove the broken import in `generate_quickstart_figures.py`.
- For: cheap and honest.
- Against: the figures stay frozen.

### Recommendation

Option A together with the documentation part of C. Rebuild what item 1 needs, and stop `CHAPTER_ASSETS.md` from pointing at files that do not exist. Take option B only if you choose "redraw the whole family" in item 1.

### Decision

Do you have these eight scripts anywhere else (another machine, another branch, the vault)? If yes, committing them is better than any option above. If no, choose A, B or C.

---

## 3. Voice pass beyond the 105 chapters

### What exists today

The chapters under `textbook/textbook/chapters/` are being cleaned in this round (sentence-final "X, not Y." constructions, "This chapter covers" openers, em dashes). The pages around them were left alone. The house linter (`/home/user/p-remarkable/.claude/scripts/voice-lint.py` with `.claude/skills/run-voice-dna/allowlist.txt`) reports many hard findings on them:

| Page | Hard findings reported |
|------|------|
| `textbook/textbook/quickstart/COMPLETE_RECIPE_REFERENCE.md` | 138 |
| `textbook/textbook/visual-atlas.md` | 27 |
| `textbook/textbook/index.md` | 27 |
| `textbook/textbook/CHAPTER_ASSETS.md` and the other guides in `textbook/textbook/quickstart/` (24 files) | 16 or more each |

These counts come from the earlier survey of this cluster; I did not re-run the linter for this note. Many of the hits will be false alarms: the linter flags words inside program output and API names, and the reference guides are mostly tables and code.

A second point of standard: the acceptance tests added for the chapters (`tests/test_textbook/test_acceptance_evo_notes_2026_11_w3_voice.py`) flag every sentence that ends in ", not Y.", including technical contrasts inside notes and table cells. The linter skips blockquotes, so the tests are stricter than the linter (52 sentences against 37).

### Options

**A. Stop at the chapters.** The 105 chapters are the book; the rest is reference material.
- For: no further work, no risk of damaging reference tables.
- Against: `index.md` is the first page a reader sees and it still fails.

**B. Add the reader-facing pages only.** `index.md` and `visual-atlas.md`, plus `quickstart/GETTING_STARTED_GUIDE.md`.
- For: covers the pages people read as prose. Three files.
- Against: the reference guides stay as they are.

**C. Everything under `textbook/textbook/`.** All 24 files in `textbook/textbook/quickstart/` and `CHAPTER_ASSETS.md` as well.
- For: one standard everywhere.
- Against: `CHAPTER_ASSETS.md` is a maintainer's index. `COMPLETE_RECIPE_REFERENCE.md` alone has 138 hits to triage by hand, most of which will be API terms. High effort for little reader benefit.

### Recommendation

Option B. Keep the stricter test standard for chapters, since those tests already exist and will pass once the chapter edits land. For the three extra pages, extend the same tests to cover them so the result holds.

### Decision

1. A, B or C?
2. For the sentence-final ", not Y." rule: keep the strict version (every such sentence, including table cells and notes), or relax to what the linter flags?

---

## 4. Chapter 105 is on one of three textbook surfaces

### What exists today

`textbook/textbook/chapters/105-what-the-skills-can-do.md` exists. Its registration differs by surface:

| Surface | File | Chapter 104 | Chapter 105 |
|---------|------|-------------|-------------|
| MkDocs Material site | `textbook-site/mkdocs.yml` | line 138 | line 152 |
| Older MkDocs build | `textbook/mkdocs.yml` | line 151 | absent |
| Streamlit app (the deployed one) | `streamlit_docs/app.py` | line 373 | absent |

The root `CLAUDE.md` says the Streamlit app is what gets deployed to the HuggingFace Space, so readers of the deployed textbook cannot reach chapter 105.

Only the first surface is guarded. `tests/test_textbook/test_page_presence.py` checks that every page under `textbook-site/docs` appears in the `textbook-site/mkdocs.yml` navigation once. Nothing checks the Streamlit page list or `textbook/mkdocs.yml`, which is how this slipped through.

### Options

**A. Register chapter 105 in both missing places.** Two small edits.
- For: fixes the visible gap today.
- Against: the next new chapter can be missed the same way.

**B. Register it and add a test.** Same edits, plus a test that every file in `textbook/textbook/chapters/` appears in `streamlit_docs/app.py` and `textbook/mkdocs.yml`.
- For: closes the gap for good.
- Against: if any chapter is left off the Streamlit app on purpose, the test needs an exclusion list. I have not checked whether such chapters exist.

**C. Leave it.** Reasonable only if chapter 105 is meant to stay off the deployed app.

### Recommendation

Option B. The change does not reach readers until someone runs `python streamlit_docs/deploy/deploy_to_hf.py`, which stays your call.

### Decision

Is chapter 105 meant to be on the deployed Streamlit textbook? If yes, A or B?

---

## 5. Chapters with a single figure

### What exists today

After this round every chapter has at least one figure. Four long chapters have exactly one (counted today with a search for image tags):

| Chapter | Words | Figures |
|---------|-------|---------|
| `textbook/textbook/chapters/04-the-ames-housing-data.md` | 2,217 | 1 |
| `textbook/textbook/chapters/27-model-storytelling-and-reporting.md` | 4,940 | 1 |
| `textbook/textbook/chapters/31-financial-time-series-analysis.md` | 3,387 | 1 |
| `textbook/textbook/chapters/32-production-workflows.md` | 4,102 | 1 |

`textbook/textbook/chapters/42-approve-gated-operator-sessions.md` documents a retired API. Its old figure, `images/style-a/sa_ch42_approve_gate.png`, is marked "retired" in `CHAPTER_ASSETS.md` with the instruction "Delete or regenerate".

### Options

**A. One figure per chapter is the floor.** Nothing more to do.

**B. Raise these four to three figures each**, as data plots from real library output, drawn by a new script under `textbook/scripts/` and listed in `CHAPTER_ASSETS.md`.
- For: chapters 27, 31 and 32 are long and plot-friendly (a story chart, a returns and volatility series, a monitoring drift chart).
- Against: about eight new figures. Chapter 4 describes a dataset, so its extra plots would be plain exploratory charts.

**C. Set a rule by length**, for example one figure per 1,500 words, and enforce it in a test.
- For: settles the question for future chapters.
- Against: a count rule invites filler figures. It would also flag other chapters I have not listed.

### Recommendation

Option B for chapters 27, 31 and 32, and leave chapter 4 at one figure. No length rule.

### Decision

1. A, B or C?
2. Chapter 42: is a figure wanted on a page about a retired API? If no, the chapter needs an exemption in the "every chapter has a figure" test, and `sa_ch42_approve_gate.png` can be deleted.

---

## 6. New py_signals chapters

### What exists today

Eight chapters teach `py_signals`, plus one guide:

- `textbook/textbook/chapters/51-signals-core-concepts.md`
- `52-signal-assessment-timing-and-vintage.md`
- `53-commodity-signals-refinery-and-gas.md`
- `54-commodity-signals-grains-metals-and-spreads.md`
- `76-signals-from-a-workflow.md`
- `77-signals-plots-and-plot-config.md`
- `78-signals-carry-half-life-and-inference.md`
- `100-simulating-trades-from-signals.md`
- `92-ranking-signals-and-scoring-strategies.md` (ranking)
- `textbook/textbook/quickstart/SIGNALS_GUIDE.md`

The two exported names that no chapter mentioned (`SignalResultSet` and `vintaged_forecast_from_backtest`, both in `py_signals/tidymodels.py`) are being added to existing chapters in this round. After that, every public name in the package is taught somewhere. The note asked for "py_signals chapters" without naming topics.

### Options

**A. No new chapters.** The package is covered once the two names land.

**B. One end-to-end case study chapter.** Generate a vintaged dataset with `_md/__data/generate_gdist_fvm_synthetic.py`, backtest a workflow, turn the backtest into point-in-time fair values, match them to a forward curve, assess the signal and simulate trades. One continuous worked example with real output and plots.
- For: the existing chapters each teach a part; none walks the whole path from backtest to trades in one place.
- Against: overlaps chapters 76 and 100. About a day of writing plus figures.

**C. Topic chapters you name.** For example the Signals tab of the dashboard and its `/api/signals/*` routes, or panels with a series key and quarterly periods (`group_col`, `target_period_format="Q"`).
- For: targets whatever you had in mind.
- Against: I cannot pick the topics for you. I have not checked how much of each candidate topic the existing chapters already cover.

### Recommendation

Option A now. Take option B if the note was about readers lacking a single start-to-finish example.

### Decision

Did the note mean new topics? If yes, name them, or pick B.
