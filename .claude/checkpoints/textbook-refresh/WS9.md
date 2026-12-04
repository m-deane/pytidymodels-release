# WS9 checkpoint: textbook structure

Status: ready for review. Branch `textbook-refresh/ws9-structure-consolidation` off `origin/main` at `51ef9aaa3` (PR #614). WS1-WS8C are merged (#608, #610, #623, #614, #612, #619, #611, #624, #607, #609).

## What landed

No chapter file was renamed, merged, or deleted. Both MkDocs sidebars now use one reading order. The map is `textbook/textbook/reviews/2026-12-structure-decisions.md` (byte copy under `textbook-site/docs/reviews/`).

Nav label change: chapter 42 is "Approval gates: what exists". Part VI is "Explaining and causality".

Moves worth naming: chapter 46 into Part II after chapter 6; chapter 94 out of signals into Part III after chapter 14; chapter 93 out of signals to sit after vintage backtesting; chapter 22 before chapter 41; Part XI in the order chapter 99, 106, 107, and 109 already assume; Part XII with the method map (112) second.

WS8 proposals that need a new fence were refused. Recorded in the decisions file.

## File list

- `.claude/checkpoints/textbook-refresh/WS9.md`
- `.claude/checkpoints/textbook-refresh/check_internal_links.py`
- `textbook/textbook/reviews/2026-12-structure-decisions.md`
- `textbook-site/docs/reviews/2026-12-structure-decisions.md`
- `textbook/mkdocs.yml`, `textbook-site/mkdocs.yml` (nav only; the Part I-XIII blocks are identical)
- `textbook/textbook/index.md`, `textbook-site/docs/index.md`, `textbook/README.md`
- `textbook/textbook/gap_analysis.md`, `textbook-site/docs/gap_analysis.md`
- `textbook/textbook/subject-matter-gaps.md`, `textbook-site/docs/subject-matter-gaps.md`

## Local validation

- `mkdocs build --strict -f textbook/mkdocs.yml`: `Documentation built in 27.85 seconds`, exit 0
- `cd textbook-site && mkdocs build --strict`: `Documentation built in 27.57 seconds`, exit 0
- `pytest tests/test_textbook tests/test_docs -q`: 2 failed, 162 passed. Both failures are on files this branch does not edit.
  - `test_sprint_m_chapters.py`: chapter 44 does not contain the live string `114 tools`.
  - `test_api_coverage.py`: missing docs for `plot_calibration`, `audit_point_in_time`, `prep_leak`. Needs `mlflow` installed before the audit imports.
- Link checker: 2641 internal targets, 18 missing, all outside this file list (style-guide templates, illustration placeholders, stale root `quickstart/` links). The indexes and README no longer point at `../examples/`.

## Out-of-scope findings

- `streamlit_docs/app.py` keeps its own sidebar. It already disagreed with MkDocs before this pass: Part IX still lists chapters 98-104, Part X still lists 94 and omits 100, Part III omits 101 and 102, Part VIII omits 104 and the chapter 42 label. Filenames in that dict still exist. Matching the new order means editing that `OrderedDict`.
- Root `quickstart/` links to `FEATURE_SELECTION_PLAYBOOK.md`, `AGENTIC_WORKFLOWS.md`, `ITERATIVE_WORKFLOW_SEARCH.md`, and `REACT_DASHBOARD_STUDIO.md`, which exist only under `textbook/textbook/quickstart/`. `MCP_SERVER_GUIDE.md` links to `../sphinx/examples/signal_assessment.md`, which is not beside the root tree. CLAUDE.md says the root copy is the stale twin.
- `textbook/ddods_styling_guide/templates/` uses placeholder targets (`XX_*.md`, `url`, `path.svg`). `textbook-site/CLAUDE.md` and `course-illustration-guide.md` use example image names (`chNN-name.png`, `filename.png`).
- Chapter 44's tool count and the three API names above are content gaps for the workstreams that own those pages.
- GitHub Actions is billing-blocked. Not retried.
- Open PRs #586 and #588 were not touched.
