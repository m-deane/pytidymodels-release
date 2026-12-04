# Ask Omega

A Filofax reMarkable note names "Ask Omega". This note records what that phrase can be tied to in this repository and in the sibling project QS-Omega, and the one question that has to be answered before any feature is built. Nothing was implemented. Agentic and MCP work is out of scope for this item and was not started.

## Searches in py-tidymodels2

Run from the repository root on 22 Oct 2026, on `main` at `730d32c8`:

```bash
rg -n -i "ask omega|ask_omega|AskOmega" --glob '!reference/**' --glob '!py-tidymodels2/**' --glob '!**/node_modules/**'
rg -l -i "omega" --glob '!reference/**' --glob '!**/node_modules/**'
```

The first search returned no matches. There is no module, route, component, or doc page named Ask Omega.

The second search hits only unrelated uses of the word:

| Location | What "omega" means there |
| --- | --- |
| `py_parsnip/engines/arch_garch.py` | GARCH variance intercept. The coefficient is rescaled by `scale^2`. |
| `textbook/textbook/chapters/31-financial-time-series-analysis.md` | Printed `omega` from a fitted `garch_reg`. |
| `py_recipes/steps/vmd.py` and `tests/test_recipes/test_vmd.py` | VMD center frequencies (`omega`, `omega_init`). |
| `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | The same VMD frequency, in the bake pitfall. |
| `react-dashboard/frontend/src/preview-orbital/scene/geo.ts` | Great-circle angle in a slerp (`Math.acos(dot)`). |
| `textbook/textbook/stylesheets/library-theme.css` | A vendored comment that lists `m-deane/qs-omega` as another copy of the stylesheet (`html_docs/assets/library-theme.css`). Not a feature. |

## What could be read of m-deane/qs-omega

```bash
gh api repos/m-deane/qs-omega
gh search repos "qs-omega" --owner m-deane
```

`gh api repos/m-deane/qs-omega` returned HTTP 404 (`Not Found`). `gh search repos` returned no rows. The token on this run can see `m-deane/py-tidymodels2` and cannot see `m-deane/qs-omega`, so the tree was not listed and no file there was opened.

Public checks on 19 Oct 2026, repeated as still the latest reachable result:

- A web search for `qs-omega textbook RAG ChromaDB` did not return a page from that project.
- `https://qs-omega-textbook.vercel.app` responded `login_required`. The homepage is not publicly readable.

The only in-repo evidence that the sibling project exists is the stylesheet header in `textbook/textbook/stylesheets/library-theme.css` (lines 10 and 15): it says the same CSS is vendored into `m-deane/qs-omega` at `html_docs/assets/library-theme.css`, and that the sheet maps onto "the qs-omega static docs layout". That is a docs-theme share. It is not an assistant, a search API, or a link from this dashboard.

Earlier notes describe a `rag/` module (ChromaDB textbook search), an Interactive Brokers package under `02-omega-execution/`, and a textbook-RAG appendix. Those paths were not re-read, because the repository was not accessible. They are not treated as confirmed contents.

## Readings that fit the name

1. **A docs question box inside this dashboard.** A user asks a question and gets an answer grounded in the py-tidymodels textbook or Sphinx docs. This repo has no retrieval index, no "ask" route, and no UI for it. An agent or MCP tool that answers the question is the excluded agentic track, so that shape is not available even if this reading is the right one. A non-agent search box is still undefined: which corpus, which model, and whether answers must cite a page.

2. **A link out to QS-Omega.** The stylesheet comment shows the projects share a docs theme. The textbook site URL did not load without a login, and there is no confirmed search endpoint to link to.

3. **The Omega execution package.** If "Omega" is a brokerage execution package in the other repo, nothing in this repo calls it. Wiring brokerage execution into a forecasting dashboard is a different product and is not implied by the note.

None of these is fixed by a file, a route, or a reachable page. No code was added.

## Open question

Should "Ask Omega" be a docs Q&A assistant inside the py-tidymodels dashboard, or a link to the QS-Omega textbook search?
