# Consulting and monetisation

Decision memo. 2026-12-02. Inbox `piacb844dfb4ee7b7c14394e4`.

This memo uses the repository and pages fetched on 2026-12-02. It names no clients and no revenue. Where a figure would have to be invented, the option says the number is unset.

## What is public, and what is not

| Fact | Status | Source |
| --- | --- | --- |
| The package in this tree is MIT, copyright 2025–2026 Matthew Deane. The grant includes use, copy, modification, and sale of copies, with the notice kept, and with no warranty. | In the repository | `LICENSE`, `pyproject.toml` (`license = {text = "MIT"}`, version `1.1.0`, author Matthew Deane, classifier Development Status Beta, audience Science/Research and Developers) |
| GitHub repository `m-deane/py-tidymodels2` is private. | Verified this session with `gh repo view` (`visibility: PRIVATE`, `isPrivate: true`). The HTML page is not anonymously readable, so this row is an API result, not a public webpage. | https://github.com/m-deane/py-tidymodels2 |
| PyPI has no project named `py-tidymodels`. | The JSON URL returned 404 on 2026-12-02. Other names were not checked. | https://pypi.org/pypi/py-tidymodels/json |
| README install path is `git clone` of that GitHub URL, then `pip install -e .` | In the repository. A private repository means that clone works for accounts with access. | `README.md` |
| Deploy scripts in the tree target Hugging Face Spaces `helwyr55/py-tidymodels-dashboard` and `helwyr55/py-tidymodels-textbook`. `TODO.md` describes a preview Space as public at the time it was written. | Repository statements. This pass did not open the Spaces. Current visibility and any billing are not verified. | `CLAUDE.md`, `TODO.md`, `react-dashboard/deploy/README.md` (cited from `CLAUDE.md`) |
| No consulting page, rate card, client list, or revenue note. | Searched this tree for a consulting or monetisation document. None. | This repository |
| The library's stated scope is a tidymodels-style forecasting and ML workflow: model specs, recipes, resampling, tuning, vintage backtests, Bayesian engines, a React studio. | In the repository | `README.md`, `CLAUDE.md` |

Private material that this memo does not contain, because it is not in the tree and was not looked up: client names, contracts, day rates, invoices, and whether anyone has paid.

## Options

Five options. Effort is S (a page or a decision), M (a repeatable offer), L (a product).

### 1. Paid implementation on the library as it stands

Sell time to fit a workflow a reader of this tree can already build: a formula or recipe, a model spec, a time split, a backtest, a hierarchical PyMC fit. The MIT grant allows taking money for that work and for handing over a copy. The warranty disclaimer means a contract has to add any warranty or liability terms the engagement needs. The text of `LICENSE` does not supply them.

Effort M for a first engagement, S to write a one-page description of the work. Risk: one maintainer (assumption: the author list has one name; capacity beyond that is not verified). Risk: scope creep into new models. The TabPFN and Dash memos are the places those requests should die or be deferred.

### 2. Paid training on the textbook already in the tree

`textbook/` and `textbook-site/` are the course. Charging for a workshop is a sale of the instructor's time. The prose is in the same MIT tree, so a student who receives the notes receives them under MIT. A price is unset. Whether a workshop has been given is not in the repository.

Effort S to outline a workshop from existing chapters, M to run one. Risk: the textbook and the library can drift, so a workshop has to pin a commit. Risk: presenting private client series. This option uses public or synthetic data only unless a later agreement says otherwise.

### 3. A hosted studio

The React dashboard is the product UI, and the tree already has a deploy path to a Hugging Face Space. Charging for seats would be a new service on top of that deploy. This pass did not check whether the Space is up, who can open it, or what it costs to run. Those are blockers for a price, not for the decision to look.

Effort L. Risks: support load, data handling for other people's series (the private-data rule for this pass was "do not touch any"), and the Dash app, which is a local viewer and not the hosted product (`docs/design/plotly-dash-review.md`). A seat price invented here would be a fiction. Leave it unset.

### 4. A support retainer beside MIT

Offer a response time on the existing code. The MIT grant to anyone who already has a copy stays in force. A retainer cannot take the licence back. Paid artefacts that are not the library (a private playbook, an SLA, office hours) can sit outside the repository.

Effort S to decide, M to keep. Risk: the retainer becomes unpaid feature work. A written list of what the retainer covers, taken from the current packages, is the control. No such list exists yet.

### 5. Relicense the existing tree

Defer or kill. `LICENSE` has already granted MIT rights to recipients of this copy. A later commit that changes the licence file does not rewrite copies already given out. That reading of the grant is the ordinary meaning of the permission in `LICENSE`. It is not a legal opinion. A new repository with a different licence, depending on this one, is the route if a pricing or consulting layer must carry other terms. That is the standalone option in `docs/design/pypricing-bayesian-elasticity.md`. Dual-licensing this tree, or publishing a revenue forecast, has no facts in the repository to stand on.

## What this pass recommends

Accept option 1 as the only offer that matches the tree today: the code is usable, the licence allows paid work, and no public distribution channel was found (private GitHub, PyPI 404). Write the one-page description when there is a real enquiry. Defer option 2 until a workshop date exists. Defer option 3 until someone checks the Space and chooses a data rule. Keep option 4 as a sentence in that one-pager, with the covered packages listed, and kill option 5 for the existing files.

Publishing the repository, or shipping `py-tidymodels` to PyPI, is a separate decision. Monetising does not require it. A public funnel does require it, and that funnel does not exist on the facts above.

## Decisions needed from the user

1. Accept "paid implementation against the current library", defer all five options, or kill the monetisation idea.
2. Whether the GitHub repository should stay private. This memo does not change that.
3. Whether a one-page offer (scope, out of scope, no rate until you set one) is worth writing. A rate is a number only you can set.
4. Whether to spend a later pass on the Hugging Face Spaces (up or down, who can open them, cost). Not verified here.
5. Confirm that relicensing the existing MIT files is rejected.
