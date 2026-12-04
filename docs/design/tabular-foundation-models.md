# Tabular foundation models

Decision memo. 2026-12-02. Inbox `piea9684bb787f0135e2e232b`.

**Working assumption (`tfm-exclusion`).** R20 still stands. `docs/reviews/use-case-coverage.md` lists "Tabular foundation model (TabPFN)" as missing and "R20 (user-excluded)", and the excluded-id list says "R20 TabPFN." This memo does not propose a wrapper.

If that exclusion has been reversed, the recommendation changes. Both branches are at the end. The rest of the family was never named in R20.

## Candidates

The October 2026 gap review (`docs/reviews/models-recipes-gap-review.md`, code read 2026-10-15) marked this whole set missing and scored it impact 3, effort 4, size L, "heavy optional deps":

`tabular_auto_int`, `tabular_chronos`, `tabular_icl`, `tabular_pfn`, `tabular_rln`, `tabular_resnet`, `tabular_saint`.

Those names are the tidymodels `tabby` interface (https://github.com/tidymodels/tabby). `tabby` is a parsnip front end. Fitting happens in `brulee` or `tabpfn`, on Torch. Two of the models are pretrained (TabPFN, Chronos-2). The others are trained from scratch and carry the usual hyperparameters. Parsnip's own index lists the same factories (https://parsnip.tidymodels.org/reference/index.html).

What this tree has now, which the October review does not:

| Candidate | Here today | Licence read for this memo | Dependency weight |
| --- | --- | --- | --- |
| Chronos-2 | `chronos_reg` in `py_parsnip/models/chronos_reg.py`, exported from `py_parsnip`. Engine `brulee_chronos`. Optional extra `[chronos]` (`chronos-forecasting>=2.0,<3`). Not part of `[all]`. Not on the React dashboard. Fit does not train. Default checkpoint `amazon/chronos-2`, described in the factory as about 500MB. Weights download only when `allow_download=True`. | Forecasting repository is Apache-2.0 (https://github.com/amazon-science/chronos-forecasting/blob/main/LICENSE). The Hub model-card licence for `amazon/chronos-2` was not re-read. | Torch and transformers, already isolated in an extra. |
| TabPFN | No wrapper. `py_parsnip/models` has no TabPFN spec. | Code in https://github.com/PriorLabs/TabPFN `LICENSE` on `main` is Apache-2.0. Prior Labs' models page says that Apache-2.0 code grant starts with `tabpfn` 9.0.0, and that weights are separate: TabPFN-2.5, 2.6, 3, and 3.5 under non-commercial licences, TabPFNv2 under the Prior Labs License (https://docs.priorlabs.ai/models). The same page says use for clients, a company, a product, a hosted API, or trading for clients needs a commercial licence. Full text of each weight licence was not re-read. | Torch plus a weight download and a click-wrap. Heavy, and the weight terms are not MIT. |
| TabICL | No wrapper. | Main code is BSD-3-Clause, copyright 2025 Soda team at Inria (https://github.com/soda-inria/tabicl/blob/main/LICENSE). The `src/tabicl/forecast` directory is derived from Prior Labs `tabpfn-time-series` and is Apache-2.0 under that file. Hub weight terms were not re-read. `tabby` routes `tabular_icl()` through `brulee`, not through a direct `tabicl` dependency. | Torch via brulee if ported that way. A direct `tabicl` pin was not sized in this pass. |
| SAINT | No wrapper. | Official code is Apache-2.0 (https://github.com/somepago/saint). GitHub shows the repository archived by the owner on 11 March 2026 and read-only. The README is a training script (`train.py`, conda, torch), not a scikit-learn estimator. `tabby`'s `tabular_saint()` is the brulee trainer, a different artefact. | A from-scratch torch trainer. The archived repo is a poor dependency. |
| ResNet, AutoInt, RLN | No wrappers. | Not re-read. `tabby` documents them as brulee models you train, with per-layer grids. They are tabular networks, not pretrained foundation models. | Torch, training loop, tuning. Same shape as a new `mlp` engine with more architecture. |

`neural_forecast_reg` remains the N-HiTS-style deep forecaster and is a different extra (`[neural]`). It is not Chronos.

## Fit with the `ModelSpec` pattern

A spec here is a frozen `ModelSpec` from a factory (`linear_reg()`, `chronos_reg()`), with an engine registered by `@register_engine`. `chronos_reg` is the pattern a pretrained model already follows in this tree: constructing the spec imports nothing heavy, fit raises `ImportError` when the extra is missing, fit stores context and does not run a gradient update, and predict forecasts from that context. Quantile levels are checked against the grid the checkpoint was trained on.

TabPFN would match that shape (fit stores the training table, predict runs the in-context network). The block is the weight licence, not the class layout. A from-scratch SAINT or ResNet would also match the shape, and would add epochs, checkpoints, and a torch extra next to `mlp` and `boost_tree`, which already cover small tabular jobs. The library's centre, in `README.md` and `CLAUDE.md`, is time series. Chronos sits in that centre. A general tabular network does not.

`chronos_reg` is library-only. The factory says it is not registered in the React dashboard. Any new spec would also need the six registration points in `CLAUDE.md` before the dashboard could see it. This memo does not ask for that.

## Recommendation

**R20 stands (this assumption).** Leave TabPFN out. Do not add a wrapper, an extra, or a dashboard card. Say so wherever the October gap review is still treated as a to-do: Chronos is no longer the missing half of that row, and TabPFN remains excluded on purpose.

Do not port SAINT, TabICL, ResNet, AutoInt, or RLN in this round. SAINT's reference repository is archived. The trained-from-scratch nets repeat work `mlp` and `boost_tree` already do, at L effort, for an impact the October review scored at 3. TabICL's forecast subdirectory carries Prior Labs code, so a time-series TabICL port inherits a second licence to read before anyone vendors it.

Chronos needs no new design. The open Chronos questions are operational (who may set `allow_download=True`, and whether the dashboard should grow a card). They are outside this memo.

**If R20 has been reversed.** The recommendation changes from "do not add TabPFN" to "an optional extra, off the default install, still not a core spec." Requirements before any code:

- The extra must not be in `[all]` and must not download weights on import. Mirror `chronos_reg`: `allow_download` defaults off.
- The dependency note and the docstring must say the code licence is Apache-2.0 and the weights are not MIT. Commercial use of the non-commercial weights needs Prior Labs' commercial licence (https://docs.priorlabs.ai/models). Shipping those weights inside an MIT package would tell users the wrong terms.
- Default import, React dashboard, and MCP model lists stay unchanged until that licence line is accepted.
- Reversal of R20 does not by itself justify SAINT, ResNet, AutoInt, or RLN.

Either branch: no wrapper in this change.

## Decisions needed from the user

1. Confirm R20 still excludes TabPFN, or record that the exclusion is reversed.
2. If it is reversed, accept or reject the optional-extra conditions above. Rejection means TabPFN stays out.
3. Leave SAINT, TabICL, ResNet, AutoInt, and RLN deferred, or name one of them as a separate project with its own licence reading.
4. Leave `chronos_reg` as the library-only Chronos spec, or ask for a dashboard card in a later change.
