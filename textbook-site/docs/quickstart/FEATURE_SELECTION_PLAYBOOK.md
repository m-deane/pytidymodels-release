# Feature Selection Playbook

**All 78 steps:** [Chapter 69](../chapters/150-feature-selection-deep-dive-catalogue.md) lists every selection step with an executed example.

**Audience:** Analysts choosing a `step_select_*` / `step_vif` / `step_boruta` family in a notebook or Spatial Hub Build  
**Deep dive:** [Chapter 68](../chapters/47-feature-selection-playbook.md) · catalog [Chapter 77](../chapters/25-advanced-feature-selection.md) · GA [Chapter 78](../chapters/33-genetic-algorithm-feature-selection.md)

Feature selection is a **recipe step**: `prep()` on train learns a column mask; `bake()` applies it. It is not PCA (Chapter 12) and not formula search (Chapters 22 / 89).

![Style A: cheap filter → screen → GA search → bake survivors.](../images/style-a/sa_ch47_select_ladder.png)

## When to use which

| Question | Step family |
|----------|-------------|
| Collinear / NZV / drift | `step_vif`, `step_corr`, `step_select_psi` |
| Model actually uses it | permutation, SHAP, Boruta, RFE |
| Series *leads* the target | Granger, PCMCI, VARLiNGAM |
| Joint subset | `step_select_genetic_algorithm` |
| GA stalled, `p` large | `step_select_genetic_rl` |
| Must-keep promo | `step_select_domain_constraints` |
| Linear + grouped lags | `step_select_sgl` (`asgl`) |
| FDR | `step_select_knockoff` |

![Style A: Filter / Wrapper / Causal / Evolve.](../images/style-a/sa_ch47_when_to_use.png)

## Hub

Spatial Hub Build templates (`curatedRecipeGridStageTemplates.ts`):

1. **Initial Variable Filtering** — NZV, corr, VIF, smart corr, corr cluster  
2. **Initial Variable Screening** — permutation, LOFO, `for_model`, SGL, knockoff, Granger, TS screens  
3. **Genetic algorithm** — `step_select_genetic_algorithm`

Keep `per_group_prep=True` when a supervised select is on the recipe. Run from Mission Overview (`POST /api/workflow/run`).

![Style A: Filtering → Screening → Genetic → Run.](../images/style-a/sa_ch47_studio_templates.png)

## Minimal recipe

```python title="VIF then permutation, leak-safe inside a Workflow"
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

rec = (
    recipe(train, "y ~ .")
    .step_vif(threshold=5.0, outcome="y")
    .step_select_permutation(outcome="y", model=linear_reg(), top_n=15, cv_type="timeseries")
)
fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
```
