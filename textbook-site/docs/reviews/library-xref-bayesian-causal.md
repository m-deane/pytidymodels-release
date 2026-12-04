# Library Cross-Reference Audit: Bayesian Modeling (Ch22) and Causal Inference (Ch26)

**Auditor:** textbook-bayesian-causal
**Date:** 2026-03-06
**Scope:** Cross-reference textbook chapters 22 and 26 against 11 authoritative Bayesian and causal inference references

## References Used

### Bayesian References
1. Martin, O. - *Bayesian Analysis with Python* (3rd ed., 2024) - "BAP3"
2. Martin, O. - *Bayesian Analysis with Python* (earlier ed.) - "BAP"
3. Gelman et al. - *Bayesian Workflow* (2020 paper) - "BW-Gelman"
4. Gelman et al. - *Bayesian Workflow* (v2, extended) - "BW-Gelman-v2"
5. *Bayesian Workflow for Advanced Statistical Modeling* - "BW-Advanced"
6. *Applied Bayesian Statistics* - "ABS"
7. Broemeling, L.D. - *Bayesian Analysis of Time Series* (2019) - "BATS"
8. Almudevar, A. - *Theory of Statistical Inference* - "TSI"

### Causal References
9. Molak - *Causal Inference and Discovery in Python* - "CIDP"
10. *Causal Inference in R* - "CIR"
11. Ness, R.O. - *Causal AI* (Manning, 2025) - "CAI"

---

## Chapter 22: Bayesian Modeling

### A. FACTUAL ERRORS

**A1. Bayes' theorem never explicitly stated** (Severity: MEDIUM)
- **Issue:** Ch22 discusses "the Bayesian framework" and "priors, likelihood, and posterior" but never writes out Bayes' theorem: P(theta|D) = P(D|theta) * P(theta) / P(D). Every reference (BAP3 Ch1, BAP Ch1, BW-Gelman, BW-Advanced Ch1, BATS Ch2, ABS Ch1) states the theorem explicitly as the mathematical foundation. A chapter introducing Bayesian modeling should present the core equation.
- **Reference:** BAP Ch1: "P(theta|D) = P(D|theta)P(theta)/P(D) ... Where P(theta|D) is the posterior, P(D|theta) is the likelihood, P(theta) is the prior, P(D) is the marginal likelihood or evidence."

**A2. "Burn-in" terminology used instead of "warm-up" / "tuning"** (Severity: LOW)
- **Issue:** Line 89 describes the `tune` parameter as "Burn-in samples discarded before drawing." In NUTS/HMC context (which PyMC uses by default), the `tune` phase is not classical "burn-in" -- it is an active adaptation period where the sampler tunes step size, mass matrix, and tree depth. The term "burn-in" is technically correct only for Metropolis-Hastings-style samplers.
- **Reference:** BAP3 Ch2 and BW-Gelman both discuss the NUTS sampler's automatic tuning of step sizes during the warm-up phase, distinguishing it from classical burn-in.

**A3. Rhat threshold stated as < 1.05, but body text says > 1.1 indicates problems** (Severity: LOW)
- **Issue:** Line 128 says "Should be < 1.05 for all parameters. Rhat > 1.1 indicates chains have not converged." This creates an ambiguous gap between 1.05 and 1.1. The standard recommendation from Gelman et al. and ArviZ documentation is Rhat < 1.01 (the newer, stricter threshold) or the classical Rhat < 1.1. The chapter mixes two different conventions without clarity.
- **Reference:** BW-Gelman: "R-hat statistic: Measure of chain convergence, with values close to 1 indicating convergence." BAP3 Ch2: uses the ArviZ default threshold. The modern recommendation (Vehtari et al., 2021) is Rhat < 1.01.

**A4. ESS threshold "> 100 per chain" is too low** (Severity: LOW)
- **Issue:** Line 129 says "ESS should be > 100 per chain." The modern recommendation (Vehtari et al., 2021, adopted by ArviZ and Stan) is ESS > 400 total (bulk-ESS and tail-ESS both > 400). "100 per chain" with 4 chains would give 400 total, which happens to be correct by accident, but the framing per-chain is non-standard.
- **Reference:** BW-Gelman emphasizes ESS as a key diagnostic; BAP3 Ch2 uses ArviZ's default ESS thresholds which follow the 400 total recommendation.

**A5. Credible interval terminology inconsistency** (Severity: LOW)
- **Issue:** Line 148 calls `type="conf_int"` output "credible intervals for the mean" but labels the prediction type as "Confidence intervals." Bayesian intervals are credible intervals (or highest density intervals), not confidence intervals. The text correctly uses "HDI" in line 110 but then calls the prediction type "conf_int" which is a code API choice, not a statistical claim. This could confuse readers about the frequentist vs. Bayesian distinction.
- **Reference:** BAP Ch1, ABS Ch1, BATS Ch2 all carefully distinguish credible intervals from confidence intervals. ABS makes the strongest case: "Bayesian credible intervals provide a direct probability statement about where parameters lie" unlike frequentist confidence intervals.

### B. GAPS AND MISSING DEPTH

**B1. No posterior predictive checks (PPC)** (Severity: HIGH)
- **Issue:** Ch22 never discusses posterior predictive checks -- generating data from the posterior predictive distribution and comparing to observed data to validate model adequacy. This is considered the single most important model-checking tool in Bayesian statistics. The chapter mentions `type="predictive"` predictions but only for new data, not for model validation.
- **Reference:** BAP3 Ch2 devotes significant space to PPC: "Generate new data using parameters sampled from the posterior, compare these simulated datasets with the observed data." BAP Ch2: `az.plot_ppc()`. BW-Gelman: "Posterior predictive checks, cross-validation (LOO-CV), and sensitivity analyses are crucial for evaluating model adequacy." BW-Advanced Ch2: "Posterior predictive checks involve simulating data from the posterior predictive distribution to assess the model's fit." Every single Bayesian reference treats PPC as essential.

**B2. No model comparison methods (LOO-CV, WAIC)** (Severity: HIGH)
- **Issue:** Ch22 provides no guidance on comparing Bayesian models. When should you prefer one model specification over another? LOO-CV (Leave-One-Out Cross-Validation via PSIS) and WAIC (Widely Applicable Information Criterion) are the standard Bayesian model comparison tools. Neither is mentioned.
- **Reference:** BAP3 Ch5 is entirely devoted to model comparison: "WAIC = -2(lppd - pWAIC)... LOO-CV using Pareto smoothed importance sampling (PSIS)." BAP Ch5 covers WAIC, LOO-CV, and Bayes factors. BW-Gelman: "Model comparison and understanding: Comparing multiple models provides insights." BW-Advanced Ch2 discusses WAIC and LOO-CV extensively.

**B3. No prior predictive checks** (Severity: HIGH)
- **Issue:** Ch22 discusses prior specification and sensitivity analysis but never introduces prior predictive checks -- simulating data from the prior before fitting to see if the priors produce plausible data. This is a critical step in Gelman's workflow.
- **Reference:** BW-Gelman: "Prior Specification: Careful prior selection is crucial... should be guided by prior predictive checks." BW-Advanced Ch1: "Prior predictive checking is a powerful technique for evaluating the implications of prior distributions before observing any data." BAP3 Ch2 demonstrates `pm.sample_prior_predictive()`.

**B4. Hierarchical model theory is superficial** (Severity: MEDIUM)
- **Issue:** The hierarchical model section (lines 166-180) is only 15 lines. It mentions "partial pooling" but does not explain the mathematical structure (hyperpriors, group-level parameters drawn from population distribution), shrinkage, or the no-pooling vs. complete-pooling vs. partial-pooling spectrum. It does not discuss non-centered parameterization (essential for sampling efficiency in hierarchical models).
- **Reference:** BAP3 Ch3 provides extensive coverage: hyperpriors, shrinkage, non-centered parameterization with code. BAP Ch3: "Hierarchical models provide a middle ground between complete pooling (treating all groups as identical), no pooling (analyzing each group independently), and partial pooling." BW-Advanced discusses the "funnel" geometries that arise in hierarchical models and non-centered parameterization as a solution.

**B5. No discussion of MCMC mechanics (NUTS/HMC)** (Severity: MEDIUM)
- **Issue:** Ch22 mentions "MCMC sampling" but never explains what MCMC is or how it works. The NUTS sampler (No-U-Turn Sampler, PyMC's default) is never named. HMC (Hamiltonian Monte Carlo) is never mentioned. A reader new to Bayesian statistics would have no understanding of how posterior samples are generated.
- **Reference:** BAP3 Ch2: "NUTS is explained as an extension of Hamiltonian Monte Carlo (HMC) that automatically adapts step sizes and avoids the inefficient random-walk behavior." BW-Advanced: extensive coverage of HMC, Metropolis-Hastings, and Gibbs sampling. BATS Ch2: covers Metropolis-Hastings and Gibbs sampling in detail.

**B6. No ArviZ usage for diagnostics and visualization** (Severity: MEDIUM)
- **Issue:** The chapter never mentions ArviZ (the standard companion library for PyMC for diagnostics, visualization, and model comparison). All modern Bayesian Python workflows use `az.summary()`, `az.plot_trace()`, `az.plot_posterior()`, `az.plot_ppc()`, `az.loo()`, `az.waic()`.
- **Reference:** BAP3 Ch2: "ArviZ, a specialized visualization library for Bayesian models... 1. Posterior plots, 2. Forest plots, 3. Pair plots, 4. Diagnostic plots." BAP Ch2: `az.plot_trace()`, `az.summary()`, `az.plot_ppc()`.

**B7. No discussion of robust regression / alternative likelihoods** (Severity: MEDIUM)
- **Issue:** The chapter covers Normal likelihood (linear_reg) and Poisson likelihood (poisson_bayes) but never discusses robust alternatives. A Student-t likelihood for handling outliers is a fundamental topic in Bayesian regression.
- **Reference:** BAP3 Ch4: "Student-T likelihood for robustness... heavy-tailed distributions accommodate outliers." ABS covers robust Bayesian methods. The chapter already lists `student_t` as a prior distribution but never discusses it as a likelihood.

**B8. No variational inference alternative** (Severity: LOW)
- **Issue:** All Bayesian fitting is presented as MCMC only. Variational inference (ADVI in PyMC) is a faster alternative for approximate posterior inference, useful for large datasets or quick iteration. Not mentioned.
- **Reference:** BW-Advanced compares MCMC and variational inference: "Variational inference is typically faster than MCMC, making it a viable alternative for large-scale applications." CAI Ch2 introduces variational inference and ELBO extensively.

**B9. No Bayesian time series content** (Severity: LOW)
- **Issue:** Given this is a time series forecasting textbook, Ch22 has no Bayesian time series content (Bayesian structural time series, Bayesian AR models, Bayesian state-space models).
- **Reference:** BATS (entire book) covers Bayesian AR, MA, ARMA, ARIMA, state-space models, structural time series, change-point detection. This is a missed opportunity for a time series focused textbook.

**B10. No discussion of the marginal likelihood / evidence** (Severity: LOW)
- **Issue:** The denominator P(D) in Bayes' theorem (the marginal likelihood or "evidence") is never mentioned. This is important for understanding why MCMC is necessary (the integral is typically intractable) and for Bayes factors.
- **Reference:** BAP Ch1: "P(D) is the marginal likelihood or evidence." BATS Ch2: "The marginal likelihood acts as a normalizing constant."

### C. ENHANCEMENT OPPORTUNITIES

**C1. Add a "Bayesian Workflow" section following Gelman's framework** (Severity: HIGH)
- **Recommendation:** Replace or augment the "Complete Bayesian Workflow" section with a proper iterative workflow following Gelman et al.: (1) specify model, (2) prior predictive check, (3) fit model, (4) check convergence, (5) posterior predictive check, (6) compare models, (7) iterate. The current workflow is linear (specify-fit-check-predict) with no iteration or model validation.
- **Reference:** BW-Gelman: "The paper highlights the iterative and exploratory nature of Bayesian workflow... Iterative Model Building: Models evolve through fitting a series of increasingly complex versions."

**C2. Add ArviZ code examples for diagnostics** (Severity: MEDIUM)
- **Recommendation:** Show `az.plot_trace()`, `az.summary()`, `az.plot_posterior()` as the standard diagnostic toolkit. Currently the chapter shows only `extract_outputs()` which returns processed DataFrames but hides the raw ArviZ/MCMC output.
- **Reference:** BAP3 Ch2: uses ArviZ throughout as the primary visualization and diagnostic library.

**C3. Expand prior specification guidance** (Severity: MEDIUM)
- **Recommendation:** Add guidance on how to choose priors based on domain knowledge, including: (a) standardize predictors first, then use Normal(0, 1) priors, (b) use prior predictive checks to validate choices, (c) discuss the regularizing horseshoe prior for high-dimensional settings.
- **Reference:** BAP3 Ch4: discusses regularization through priors including Ridge, LASSO-like (Laplace), and horseshoe priors. BW-Gelman: "Prior Specification: Careful prior selection is crucial, especially in high-dimensional settings."

**C4. Add a note on computational cost** (Severity: LOW)
- **Recommendation:** The "When to Go Bayesian" section correctly notes MCMC is slower but does not quantify. A note like "Expect fitting times of seconds to minutes for simple models, minutes to hours for hierarchical models with many groups" would set practical expectations.
- **Reference:** BW-Advanced discusses computational cost and the "fit fast, fail fast" principle. BAP3 discusses strategies for reducing computation time.

---

## Chapter 26: Causal Inference

### A. FACTUAL ERRORS

**A1. Potential outcomes framework (Rubin) not formally presented** (Severity: MEDIUM)
- **Issue:** Ch26 uses the notation Y(1) and Y(0) in line 40 (ATE = E[Y(1)] - E[Y(0)]) but never formally names or explains the potential outcomes framework (also called the Rubin Causal Model). The concept of potential outcomes -- that each unit has two potential outcomes of which only one is observed -- is the theoretical foundation for all the methods in the chapter, yet it is only implicitly referenced.
- **Reference:** CIR Ch1 explicitly defines: "The potential outcomes framework, also known as the Rubin Causal Model, formalizes causal inference by defining causal effects as the difference between potential outcomes under different treatment conditions." CIDP Ch1: "The potential outcomes framework... posits that each individual has two potential outcomes for each treatment."

**A2. ATT (Average Treatment Effect on the Treated) never defined** (Severity: MEDIUM)
- **Issue:** The chapter defines ATE and CATE but omits ATT = E[Y(1) - Y(0) | T=1], which is often the estimand of practical interest (the effect on those who actually received the treatment). Meta-learners and causal forests estimate different estimands, and this distinction matters.
- **Reference:** CIR Ch1 includes ITE, ATE, ATT, and CATE as fundamental estimands. CIDP discusses ATT in the context of propensity score matching. CAI Ch1 distinguishes between ATE, ATT, and CATE in its formalization.

**A3. Fundamental problem of causal inference not stated** (Severity: MEDIUM)
- **Issue:** The chapter explains the prediction-causation distinction well but never states the fundamental problem of causal inference: we can never observe both Y(1) and Y(0) for the same unit. This is the core reason why causal inference is difficult.
- **Reference:** CIDP Ch1: "The fundamental challenge of causal inference: the inability to observe both potential outcomes (e.g., taking a drug and not taking a drug) for the same individual simultaneously. This is often referred to as the 'fundamental problem of causal inference.'" CIR Ch1: "We can only observe one potential outcome for each individual... This makes it impossible to directly observe the ITE."

**A4. Causal forest described without sufficient DML explanation** (Severity: LOW)
- **Issue:** Lines 110-114 describe the two-stage DML (Double Machine Learning) procedure as "partial out the effect of covariates" and "train a random forest on the residuals." While directionally correct, DML involves orthogonalization of both the outcome and treatment with respect to confounders, and the specific cross-fitting procedure used by CausalForestDML is not explained. The term "partial out" may confuse readers unfamiliar with the Frisch-Waugh-Lovell theorem.
- **Reference:** CAI discusses the doubly-robust framework. CIDP covers DML methodology. CIR discusses the partialling-out approach in the context of high-dimensional controls.

### B. GAPS AND MISSING DEPTH

**B1. No DAGs or do-calculus** (Severity: HIGH)
- **Issue:** Ch26 has an image reference to a causal DAG (line 44) and a caption, but the text never explains what a DAG is, how to read one, how to use one to identify confounders, or how d-separation determines which variables must be conditioned on. The do-calculus (Pearl's formalization of interventions) is entirely absent. These are the foundational theoretical tools of causal inference.
- **Reference:** CAI Ch3-4: extensive coverage of causal DAGs, causal Markov kernels, d-separation, colliders, and causal faithfulness. CIDP Ch1: "DAGs provide a graphical language for expressing causal assumptions." CIR Ch1: covers DAGs as fundamental tools. The chapter's image suggests a DAG exists but provides zero explanation of the formalism.

**B2. No identification assumptions stated** (Severity: HIGH)
- **Issue:** Causal inference from observational data requires assumptions: ignorability (no unmeasured confounders), positivity (overlap), SUTVA/consistency, and no interference. Ch26 discusses balance and overlap as diagnostics but never formally states the assumptions under which the treatment effects are identified. Without these, readers cannot evaluate when the methods are valid.
- **Reference:** CIR Ch1 explicitly lists: "Consistency, No Interference, Positivity, Ignorability (Conditional Exchangeability)." CIDP discusses these assumptions. CAI covers identifiability extensively. The chapter's diagnostics (balance_check, overlap_check) test these assumptions but never names or explains them.

**B3. No propensity score methods (matching, weighting, stratification)** (Severity: HIGH)
- **Issue:** Propensity score methods are the most widely used causal inference tools in practice. Ch26 mentions propensity scores only in passing (in X-Learner description and overlap_check) but never discusses propensity score matching, inverse probability weighting (IPW), doubly-robust estimation, or stratification. These are fundamental.
- **Reference:** CIR Ch1: extensive coverage of PSM with workflow, matching algorithms, and balance diagnostics. CIDP discusses propensity score matching and weighting. CAI covers propensity-based methods.

**B4. No instrumental variables** (Severity: MEDIUM)
- **Issue:** Instrumental variables (IV) are a major class of causal inference methods for handling unmeasured confounding. Not mentioned at all.
- **Reference:** CIR Ch1: "An instrumental variable is a variable that affects the treatment but not the outcome directly, except through its effect on the treatment." CAI Ch3: defines instrumental variables in the DAG scoping procedure. CIDP discusses IV methods.

**B5. No difference-in-differences (DID)** (Severity: MEDIUM)
- **Issue:** DID is one of the most widely used causal inference methods in economics and policy evaluation. Not mentioned at all.
- **Reference:** CIR Ch1: "DID compares the changes in outcomes over time between a treatment group and a control group." CIDP covers DID. These are standard methods in any causal inference curriculum.

**B6. No regression discontinuity design (RDD)** (Severity: MEDIUM)
- **Issue:** RDD is a quasi-experimental design commonly used when treatment assignment is based on a threshold. Not mentioned.
- **Reference:** CIR Ch1: "RDD is a quasi-experimental design used when treatment assignment is based on a cutoff score." CIDP covers RDD.

**B7. No structural causal models (SCMs)** (Severity: MEDIUM)
- **Issue:** SCMs (Pearl's formalization with assignment equations, exogenous variables, and endogenous variables) are the theoretical backbone connecting DAGs to interventional and counterfactual reasoning. Not mentioned.
- **Reference:** CAI Ch6: extensive treatment of SCMs, exogenous variables, functional assignments, additive noise models. This is core causal inference theory.

**B8. No counterfactual reasoning** (Severity: MEDIUM)
- **Issue:** Ch26 focuses on average treatment effects but never discusses individual-level counterfactual reasoning: "What would this specific person's outcome have been under the alternative treatment?" This is the third rung of Pearl's "Ladder of Causation."
- **Reference:** CAI Ch1: "Three levels: statistical queries, interventional queries, and counterfactual queries about hypothetical alternatives." CIDP Ch1: "Interventions and Counterfactuals: These are two key concepts in causal inference." CIR: discusses counterfactuals as fundamental.

**B9. No discussion of the identification vs. estimation distinction** (Severity: MEDIUM)
- **Issue:** The chapter jumps directly to estimation (fitting models) without discussing identification (under what assumptions can the causal effect be estimated from observational data at all?). This is a crucial conceptual distinction in causal inference.
- **Reference:** CAI discusses identification theory extensively (Ch4, Ch7). CIDP separates the identification question from the estimation question. The chapter's diagnostics (balance, overlap, refutation) partially address this but without the conceptual framework.

**B10. No sensitivity analysis for unmeasured confounding** (Severity: MEDIUM)
- **Issue:** The refutation tests (placebo, subset) are useful but limited. There is no sensitivity analysis for unmeasured confounding (e.g., Rosenbaum bounds, E-values), which answers: "How strong would an unmeasured confounder need to be to explain away the observed effect?"
- **Reference:** CIR covers sensitivity analysis. CIDP discusses robustness to unmeasured confounding. The placebo and subset tests in Ch26 are informative but do not directly address the key threat of unmeasured confounders.

**B11. Pearl's Ladder of Causation not discussed** (Severity: LOW)
- **Issue:** The three-level hierarchy of causal reasoning (association, intervention, counterfactual) is a useful conceptual framework that is absent.
- **Reference:** CIDP Ch1: "The 'Ladder of Causation,' a framework developed by Judea Pearl, categorizes different levels of causal reasoning." CAI Ch1: "Three levels: statistical queries, interventional queries, and counterfactual queries."

**B12. No causal discovery methods mentioned** (Severity: LOW)
- **Issue:** The chapter assumes the causal structure (which variables are confounders, which is the treatment) is known. No mention of methods for discovering causal structure from data (PC algorithm, GES, NOTEARS).
- **Reference:** CAI Ch4: covers PC algorithm, constraint-based and score-based discovery, equivalence classes. CIDP discusses causal discovery.

### C. ENHANCEMENT OPPORTUNITIES

**C1. Add a "Causal Assumptions" section before estimation** (Severity: HIGH)
- **Recommendation:** Before presenting any estimation methods, add a section formally stating the assumptions required: (1) Ignorability / no unmeasured confounders, (2) Positivity / overlap, (3) Consistency / SUTVA, (4) No interference. Then show how balance_check() and overlap_check() verify assumptions 1 and 2.
- **Reference:** CIR Ch1 provides the canonical list. This would give the diagnostics section theoretical grounding.

**C2. Add introductory DAG explanation** (Severity: HIGH)
- **Recommendation:** Since the chapter already includes a DAG image, add 10-15 lines explaining: what nodes and edges mean, how confounders create backdoor paths, and why conditioning on confounders (but not colliders) is necessary. This connects the image to the estimation methods.
- **Reference:** CAI Ch3, CIDP Ch1, CIR Ch1 all provide accessible DAG introductions.

**C3. Add a brief potential outcomes section** (Severity: MEDIUM)
- **Recommendation:** Add 5-10 lines formally introducing: Y_i(1), Y_i(0), the fundamental problem (only one is observed), ATE = E[Y(1) - Y(0)], ATT = E[Y(1) - Y(0) | T=1]. This gives the notation used in the ATE definition proper grounding.
- **Reference:** CIR provides the clearest formulation for a textbook audience.

**C4. Mention IPW as a practical alternative to meta-learners** (Severity: MEDIUM)
- **Recommendation:** Inverse probability weighting is simpler than meta-learners and widely used in practice. A brief mention (even without py_causal implementation) would give readers awareness of the broader toolkit.
- **Reference:** CIR covers IPW. CIDP discusses weighting methods. CAI covers doubly-robust estimation.

**C5. Add observational data warning** (Severity: MEDIUM)
- **Recommendation:** The practical example (lines 438-517) simulates a randomized A/B test. Add a warning that for observational data (non-random treatment assignment), the methods require stronger assumptions and more careful diagnostics. The chapter's example may give false confidence about causal claims from observational data.
- **Reference:** All references emphasize the distinction between experimental and observational settings and the additional challenges of the latter.

---

## Cross-Cutting Issues

### 1. No connection between Ch22 (Bayesian) and Ch26 (Causal)
The two chapters are entirely independent. There is no discussion of Bayesian causal inference -- using Bayesian methods for treatment effect estimation, which is an active area (Bayesian propensity score models, Bayesian additive regression trees for causal inference / BART, posterior distributions over treatment effects). Given the textbook covers both topics, a connection would be valuable.

**Reference:** BW-Gelman discusses causal inference in the context of Bayesian workflow. CAI uses Bayesian estimation (via Pyro) throughout for causal models.

### 2. Both chapters are tool-focused rather than theory-focused
Ch22 teaches "how to use PyMC through py-tidymodels" and Ch26 teaches "how to use econml/py_causal through py-tidymodels." Neither chapter develops the underlying theory sufficiently for a reader to understand *why* the methods work or *when* they fail. This is appropriate for a software tutorial but insufficient for a textbook.

### 3. Missing cross-references to existing textbook content
Ch22 could cross-reference the conformal prediction chapter (confidence intervals vs. credible intervals), the regularization discussion (Bayesian priors as regularization), and the model comparison chapters. Ch26 could cross-reference the SHAP/interpretability chapters (feature importance vs. causal importance distinction).

---

## Summary Statistics

| Category | Ch22 (Bayesian) | Ch26 (Causal) | Total |
|----------|:---:|:---:|:---:|
| Factual Errors | 5 | 4 | 9 |
| Gaps / Missing Depth | 10 | 12 | 22 |
| Enhancement Opportunities | 4 | 5 | 9 |
| **Total Findings** | **19** | **21** | **40** |

### Priority Breakdown

| Priority | Findings |
|----------|----------|
| HIGH | B1-B3 (Ch22: PPC, LOO-CV/WAIC, prior predictive checks), C1 (Ch22: Bayesian workflow), B1-B3 (Ch26: DAGs, identification, propensity scores), C1-C2 (Ch26: assumptions, DAG explanation) |
| MEDIUM | A1 (Ch22: Bayes' theorem), B4-B7 (Ch22: hierarchical depth, MCMC, ArviZ, robust regression), C2-C3 (Ch22), A1-A3 (Ch26: potential outcomes, ATT, fundamental problem), B4-B10 (Ch26: IV, DID, RDD, SCMs, counterfactuals, identification, sensitivity), C3-C5 (Ch26) |
| LOW | A2-A5 (Ch22: burn-in, Rhat, ESS, credible intervals), B8-B10 (Ch22: VI, time series, evidence), A4 (Ch26: DML), B11-B12 (Ch26: Ladder, causal discovery), C4 (Ch22) |

### Key Recommendations (Top 5)

1. **Ch22: Add posterior predictive checks and prior predictive checks** -- These are the most important gaps per every Bayesian reference. Without them, the chapter teaches fitting without validation.

2. **Ch22: Add LOO-CV/WAIC model comparison** -- Without model comparison tools, readers cannot choose between competing Bayesian models.

3. **Ch26: Add formal identification assumptions** -- The methods are meaningless without understanding when they are valid. State ignorability, positivity, consistency, and SUTVA.

4. **Ch26: Add DAG explanation** -- The chapter already has a DAG image but no explanation. Add basic DAG reading (nodes, edges, confounders, colliders).

5. **Ch26: Add potential outcomes framework** -- Formally introduce Y(1), Y(0), the fundamental problem, ATE, ATT, CATE. This gives the estimation methods theoretical grounding.
