py-causal: Causal Inference
===========================

The ``py_causal`` package provides causal inference capabilities with treatment effect estimation using the causal forest model.

Overview
--------

Causal inference enables estimation of heterogeneous treatment effects -- how the impact of a treatment varies across different subpopulations. The package integrates with econml's CausalForestDML for doubly-robust treatment effect estimation.

**Key Features:**

1. **Causal Forest Model**: ``causal_forest()`` model specification for heterogeneous treatment effects
2. **econml Integration**: CausalForestDML engine with doubly-robust estimation
3. **Standard Output Pattern**: Three-DataFrame output (outputs, coefficients, stats) consistent with all py-tidymodels models
4. **Treatment Effect Analysis**: Individual-level and group-level treatment effect estimation

Core Model
----------

.. automodule:: py_causal
   :members:
   :undoc-members:
   :show-inheritance:

Model Specification
~~~~~~~~~~~~~~~~~~~

.. automodule:: py_parsnip.models.causal_forest
   :members:
   :undoc-members:
   :show-inheritance:

Engine Implementation
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: py_parsnip.engines.econml_causal_forest
   :members:
   :undoc-members:
   :show-inheritance:

Meta-Learners
-------------

In addition to the causal forest, ``py_causal`` ships the four classic
meta-learners for estimating heterogeneous (conditional average) treatment
effects from any sklearn-compatible base regressor. Each exposes the same
``fit(data, outcome, treatment, covariates)`` / ``predict(new_data)`` interface
and returns a per-row CATE estimate.

.. autoclass:: py_causal.TLearner
   :members:
   :show-inheritance:

.. autoclass:: py_causal.SLearner
   :members:
   :show-inheritance:

.. autoclass:: py_causal.XLearner
   :members:
   :show-inheritance:

.. autoclass:: py_causal.RLearner
   :members:
   :show-inheritance:

Usage Examples
--------------

Meta-Learner (CATE estimation)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_causal import TLearner, XLearner
   from sklearn.ensemble import GradientBoostingRegressor

   # T-Learner: separate models for treated and control groups.
   # base_model defaults to GradientBoostingRegressor when omitted.
   learner = TLearner(base_model=GradientBoostingRegressor())
   learner.fit(
       train_data,
       outcome="outcome",
       treatment="treatment",     # binary 0/1 treatment column
       covariates=["x1", "x2", "x3"],
   )

   # Per-row conditional average treatment effect (CATE)
   cate = learner.predict(new_data)

   # X-Learner is preferable when treated/control group sizes are imbalanced;
   # R-Learner (Robinson-style) adds propensity orthogonalisation:
   #   RLearner(base_model=..., n_folds=5, propensity_clip=0.05)



Basic Causal Forest
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_parsnip import causal_forest

   # Create causal forest model
   model = causal_forest(
       treatment_col="treatment",
       n_estimators=100,
       min_samples_leaf=10
   )

   # Fit model
   fit = model.fit(train_data, formula="outcome ~ x1 + x2 + x3")

   # Extract treatment effects
   outputs, coefs, stats = fit.extract_outputs()

Workflow Integration
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_workflows import workflow
   from py_parsnip import causal_forest

   wf = (
       workflow()
       .add_formula("outcome ~ x1 + x2 + x3")
       .add_model(causal_forest(treatment_col="treatment"))
   )

   fit = wf.fit(data)
   outputs, coefs, stats = fit.extract_outputs()

   # outputs contains individual treatment effects
   print(outputs[["actual", ".pred", "treatment_effect"]])

See Also
--------

* :doc:`../user_guide/causal_feature_selection` - User guide for causal feature selection
* :doc:`../models/causal_models` - Causal model reference
* :doc:`parsnip` - Model specification API

Read next
---------

..
   api-read-next:start

``causal_forest`` is the econml engine. The package also exports AIPW and balance checks.

* Textbook chapter ``26-causal-inference`` (Causal inference)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   CausalEstimate(ate: float, ate_ci: tuple, cate: numpy.ndarray, method: str, diagnostics: dict) -> None
       Result of a causal effect estimation. Attributes: ate: Average Treatment Effect (scalar). ate_ci: 95% confidence interval for ATE as (lower, upper). cate: Conditional ATE per observation (array of length n). method: N...
   TLearner(base_model: Optional[Any] = None)
       T-Learner: fits separate models for treatment and control groups. The treatment effect is estimated as the difference in predictions: CATE(x) = mu_1(x) - mu_0(x) where mu_1 is the model trained on the treated group an...
   SLearner(base_model: Optional[Any] = None)
       S-Learner: fits a single model with treatment as an additional feature. The treatment effect is estimated by toggling the treatment indicator: CATE(x) = mu(x, T=1) - mu(x, T=0) Args: base_model: An sklearn-compatible...
   XLearner(base_model: Optional[Any] = None)
       X-Learner: cross-learner for heterogeneous treatment effects. Two-stage procedure: 1. Fit outcome models mu_0, mu_1 on control and treated groups. 2. Compute imputed treatment effects: - For treated: D_1 = Y_1 - mu_0(...
   RLearner(base_model: Optional[Any] = None, n_folds: int = 2, propensity_clip: float = 0.01)
       R-Learner: Robinson-style orthogonal learner for heterogeneous effects. Two-stage procedure (Nie & Wager 2021): 1. Cross-fit nuisance models for the conditional mean outcome ''m(x) = E[Y|X]'' and the propensity ''e(x)...
   estimate_ate(data: pandas.core.frame.DataFrame, outcome: str, treatment: str, covariates: List[str], method: str = 't-learner', base_model: Optional[Any] = None) -> py_causal.meta_learners.CausalEstimate
       Estimate the Average Treatment Effect (ATE). Args: data: DataFrame with outcome, treatment, and covariate columns. outcome: Name of the outcome column. treatment: Name of the binary treatment column (0/1). covariates:...
   estimate_cate(data: pandas.core.frame.DataFrame, outcome: str, treatment: str, covariates: List[str], method: str = 't-learner', base_model: Optional[Any] = None) -> py_causal.meta_learners.CausalEstimate
       Estimate the Conditional Average Treatment Effect (CATE) per observation. This is functionally identical to estimate_ate() but emphasizes that the primary output is the per-observation CATE array rather than the scala...
   AIPWEstimate(ate: float, std_error: float, ate_ci: Tuple[float, float], z_stat: float, p_value: float, influence_values: numpy.ndarray, propensity_scores: numpy.ndarray, treatment_used: numpy.ndarray, n_trimmed: int, n_used: int, diagnostics: dict) -> None
       Result of an AIPW (doubly-robust) ATE estimation. Attributes: ate: Average Treatment Effect (scalar) — the mean of the influence scores. std_error: Influence-function (sandwich) standard error of the ATE. ate_ci: Norm...
   aipw_ate(data: pandas.core.frame.DataFrame, outcome: str, treatment: str, covariates: List[str], outcome_model: Optional[Any] = None, propensity_C: float = 1.0, trim_lower: float = 0.01, trim_upper: float = 0.99, cross_fit: bool = True, n_folds: int = 5, alpha: float = 0.05, random_state: int = 42) -> py_causal.aipw.AIPWEstimate
       Estimate the Average Treatment Effect with the doubly-robust AIPW estimator. The estimator fits two nuisance components: * a **propensity model** ''e(x) = P(T = 1 | X)'' (logistic regression by default, with standardi...
   balance_check(data: pandas.core.frame.DataFrame, treatment: str, covariates: List[str]) -> pandas.core.frame.DataFrame
       Check covariate balance between treatment and control groups. Computes the standardized mean difference (SMD) for each covariate. An SMD < 0.1 is typically considered well-balanced. Args: data: DataFrame with treatmen...
   overlap_check(data: pandas.core.frame.DataFrame, treatment: str, covariates: List[str]) -> pandas.core.frame.DataFrame
       Check propensity score overlap between treatment and control groups. Fits a logistic regression propensity score model and returns per-observation propensity scores along with the treatment indicator. Args: data: Data...
   refutation_test(estimate: py_causal.meta_learners.CausalEstimate, data: pandas.core.frame.DataFrame, outcome: str, treatment: str, covariates: List[str], method: str = 'placebo', n_simulations: int = 100, base_model: Optional[object] = None) -> pandas.core.frame.DataFrame
       Run refutation tests to validate causal estimates. Available methods: - "placebo": Randomly assign treatment and re-estimate ATE. Under the null of no treatment effect, the placebo ATE should be close to 0. - "subset"...
   overlap_plot(source: Union[pandas.core.frame.DataFrame, Any], data: Optional[pandas.core.frame.DataFrame] = None, treatment: Optional[str] = None, covariates: Optional[List[str]] = None, propensity_C: float = 1.0, nbins: int = 40, title: str = 'Propensity Score Overlap (Common Support)', trim_lower: Optional[float] = 0.01, trim_upper: Optional[float] = 0.99) -> 'plotly.graph_objects.Figure'
       Plot the propensity-score overlap between treated and control groups. This is the standard positivity / common-support diagnostic for AIPW and other propensity-based estimators: well-overlapping treated and control di...
   check_causal_assumptions(data: 'pd.DataFrame', outcome: 'str', treatment: 'str', covariates: 'Sequence[str]', smd_threshold: 'float' = 0.1, overlap_bounds: 'tuple' = (0.05, 0.95), max_outside_overlap: 'float' = 0.05) -> 'Dict[str, Any]'
       Check the testable assumptions behind a treatment-effect estimate. Args: data: DataFrame with outcome, treatment and covariate columns. outcome: Outcome column. treatment: Treatment column; must be binary 0/1. covaria...
   plot_cate_distribution(cate_values: numpy.ndarray, title: str = 'Distribution of Conditional Average Treatment Effects', nbins: int = 40) -> 'plotly.graph_objects.Figure'
       Plot histogram of estimated CATE values. Args: cate_values: Array of per-observation CATE estimates. title: Plot title. nbins: Number of histogram bins. Returns: Plotly Figure.
   plot_treatment_balance(balance_df: pandas.core.frame.DataFrame, title: str = 'Covariate Balance (Love Plot)', threshold: float = 0.1) -> 'plotly.graph_objects.Figure'
       Plot a Love plot showing standardized mean differences. Args: balance_df: DataFrame from balance_check() with columns: covariate, mean_treated, mean_control, smd. title: Plot title. threshold: SMD threshold for "good"...
   plot_propensity_overlap(propensity_df: pandas.core.frame.DataFrame, title: str = 'Propensity Score Overlap', nbins: int = 40) -> 'plotly.graph_objects.Figure'
       Plot overlapping histograms of propensity scores for treated and control. Args: propensity_df: DataFrame from overlap_check() with columns: propensity_score, treatment. title: Plot title. nbins: Number of histogram bi...
   causal_forest(n_estimators: int = 200, max_depth: Optional[int] = None, min_samples_leaf: int = 5, engine: str = 'econml') -> py_parsnip.model_spec.ModelSpec
       Create a causal forest model specification for treatment effect estimation. Uses econml's CausalForestDML (Double Machine Learning) to estimate heterogeneous treatment effects via a causal forest. Note: This model use...

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autoclass:: py_causal.CausalEstimate
   :no-members:
   :no-inherited-members:

.. autofunction:: py_causal.estimate_ate

.. autofunction:: py_causal.estimate_cate

.. autoclass:: py_causal.AIPWEstimate
   :no-members:
   :no-inherited-members:

.. autofunction:: py_causal.aipw_ate

.. autofunction:: py_causal.balance_check

.. autofunction:: py_causal.overlap_check

.. autofunction:: py_causal.refutation_test

.. autofunction:: py_causal.overlap_plot

.. autofunction:: py_causal.check_causal_assumptions

.. autofunction:: py_causal.plot_cate_distribution

.. autofunction:: py_causal.plot_treatment_balance

.. autofunction:: py_causal.plot_propensity_overlap

..
   api-autodoc-missing:end
