py-interpret: Model Interpretability
====================================

SHAP-based model explanations for understanding predictions.

Overview
--------

The py-interpret package provides model interpretability through SHAP (SHapley Additive exPlanations):

* Auto-explainer selection (TreeExplainer, LinearExplainer, KernelExplainer)
* 5 visualization types: summary, waterfall, force, dependence, temporal
* SHAP interaction values
* Per-group SHAP for nested models
* Integration with ModelFit and WorkflowFit via ``explain()`` and ``explain_plot()``

SHAP Engine
-----------

.. automodule:: py_interpret.shap_engine
   :members:
   :undoc-members:
   :show-inheritance:

Visualizations
--------------

.. automodule:: py_interpret.visualizations.shap_plots
   :members:
   :undoc-members:
   :show-inheritance:

Usage Example
-------------

.. code-block:: python

   # Methods on the fitted object. explain and explain_plot are not package exports.
   shap_values = fit.explain(data)
   fig = fit.explain_plot(data, plot_type="summary")
   fig = fit.explain_plot(data, plot_type="waterfall", observation_id=0)

   from py_interpret import partial_effects

   native = partial_effects(fit, feature="x1", engine="native")
   centred = partial_effects(fit, feature="x1", engine="sensitivity")

Read next
---------

..
   api-read-next:start

``explain`` and ``partial_effects`` read a fitted model. Raw-path time series engines do not implement ``explain_plot``.

* :doc:`Interpretability <../user_guide/interpretability>`
* Textbook chapter ``18-explaining-models-and-predictions`` (Explaining models and predictions)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   ShapEngine()
       Core SHAP computation engine. Auto-selects appropriate explainer based on model type: - TreeExplainer: Fast, exact for tree-based models - LinearExplainer: Fast, exact for linear models without regularization - Kernel...
   explain_hybrid(fit: Any, data: Optional[pandas.core.frame.DataFrame] = None, background_size: int = 100) -> pandas.core.frame.DataFrame
       Compute genuine per-component attribution for a hybrid TS model. The booster component is explained with real tree SHAP; the trend component is attributed on its own terms (real ARIMA exog coefficients where available...
   is_hybrid_fit(fit: Any) -> bool
       Check if a fit is from a hybrid engine with decomposable components. Accepts a ModelFit or a WorkflowFit wrapping one.
   summary_plot(shap_df: pandas.core.frame.DataFrame, plot_type: Literal['beeswarm', 'bar'] = 'beeswarm', max_display: int = 20, show: bool = False, figsize: tuple = (10, 6), **kwargs) -> matplotlib.figure.Figure
       Create SHAP summary plot showing global feature importance. For beeswarm plots, each dot represents one observation's SHAP value for a feature. Color indicates feature value (red = high, blue = low). For bar plots, sh...
   waterfall_plot(shap_df: pandas.core.frame.DataFrame, observation_id: int, max_display: int = 10, show: bool = False, figsize: tuple = (10, 6), **kwargs) -> matplotlib.figure.Figure
       Create waterfall plot showing how features contribute to a single prediction. Shows the base value (expected prediction), individual feature contributions, and final prediction. Features are ordered by absolute SHAP v...
   force_plot(shap_df: pandas.core.frame.DataFrame, observation_id: int, matplotlib: bool = False, show: bool = False, figsize: tuple = (20, 3), **kwargs) -> Union[str, matplotlib.figure.Figure]
       Create interactive force plot for a single prediction. Force plots show how features push prediction from base value to final value. Red features push prediction higher, blue features push it lower. Args: shap_df: SHA...
   dependence_plot(shap_df: pandas.core.frame.DataFrame, feature: str, interaction_feature: Optional[str] = 'auto', show: bool = False, figsize: tuple = (10, 6), alpha: float = 0.5, **kwargs) -> matplotlib.figure.Figure
       Create SHAP dependence plot for a single feature. Shows how SHAP values for a feature vary with the feature's value. Color can indicate interaction with another feature. Args: shap_df: SHAP DataFrame from explain() me...
   temporal_plot(shap_df: pandas.core.frame.DataFrame, features: Union[str, list, NoneType] = None, aggregation: Literal['mean', 'sum', 'abs_mean'] = 'mean', show: bool = True, figsize: tuple = (12, 6), plot_type: Literal['line', 'area', 'bar'] = 'line', height: int = 500, **kwargs) -> 'go.Figure'
       Create interactive Plotly temporal plot showing how SHAP values evolve over time. Visualizes SHAP values across time for time series models. Useful for understanding how feature importance changes over time. Args: sha...
   partial_effects(fit, feature: 'Optional[Union[str, List[str]]]' = None, grid_resolution: 'int' = 50) -> 'pd.DataFrame'
       Extract partial / smooth effects for each feature in a fitted model. For **GAM** fits (''gen_additive_mod'' with ''pygam'' engine) the spline smooth curves are read directly from the fitted ''LinearGAM'' object via ''...
   shap_fact_sheet(shap_df: 'pd.DataFrame', top_n: 'int' = 10) -> 'Dict[str, Any]'
       Summarise a long-format SHAP frame. Args: shap_df: Frame with ''observation_id'', ''variable'', ''shap_value'' and, optionally, ''feature_value'', ''base_value'' and ''prediction''. top_n: Number of top features to in...
   _check_ale_bin_sizes(data: 'pd.DataFrame', feature: 'str', n_bins: 'int' = 20) -> 'None'
       Emit a UserWarning when an ALE grid would produce bins that are too sparse. Parameters ---------- data: The evaluation dataset (pre-baked, numeric). feature: Column name to bin. n_bins: Number of ALE intervals request...
   extract_rules(fit, tree: 'int' = 0, feature_names: 'Optional[Sequence[str]]' = None, unit: 'str' = 'rule') -> 'pd.DataFrame'
       Extract one readable rule per terminal node of a fitted tree model. Args: fit: A ''ModelFit'' or ''WorkflowFit'' from ''decision_tree'', ''rand_forest'', ''extra_trees'', ''bag_tree'' (sklearn engine), ''boost_tree''...
   active_predictors(fit, tree: 'Optional[int]' = None, by_tree: 'bool' = False, feature_names: 'Optional[Sequence[str]]' = None)
       Predictors actually used in at least one split. Args: fit: A supported tree ''ModelFit'' / ''WorkflowFit'' (see :func:'extract_rules') or a raw fitted tree model. tree: ''None'' (default) for the union over every tree...
   num_trees(fit, feature_names: 'Optional[Sequence[str]]' = None) -> 'int'
       Number of trees (ensemble members) in a supported tree fit. ''fit'' may also be a raw fitted sklearn/xgboost/lightgbm/catboost tree model (''feature_names'' is then used if the estimator does not record them). ''rule_...
   rect_split_to_expr(name: 'str', op: 'str', value: 'float') -> 'str'
       Write one rectangular split as an expression string. Analogue of ''rules::rect_split_to_expr''. Names that are not plain identifiers are wrapped in backticks, as in :func:'extract_rules'. Parameters ---------- name :...
   combine_rule_elements(elements: 'Sequence[str]') -> 'str'
       AND rule element strings into one path expression. Analogue of ''rules::combine_rule_elements''. ''"TRUE"'' elements are dropped; an empty result is ''"TRUE"''. Parameters ---------- elements : sequence of str Express...
   rule_expression(conditions: 'Sequence[Tuple[str, str, float]]') -> 'str'
       Format ''(name, op, value)'' conditions as the text ''extract_rules'' prints. Uses the same merging as the rule text in :func:'extract_rules': repeated bounds on one predictor collapse to the tightest lower and upper...
   num_ensemble_members(fit, feature_names: 'Optional[Sequence[str]]' = None) -> 'int'
       Uniform ensemble-size accessor (''lorax::num_ensemble_members'' analogue). Counts trees for tree models and boosters (''rand_forest'', ''extra_trees'', ''bag_tree'', ''boost_tree'', ''decision_tree'' = 1), fitted memb...

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autofunction:: py_interpret.explain_hybrid

.. autofunction:: py_interpret.is_hybrid_fit

.. autofunction:: py_interpret.partial_effects

.. autofunction:: py_interpret.shap_fact_sheet

.. autofunction:: py_interpret._check_ale_bin_sizes

.. autofunction:: py_interpret.extract_rules

.. autofunction:: py_interpret.active_predictors

.. autofunction:: py_interpret.num_trees

.. autofunction:: py_interpret.rect_split_to_expr

.. autofunction:: py_interpret.combine_rule_elements

.. autofunction:: py_interpret.rule_expression

.. autofunction:: py_interpret.num_ensemble_members

..
   api-autodoc-missing:end
