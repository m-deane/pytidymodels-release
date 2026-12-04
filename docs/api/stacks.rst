py-stacks: Model Ensembling
=============================

The ``py_stacks`` package provides model ensembling via stacking with elastic net meta-learning.

Core Classes
------------

.. autoclass:: py_stacks.Stacks
   :members:
   :undoc-members:
   :show-inheritance:

Main Functions
--------------

.. autoclass:: py_stacks.BlendedStack
   :members:
   :show-inheritance:

.. autoclass:: py_stacks.SimpleEnsemble
   :members:
   :show-inheritance:

Examples
--------

Basic Stacking
~~~~~~~~~~~~~~

.. code-block:: python

   import pandas as pd
   from py_stacks import stacks
   from py_parsnip import linear_reg, rand_forest, boost_tree

   # Fit base models
   fit1 = linear_reg().fit(train_data, "y ~ .")
   fit2 = rand_forest(trees=100).fit(train_data, "y ~ .")
   fit3 = boost_tree(trees=100).fit(train_data, "y ~ .")

   # A candidate frame pairs each model's predictions (``.pred``) with the
   # observed target (``actual``). Pass ``fitted_models`` so the blended stack
   # can regenerate base predictions on new data.
   def candidate(fit):
       return pd.DataFrame({
           ".pred": fit.predict(train_data)[".pred"].values,
           "actual": train_data["y"].values,
       })

   # Build the stack and blend with an elastic-net meta-learner.
   stack_fit = (
       stacks()
       .add_candidates(candidate(fit1), name="linear_reg", fitted_models={"linear_reg": fit1})
       .add_candidates(candidate(fit2), name="rand_forest", fitted_models={"rand_forest": fit2})
       .add_candidates(candidate(fit3), name="boost_tree", fitted_models={"boost_tree": fit3})
       .blend_predictions(penalty=0.1, mixture=0.5, non_negative=True)
   )

   # Predict on new data
   predictions = stack_fit.predict(test_data)

.. note::

   The candidates above are **in-sample** predictions, which can let the
   meta-learner overfit (the stack emits a leakage warning). For production
   stacking, build each candidate frame from **out-of-fold** predictions
   instead (see *Cross-Validation Stacking* below).

Model Weights
~~~~~~~~~~~~~

.. code-block:: python

   # Get model weights
   weights = stack_fit.get_model_weights()
   print(weights)
   #          model    weight  contribution_pct
   # 0   boost_tree  0.450000             45.00
   # 1  rand_forest  0.325000             32.50
   # 2   linear_reg  0.225000             22.50
   # 3  (Intercept)  0.001000               NaN

   # Visualize weights
   from py_visualize import plot_model_weights
   fig = plot_model_weights(weights)
   fig.show()

.. image:: ../_static/images/examples/stacks_weights.png
   :alt: Bar chart showing elastic net meta-learner weights for three stacked models (Random Forest, XGBoost, Linear)
   :width: 100%
   :align: center

Non-Negative Weights
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Force non-negative weights (no negative contributions)
   stack_fit = (
       stacks()
       .add_candidates(candidate(fit1), name="linear_reg", fitted_models={"linear_reg": fit1})
       .add_candidates(candidate(fit2), name="rand_forest", fitted_models={"rand_forest": fit2})
       .blend_predictions(
           penalty=0.1,
           mixture=0.5,
           non_negative=True,  # Ensures all weights >= 0
       )
   )

   # Weights are >= 0
   weights = stack_fit.get_model_weights()

Cross-Validation Stacking
~~~~~~~~~~~~~~~~~~~~~~~~~~

For leakage-free stacking, build each candidate frame from **out-of-fold**
predictions: fit each base model on every training fold and predict its held-out
fold, then concatenate. The meta-learner is trained on predictions no base model
ever saw during fitting.

.. code-block:: python

   import pandas as pd
   from py_rsample import vfold_cv
   from py_stacks import stacks

   folds = vfold_cv(train_data, v=5)

   def oof_candidate(spec):
       """Out-of-fold predictions for one model spec, aligned with the target."""
       parts = []
       for i, fold in enumerate(folds):
           fold_train, fold_test = fold.training(), fold.testing()
           fit = spec.fit(fold_train, "y ~ .")
           preds = fit.predict(fold_test)
           parts.append(pd.DataFrame({
               ".pred": preds[".pred"].values,
               "actual": fold_test["y"].values,
               ".fold": i,   # marks these as out-of-fold predictions
           }))
       return pd.concat(parts, ignore_index=True)

   # Refit each spec on the full training set for prediction on new data.
   fit1_full = linear_reg().fit(train_data, "y ~ .")
   fit2_full = rand_forest(trees=100).fit(train_data, "y ~ .")

   stack_fit = (
       stacks()
       .add_candidates(oof_candidate(linear_reg()), name="linear_reg",
                       fitted_models={"linear_reg": fit1_full})
       .add_candidates(oof_candidate(rand_forest(trees=100)), name="rand_forest",
                       fitted_models={"rand_forest": fit2_full})
       .blend_predictions(penalty=0.1, mixture=0.5, non_negative=True)
   )

Evaluate Stack
~~~~~~~~~~~~~~

.. code-block:: python

   # Ensemble performance metrics (computed on the candidate/training data)
   metrics = stack_fit.get_metrics()
   print(metrics)
   #      metric     value
   # 0      rmse  1.234000
   # 1       mae  0.987654
   # 2  r_squared  0.920000

   # Built-in comparison of the ensemble against each base candidate
   comparison = stack_fit.compare_to_candidates()
   print(comparison)
   #         model      rmse       mae  r_squared
   # 0    Ensemble  1.234000  0.987654   0.920000
   # 1  linear_reg  1.567000  1.234000   0.890000
   # 2  rand_forest  1.456000  1.123000   0.900000

BlendedStack
~~~~~~~~~~~~

.. autoclass:: py_stacks.stacks.BlendedStack
   :members:
   :undoc-members:
   :show-inheritance:

**BlendedStack.predict()**

Generate ensemble predictions by collecting predictions from each base model
and applying learned stacking weights.

.. code-block:: python

   from py_stacks import stacks

   # Build a stack with fitted models for prediction
   stack = (
       stacks()
       .add_candidates(
           linear_preds, name="linear",
           fitted_models={"linear": linear_fit}
       )
       .add_candidates(
           tree_preds, name="tree",
           fitted_models={"tree": tree_fit}
       )
       .blend_predictions(penalty=0.01, mixture=1.0, non_negative=True)
   )

   # Predict on new data
   predictions = stack.predict(test_data)
   print(predictions)
   #       .pred
   # 0  45.230
   # 1  52.110
   # 2  48.900

**BlendedStack.get_model_weights()**

Extract and interpret meta-learner weights showing each base model's contribution.

.. code-block:: python

   weights = stack.get_model_weights()
   print(weights)
   #        model     weight  contribution_pct
   # 0     linear   0.450000            60.00
   # 1       tree   0.300000            40.00
   # 2  (Intercept)  1.234000             NaN

**BlendedStack.get_metrics()**

Calculate ensemble performance metrics on the training/CV data.

.. code-block:: python

   metrics = stack.get_metrics()
   print(metrics)
   #      metric     value
   # 0      rmse  1.234000
   # 1       mae  0.987654
   # 2  r_squared  0.920000

SimpleEnsemble
~~~~~~~~~~~~~~

.. autoclass:: py_stacks.stacks.SimpleEnsemble
   :members:
   :undoc-members:
   :show-inheritance:

Simple weighted-average ensemble without meta-learning.

.. code-block:: python

   from py_stacks.stacks import SimpleEnsemble

   # Create ensemble with custom weights
   ensemble = SimpleEnsemble(
       models={"linear": linear_fit, "tree": tree_fit, "boost": boost_fit},
       weights={"linear": 0.3, "tree": 0.3, "boost": 0.4}
   )

   # Predict on new data
   predictions = ensemble.predict(test_data)

   # Equal-weight ensemble (omit weights parameter)
   equal_ensemble = SimpleEnsemble(
       models={"linear": linear_fit, "tree": tree_fit}
   )
   predictions = equal_ensemble.predict(test_data)

   # Inspect weights
   weights = equal_ensemble.get_model_weights()
   print(weights)
   #      model  weight
   # 0   linear     0.5
   # 1     tree     0.5

Full Evaluation Example
~~~~~~~~~~~~~~~~~~~~~~~

End-to-end stacking workflow with ``extract_outputs()`` pattern:

.. code-block:: python

   from py_stacks import stacks
   from py_parsnip import linear_reg, rand_forest, boost_tree
   from py_workflows import workflow
   from py_rsample import vfold_cv
   from py_yardstick import metric_set, rmse, mae, r_squared

   # 1. Define and fit base models
   wf_linear = workflow().add_formula("y ~ .").add_model(linear_reg())
   wf_rf = workflow().add_formula("y ~ .").add_model(rand_forest(trees=200))
   wf_boost = workflow().add_formula("y ~ .").add_model(boost_tree(trees=100))

   fit_linear = wf_linear.fit(train_data)
   fit_rf = wf_rf.fit(train_data)
   fit_boost = wf_boost.fit(train_data)

   # 2. Generate out-of-fold predictions for stacking
   fit_linear_eval = fit_linear.evaluate(train_data)
   fit_rf_eval = fit_rf.evaluate(train_data)
   fit_boost_eval = fit_boost.evaluate(train_data)

   out_linear, _, _ = fit_linear_eval.extract_outputs()
   out_rf, _, _ = fit_rf_eval.extract_outputs()
   out_boost, _, _ = fit_boost_eval.extract_outputs()

   # 3. Build and blend the stack
   blended = (
       stacks()
       .add_candidates(out_linear, name="linear", fitted_models={"linear": fit_linear})
       .add_candidates(out_rf, name="rf", fitted_models={"rf": fit_rf})
       .add_candidates(out_boost, name="boost", fitted_models={"boost": fit_boost})
       .blend_predictions(penalty=0.01, mixture=1.0, non_negative=True)
   )

   # 4. Inspect model weights
   weights = blended.get_model_weights()
   print(weights)

   # 5. Predict on test data
   predictions = blended.predict(test_data)

   # 6. Compare ensemble to individual candidates
   comparison = blended.compare_to_candidates()
   print(comparison)

Read next
---------

..
   api-read-next:start

``blend_predictions`` learns weights on out-of-fold predictions.

* :doc:`Model stacking <../examples/model_stacking>`
* Textbook chapter ``70-stacking-out-of-fold`` (Stacking out of fold)
* Textbook chapter ``71-stack-uncertainty-and-limits`` (Stack uncertainty and limits)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   stacks() -> 'Stacks'
       Create empty stacking ensemble. The R flow is ''add_candidates'' → ''blend_predictions'' → ''fit_members''. ''fit_members(train)'' refits only members whose stacking coefficient is not 0, on the full training set. Whe...
   Stacks(candidates: List[pandas.core.frame.DataFrame] = <factory>, candidate_names: List[str] = <factory>, meta_learner: Optional[Any] = None, blend_fit: Optional[ForwardRef('BlendedStack')] = None, fitted_models: Dict[str, Any] = <factory>, model_defs: Dict[str, Any] = <factory>, train_data: Optional[pandas.core.frame.DataFrame] = None) -> None
       Model stacking/ensembling container. Collects predictions from base models (candidates) and learns optimal weights via meta-learning (elastic net regularization). Attributes ---------- candidates : list List of candid...
   BlendedStack(stacks: py_stacks.stacks.Stacks, meta_learner: Any, feature_names: List[str], member_models: Dict[str, Any] = <factory>, meta_columns: Optional[List[str]] = None, needs_fit_members: bool = False, members_fitted: bool = False, tuning_results: Optional[pandas.core.frame.DataFrame] = None, best_params: Optional[Dict[str, Any]] = None) -> None
       Fitted stacked ensemble. Represents a complete ensemble with trained meta-learner that can make predictions and report model weights. Attributes ---------- stacks : Stacks Parent Stacks object with candidate models me...
   SimpleEnsemble(models: Dict[str, Any], weights: Optional[Dict[str, float]] = None, type: str = 'mean', scale_loadings: bool = True, _is_fitted: bool = False, _calibration_residuals: Optional[numpy.ndarray] = None) -> None
       Simple model ensemble with equal or custom weights. Combines predictions from multiple fitted models via weighted averaging (or an unweighted median) without the full stacking/meta-learning machinery. Mirrors modeltim...
   NestedEnsemble(models: Dict[str, Any], type: str = 'average', average: str = 'mean', test_data: Optional[pandas.core.frame.DataFrame] = None, metric: str = 'rmse', loadings: Optional[List[float]] = None, model_id_sel: Optional[int] = None, scale_loadings: bool = True, outcome: Optional[str] = None, group_weights: Optional[Dict[Any, Dict[str, float]]] = None) -> None
       Per-group ensemble of several ''NestedWorkflowFit'' members. Python counterpart of modeltime.ensemble ''ensemble_nested_average()'' and ''ensemble_nested_weighted()''. Every member is a ''Workflow.fit_nested()'' resul...

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autoclass:: py_stacks.NestedEnsemble
   :no-members:
   :no-inherited-members:

..
   api-autodoc-missing:end
