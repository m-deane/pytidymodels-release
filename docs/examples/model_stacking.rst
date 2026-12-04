Model Stacking Examples
=======================

Examples for model ensembling via stacking.

Basic Stacking
--------------

.. code-block:: python

   import pandas as pd
   from py_stacks import stacks
   from py_parsnip import linear_reg, rand_forest, boost_tree

   # Fit base models
   fit1 = linear_reg().fit(train, "y ~ .")
   fit2 = rand_forest(trees=100).fit(train, "y ~ .")
   fit3 = boost_tree(trees=100).fit(train, "y ~ .")

   # Each candidate frame pairs a model's predictions with the observed target;
   # pass fitted_models so the blend can predict on new data.
   def candidate(fit):
       return pd.DataFrame({
           ".pred": fit.predict(train)[".pred"].values,
           "actual": train["y"].values,
       })

   # Stack and blend with an elastic-net meta-learner
   stack_fit = (
       stacks()
       .add_candidates(candidate(fit1), name="linear_reg", fitted_models={"linear_reg": fit1})
       .add_candidates(candidate(fit2), name="rand_forest", fitted_models={"rand_forest": fit2})
       .add_candidates(candidate(fit3), name="boost_tree", fitted_models={"boost_tree": fit3})
       .blend_predictions(penalty=0.1, mixture=0.5, non_negative=True)
   )

   # View weights
   weights = stack_fit.get_model_weights()
   print(weights)

   # Predict
   predictions = stack_fit.predict(test)

See Also
--------

* :doc:`../api/stacks` - Stacking API
