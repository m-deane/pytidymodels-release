The opt_spec Verb API
=====================

``py_optimize`` can state a prescriptive search as a specification: ``opt_spec(fit, ...)``
starts it, ``set_objective`` / ``add_constraint`` / ``set_engine`` each return a new frozen
``OptSpec``, ``fit()`` runs the search, and ``tidy()`` / ``glance()`` / ``augment()`` read the
``OptimizeResult``. ``fit()`` calls the function entry points (here ``optimize_inputs``), so both
routes give the same answer, and the stored model is never refit.

Spec, Verbs, Fit, Read
----------------------

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   from py_optimize import opt_spec, optimize_inputs

   # Seeded synthetic data: weekly sales from price, promotion, demand and staffing
   rng = np.random.default_rng(99)
   n = 240
   shop = pd.DataFrame({"demand": rng.normal(100, 10, n), "price": rng.uniform(8, 14, n),
                        "promo": rng.uniform(0, 30, n), "staff": rng.integers(2, 9, n)})
   shop["sales"] = (40 + 0.9 * shop["demand"] - 6.0 * shop["price"] + 1.6 * shop["promo"]
                    - 0.04 * shop["promo"] ** 2 + 2.5 * shop["staff"] + rng.normal(0, 3, n))
   shop_fit = (workflow().add_formula("sales ~ demand + price + promo + staff")
               .add_model(linear_reg()).fit(shop))

   baseline = {"demand": 100.0, "price": 11.0, "promo": 10.0, "staff": 5}
   levers = {"price": (8.0, 14.0), "promo": (0.0, 30.0)}
   rule = {"coef": {"promo": 1.0, "price": -2.0}, "ub": -4.0}   # promo <= 2 * price - 4

   # Spec, verbs, fit. Each verb returns a new frozen OptSpec.
   result = (opt_spec(shop_fit, baseline=baseline, decision_vars=levers)
             .set_objective("maximize")
             .add_constraint(rule)
             .set_engine("auto")
             .fit())

   print(result.tidy())
   print(result.glance().round(4).T)
   print(result.augment().round(4))

   # The same problem through the function entry point gives the same answer
   same = optimize_inputs(shop_fit, baseline, levers, objective="maximize",
                          constraints=[rule], method="auto")
   print(result.best_inputs == same.best_inputs, result.predicted == same.predicted)

Output:

.. code-block:: text

     variable  baseline  recommended
   0    price      11.0          8.0
   1    promo      10.0         12.0
                              0
   method               linprog
   predicted           105.6046
   baseline_predicted    86.868
   improvement          18.7367
   n_evals                    2
   converged               True
   solver_success          True
   n_warnings                 1
      .eval  price  promo     .pred  .objective  .violation  .feasible  .best
   0      0   11.0   10.0   86.8680     86.8680         0.0       True  False
   1      1    8.0   12.0  105.6046    105.6046         0.0       True   True
   True True

``tidy()`` is the recommendation (one row per decision variable), ``glance()`` is the one-row
run summary and ``augment()`` has one row per scored candidate, with ``.best`` marking the
returned one. ``set_engine`` names the solver, not the model engine.

``add_decision(name, bounds)`` adds one lever. ``set_args`` carries ``group``, ``fixed``,
``expected_signs``, ``reduce``, ``weights``, ``scorer``, ``roll_forward``, ``history``,
``quantile``, ``alpha`` and ``conf_level``. A name that already has a verb raises at
``set_args``. A name the routed entry point does not take raises at ``fit()``.

See textbook Chapter 99 for the full treatment.

See Also
--------

* :doc:`../api/optimisation` - ``py_optimize`` API reference
