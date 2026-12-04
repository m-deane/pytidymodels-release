Sensitivity analysis
====================

Fit a linear model on 60 rows, then read permutation importance and a 10%
tornado on the other 20. The test block is under 100 rows, so the result
carries ``small_sample``. Tornado's default is raw; this formula has no
history, so the run is baked.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow

   rng = np.random.default_rng(7)
   n = 80
   price = rng.uniform(2.0, 8.0, n)
   temp = rng.normal(18.0, 4.0, n)
   sales = 20 + 1.4 * price + 0.3 * temp + rng.normal(scale=0.8, size=n)
   data = pd.DataFrame({"price": price, "temp": temp, "sales": sales})
   train, test = data.iloc[:60], data.iloc[60:]
   fit = (
       workflow()
       .add_formula("sales ~ price + temp")
       .add_model(linear_reg())
       .fit(train)
   )

   pfi = fit.sensitivity(test, method="pfi", n_repeats=8)
   print(pfi.scores[["feature", "importance", "importance_std", "rank"]].round(3).to_string(index=False))
   print([item["code"] for item in pfi.metadata["caveats"]])

   tornado = fit.sensitivity(test, method="tornado", shock_pct=0.10)
   print(tornado.perturb)
   print(tornado.scores[["feature", "importance"]].round(3).to_string(index=False))
   print(tornado.curves[["feature", "feature_value", "effect"]].round(3).to_string(index=False))

.. code-block:: text

   feature  importance  importance_std  rank
     price       2.147           0.492     1
      temp       0.274           0.057     2
   ['small_sample']
   baked
   feature  importance
     price       1.395
      temp       0.937
   feature  feature_value  effect
     price           -0.1  -0.697
     price            0.1   0.697
      temp           -0.1  -0.468
      temp            0.1   0.468

Price leads both tables. The tornado effects are symmetric because the model
is linear: +10% and -10% move the prediction by the same amount with opposite
sign. The PFI gap (2.147 against 0.274) is a drop in R squared, not dollars.
See :doc:`../user_guide/sensitivity` for the rest of the methods, and textbook
chapters 34 and 63 to 69 plus 112 to 117 for the gasoil walk-through.
