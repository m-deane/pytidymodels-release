Multi-Series Recursion and Causal Volatility
============================================

``recursive_reg`` with ``engine="skforecast_multiseries"`` fits one recursive lag model to every
series of a stacked panel (``series_col=`` names the panel id) and returns a long forecast frame.
``stoch_vol_reg`` reports its in-sample ``conditional_variance`` as a causal one-step-ahead value
from a particle filter, while ``log_variance`` stays the smoothed state, which looks ahead.
The script below shows both on seeded synthetic data.

.. code-block:: python

   import logging, warnings
   import numpy as np, pandas as pd
   from py_parsnip import recursive_reg, linear_reg, stoch_vol_reg

   warnings.simplefilter("ignore")
   logging.getLogger("pymc").setLevel(logging.ERROR)
   SEED = 103

   # --- A. one recursive model for a stacked panel of four stores ---
   rng = np.random.default_rng(SEED)
   n = 120
   dates = pd.date_range("2024-01-01", periods=n, freq="D")
   stores = {"north": (50, 0.6, 5), "south": (80, 0.8, 8), "east": (35, 0.5, 4), "west": (20, 0.3, 2)}
   frames = []
   for store, (level, phi, amp) in stores.items():
       e = rng.normal(0, 1, n)
       ar = np.zeros(n)
       for t in range(1, n):
           ar[t] = phi * ar[t - 1] + e[t]
       sales = level + amp * np.sin(2 * np.pi * np.arange(n) / 7) + ar
       promo = rng.integers(0, 2, n).astype(float)
       frames.append(pd.DataFrame({"date": dates, "store": store, "promo": promo, "sales": sales}))
   panel = pd.concat(frames, ignore_index=True)
   train = panel[panel["date"] < "2024-04-16"]
   test = panel[panel["date"] >= "2024-04-16"]

   spec = recursive_reg(linear_reg(), lags=7, series_col="store", engine="skforecast_multiseries")
   fit = spec.fit(train, "sales ~ date")
   pred = fit.predict(test)                      # long frame: date index, 'store', '.pred'
   print(pred.shape, list(pred.columns))
   print(pred.head(4).round(2))

   scored = pred.rename_axis("date").reset_index().merge(test, on=["date", "store"])
   print({k: round(float(np.sqrt(np.mean((g[".pred"] - g["sales"]) ** 2))), 2) for k, g in scored.groupby("store")})

   # new_data sets the horizon; a store that was not trained on raises
   try:
       fit.predict(test[test["store"] == "north"].assign(store="central"))
   except ValueError as err:
       print("asked for 'central' ->", str(err).split(". ")[0])

   # --- B. stochastic volatility: one-step (causal) against smoothed variance ---
   rng = np.random.default_rng(SEED)
   n_sv = 150
   h_true = np.zeros(n_sv)
   h_true[0] = -0.5
   shock = rng.normal(0, 0.35, n_sv)
   for t in range(1, n_sv):
       h_true[t] = -0.5 + 0.95 * (h_true[t - 1] + 0.5) + shock[t]
   ret = np.exp(h_true / 2) * rng.standard_normal(n_sv)
   returns = pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=n_sv), "ret": ret})

   sv = stoch_vol_reg(mean="zero").set_engine("pymc", draws=200, tune=200, chains=2, random_seed=SEED)
   sv_out, sv_coefs, sv_stats = sv.fit(returns, "ret ~ date").extract_outputs()
   one_step = sv_out["conditional_variance"].to_numpy()      # E[exp(h_t) | r_1..r_{t-1}], particle filter
   smoothed = np.exp(sv_out["log_variance"].to_numpy())      # uses every return, including later ones

   qlike = lambda v: round(float(np.mean(np.log(v) + ret ** 2 / v)), 3)
   print("qlike: one-step", qlike(one_step), "| true variance", qlike(np.exp(h_true)), "| smoothed", qlike(smoothed))
   print("train qlike row:", round(float(sv_stats.loc[sv_stats["metric"] == "qlike", "value"].iloc[0]), 3))

Output:

.. code-block:: text

   (56, 2) ['store', '.pred']
               store  .pred
   2024-04-16   east  38.77
   2024-04-16  north  52.95
   2024-04-16  south  89.44
   2024-04-16   west  20.61
   {'east': 0.73, 'north': 2.04, 'south': 3.74, 'west': 1.28}
   asked for 'central' -> got ['east', 'north', 'south', 'west']
   qlike: one-step 0.851 | true variance 0.641 | smoothed 0.492
   train qlike row: 0.851

At predict time ``new_data`` only sets the horizon: an unknown or missing series does not raise,
and every trained series is forecast. The smoothed variance scores better than the true variance
of the simulation, which is the mark of look-ahead; the one-step value is the number in the train
``qlike`` row.

See textbook Chapter 103 for the full treatment.
