Simulating Trades from a Signal Panel
=====================================

``py_signals.simulate_trades`` turns a monthly fair-value-versus-forward panel into a ledger of
simulated trades: one position per target month, entered when the divergence exceeds a threshold
and closed at a stop, at a convergence level or at settlement. ``random_entry_baseline`` compares
the ledger's total with random entries under the same rules. This is signal assessment on stated
assumptions; it has no position sizing or capital and is not a portfolio backtest.

Threshold on the Tuning Dates, Score on the Holdout
---------------------------------------------------

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_signals import (
       ForwardCurve, Settlements, VintagedForecast, align,
       default_trade_params, random_entry_baseline, simulate_trades, split_as_of_dates,
   )

   # Seeded monthly market: the fair value sees a view that the forward does not.
   rng = np.random.default_rng(100)
   obs = pd.period_range("2016-01", "2023-12", freq="M").to_timestamp(how="end").normalize()
   n = len(obs)
   view, spot = np.zeros(n), np.full(n, 50.0)
   for i in range(1, n):
       view[i] = 0.7 * view[i - 1] + rng.normal(0, 1.0)
       spot[i] = spot[i - 1] + 0.8 * view[i - 1] + rng.normal(0, 1.5)
   fair, fwd, settle = [], [], []
   for i, d in enumerate(obs):
       p0 = d.to_period("M")
       settle.append({"settlement_period": str(p0), "settlement_value": spot[i]})
       for h in range(0, 5):
           key = {"observation_date": d, "target_period": str(p0 + h)}
           fwd.append({**key, "forward_value": spot[i] + (rng.normal(0, 0.3) if h else 0.0)})
           fair.append({**key, "data_vintage": d - pd.Timedelta(days=2),
                        "fair_value": spot[i] + 3.0 * view[i] + rng.normal(0, 0.8)})

   keys = {"observation_date": "observation_date", "target_period": "target_period"}
   panel = align(
       VintagedForecast.from_dataframe(
           pd.DataFrame(fair), value_col="fair_value", data_vintage="data_vintage", **keys),
       ForwardCurve.from_dataframe(pd.DataFrame(fwd), value_col="forward_value", **keys),
       settlements=Settlements.from_dataframe(
           pd.DataFrame(settle), settlement_period="settlement_period",
           value_col="settlement_value"),
       compute_divergence="simple",
   )

   # Defaults are computed on the tuning dates only (first 75% of as-of dates).
   params = default_trade_params(panel, entry_horizon=3)
   cutoff, _ = split_as_of_dates(panel)
   dates = panel.to_dataframe()["observation_date"]
   slices = {
       "tuning": (dates.min(), cutoff),
       "holdout": (cutoff + pd.Timedelta(days=1), dates.max()),
   }
   print("cutoff", cutoff.date(), "threshold", round(params["entry_threshold"], 4),
         "cost", round(params["cost_per_trade"], 4))

   for name, date_range in slices.items():
       result = simulate_trades(
           panel, entry_horizon=3,
           entry_threshold=params["entry_threshold"],
           cost_per_trade=params["cost_per_trade"],
           entry_date_range=date_range,
       )
       null = random_entry_baseline(result, n_sims=1000, seed=0)
       m = result.metrics
       print(name, "trades", m["n_trades"], "of", result.n_candidates,
             "total", round(m["total_pnl"], 3), "hit_rate", round(m["hit_rate"], 3),
             "percentile", round(null["percentile"], 3), "p_value", round(null["p_value"], 3))

   cols = ["target_period", "entry_date", "exit_date", "direction", "exit_reason", "net_pnl"]
   print(result.ledger[cols].round(3).to_string(index=False))

Output:

.. code-block:: text

   cutoff 2021-12-31 threshold 3.945 cost 0.4682
   tuning trades 30 of 72 total 68.024 hit_rate 0.833 percentile 1.0 p_value 0.001
   holdout trades 5 of 21 total 7.113 hit_rate 0.6 percentile 0.956 p_value 0.045
   target_period entry_date  exit_date  direction exit_reason  net_pnl
         2022-07 2022-04-30 2022-07-31          1  settlement   -0.729
         2022-09 2022-06-30 2022-09-30          1  settlement    1.382
         2023-02 2022-11-30 2023-01-31          1 convergence    2.466
         2023-03 2022-12-31 2023-02-28          1 convergence    4.995
         2023-06 2023-03-31 2023-06-30          1  settlement   -1.000

The last five rows are the holdout ledger. The threshold and the cost come from the tuning dates
only; the holdout has 5 trades, so its figures are thin evidence.

See textbook Chapter 100 for the full treatment.
