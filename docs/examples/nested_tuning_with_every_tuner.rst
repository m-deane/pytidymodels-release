Nested Tuning with Every Tuner
==============================

Nested cross-validation scores a whole "tune, then pick" procedure on rows the
tuning never saw. This example runs three of the seven nested tuners (win-loss
racing, simulated annealing and a genetic search) on one seeded design through
the generic ``nested_tune(..., tuner=...)`` dispatch, compares their outer
scores and cost, and fits the deployable model with ``nested_final_fit()``.

The data are synthetic and seeded. A nested race repeats under the same
``seed=``; ``control_race(randomize=False)`` also keeps the inner folds in
their built order.

.. code-block:: python

   import warnings
   import numpy as np, pandas as pd
   from py_parsnip import linear_reg
   from py_rsample import nested_resamples, vfold_cv
   from py_tune import (TUNERS, nested_tune, nested_final_fit, control_genetic, control_race,
                        control_sim_anneal, tune)
   from py_workflows import workflow
   from py_yardstick import metric_set, rmse
   warnings.filterwarnings("ignore")

   rng = np.random.default_rng(102)
   n = 180
   df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n),
                      "x3": rng.normal(size=n)})
   df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(scale=0.6, size=n)

   wf = (workflow().add_formula("y ~ x1 + x2 + x3")
         .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn")))
   design = nested_resamples(df, vfold_cv, vfold_cv,
                             outside_args={"v": 3, "seed": 1}, inside_args={"v": 6, "seed": 2})

   pi = {"penalty": {"range": (0.001, 1.0), "trans": "log"}, "mixture": {"range": (0.0, 1.0)}}
   grid = pd.DataFrame({"penalty": [0.001, 0.01, 0.1, 0.3, 1.0, 1.0, 2.0, 3.0],
                        "mixture": [0.5, 0.5, 0.5, 1.0, 0.0, 1.0, 1.0, 1.0]})
   tuner_args = {
       "race_win_loss": {"grid": grid, "control": control_race(burn_in=2, randomize=False)},
       "sim_anneal": {"param_info": pi, "initial": {"penalty": 0.1, "mixture": 0.5},
                      "control": control_sim_anneal(max_iter=8)},
       "genetic": {"param_info": pi,
                   "control": control_genetic(population_size=6, n_generations=3)},
   }

   print(sorted(TUNERS))
   runs, rows = {}, []
   for name, args in tuner_args.items():
       runs[name] = nested_tune(wf, design, tuner=name, tuner_args=args,
                                metrics=metric_set(rmse), seed=7)
       m = runs[name].collect_metrics().iloc[0]
       rows.append({"tuner": name, "mean": round(m["mean"], 4), "std_err": round(m["std_err"], 4),
                    "inner_fits": len(runs[name].collect_inner_metrics()),
                    "completed": all(runs[name].completed)})
   print(pd.DataFrame(rows).to_string(index=False))
   print(runs["genetic"].collect_selections().round(4).to_string(index=False))

   final = nested_final_fit(runs["genetic"], wf)
   print({k: round(v, 4) for k, v in final.selected.items()}, final.tuning_seed, final.fit_seed)

Output:

.. code-block:: text

   ['bayes', 'genetic', 'grid', 'race_anova', 'race_win_loss', 'random', 'sim_anneal']
           tuner   mean  std_err  inner_fits  completed
   race_win_loss 0.5774   0.0270         134       True
      sim_anneal 0.5905   0.0411         162       True
         genetic 0.5792   0.0279         324       True
   outer_id  mixture  penalty metric   mean
     Fold01   0.3792   0.0010   rmse 0.5996
     Fold02   0.3016   0.0163   rmse 0.5597
     Fold03   0.1799   0.0045   rmse 0.5981
   {'mixture': 0.5533, 'penalty': 0.0168} 1370339627 1421875003

The outer means are within 0.014 of each other, well inside their standard
errors; the tuners differ in the number of inner fits they spend.

See textbook Chapter 102 for the full treatment.
