Calibrators and Forecast Comparison
===================================

Three checks that sit between fitting a model and reporting on it. A calibrator fitted on
held-out rows repairs over-confident probabilities, ``BacktestResults.diebold_mariano_test()``
tests whether one backtested workflow is more accurate than another, and
``py_yardstick.resolve_metric_direction`` refuses to rank by a metric whose best value is a target.

Calibrate, Compare, Rank
------------------------

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_backtest import VintageCV, create_vintage_data
   from py_parsnip import boost_tree, linear_reg
   from py_workflows import cal_apply, workflow
   from py_workflowsets import WorkflowSet
   from py_yardstick import (brier_score, expected_calibration_error, metric_set, rmse,
                             bias, roc_auc, resolve_metric_direction)

   # 1. Calibrate a boosted tree on 300 held-out rows
   rng = np.random.default_rng(101)
   X = rng.normal(size=(1500, 4))
   p_true = 1 / (1 + np.exp(-(1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.6 * X[:, 2] * X[:, 3])))
   clf = pd.DataFrame(X, columns=["x1", "x2", "x3", "x4"])
   clf["y"] = (rng.uniform(size=1500) < p_true).astype(int)
   train, held, test = clf.iloc[:800], clf.iloc[800:1100], clf.iloc[1100:]
   wf = workflow().add_formula("y ~ x1 + x2 + x3 + x4").add_model(
       boost_tree(trees=100, tree_depth=4, learn_rate=0.5)
       .set_mode("classification").set_engine("xgboost", n_jobs=1))
   raw = wf.fit(train).predict(test, type="prob")
   cal_fit = wf.add_postprocessor(calibrate="logistic").fit(train, data_calibration=held)
   adjusted = cal_apply(cal_fit.calibrator, raw)   # same as cal_fit.predict(test, type="prob")
   for name, frame in [("raw", raw), ("calibrated", adjusted)]:
       vals = [round(float(f(test["y"], frame[".pred_1"])["value"].iloc[0]), 4)
               for f in (brier_score, expected_calibration_error, roc_auc)]
       print(f"{name:10s} brier, ece, roc_auc = {vals}")

   # 2. Diebold-Mariano test on a vintage backtest of two workflows
   g = np.random.default_rng(101)
   x, z = np.zeros(96), np.zeros(96)
   for t in range(1, 96):
       x[t] = 0.7 * x[t - 1] + g.normal()
       z[t] = 0.8 * z[t - 1] + g.normal()
   final = pd.DataFrame({"date": pd.date_range("2017-01-01", periods=96, freq="MS"),
                         "y": 20 + 2.0 * x + 1.2 * z + g.normal(0, 1.5, 96),
                         "x": x + 10, "z": z + 10})
   vint = create_vintage_data(final, date_column="date", n_revisions=2, revision_std=0.01,
                              revision_lag="1 month", seed=101)
   cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=48, assess=3,
                  expanding=True, outcome_col="y", future_predictors="persistence")
   ws = WorkflowSet.from_cross(preproc={"full": "y ~ x + z", "x_only": "y ~ x"},
                               models={"lm": linear_reg()})
   bt = ws.fit_backtests(cv, metrics=metric_set(rmse, bias))
   dm = bt.diebold_mariano_test("full_lm", "x_only_lm")
   print("DM:", round(dm["statistic"], 4), round(dm["p_value"], 4), dm["winner"],
         "| n_obs", dm["n_obs"], "h", dm["h"])
   fold = bt.test_model_significance("full_lm", "x_only_lm")
   print("fold-level t-test:", fold["dm_statistic"], fold["p_value"], fold["winner"])

   # 3. A target-valued metric cannot rank
   print(resolve_metric_direction("rmse"))
   try:
       bt.rank_results("bias")
   except ValueError as exc:
       print("ValueError:", exc)

Output:

.. code-block:: text

   raw        brier, ece, roc_auc = [0.2411, 0.1856, 0.734]
   calibrated brier, ece, roc_auc = [0.2097, 0.0365, 0.734]
   DM: -2.1806 0.0342 full_lm | n_obs 48 h 3
   fold-level t-test: -2.0974 0.0533 tie
   minimize
   ValueError: 'bias' is best when closest to 0.0, not when largest or smallest, so it cannot rank candidates. Rank by a loss (e.g. winkler_score for intervals, mae for bias) or call register_metric_direction() to opt in.

Calibration lowers the Brier score and the calibration error and leaves ``roc_auc`` unchanged.
The per-prediction Diebold-Mariano test and the fold-level paired t-test reach different
verdicts on the same backtest.

See textbook Chapter 101 for the full treatment.
