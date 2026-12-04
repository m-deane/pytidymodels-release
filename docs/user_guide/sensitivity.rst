Model Sensitivity Analysis
==========================


py-tidymodels includes ``py_sensitivity``, a first-class package for perturbation-based
sensitivity analysis. It exposes analysis methods as a unified API on
``ModelFit``, ``WorkflowFit``, ``NestedWorkflowFit``, and ``WorkflowSet``.

Where sensitivity fits in the workflow
--------------------------------------


Sensitivity is a check on a fitted model, after ``fit()`` and after you have scored the test split.

1. Split with ``initial_time_split`` (or another resampler) before fitting.
2. Fit on the training rows only.
3. ``evaluate()`` the test split.
4. Call ``sensitivity()`` on that same test split.
5. Write the story (``ModelStory.analyze_importance(method="permutation")`` calls PFI with ``caveats=False``).

Raw-path time-series engines raise ``NotImplementedError`` from ``explain_plot``. On those fits use ``method="pfi"`` or ``method="pdp"``.

``method="sobol"`` is not registered. ``method="scenario"`` is not registered either. Shocks are ``method="oat"``, ``"tornado"`` or ``"elasticity"``. Morris (``n_trajectories``, ``morris_levels``) needs the ``[sensitivity]`` extra (SALib).

Overview
--------


The py-sensitivity package provides:

* Sensitivity engines covering global importance, local effects, and scenario shocks
* Unified ``sensitivity()`` dispatcher and ``.sensitivity()`` attachment methods
* ``compare_sensitivity(fits, data, method)`` for cross-model comparisons. ``data`` is required.
* ``WorkflowSet.sensitivity(train_data, eval_data, method)`` to fit every workflow and score it
* Plot helpers on ``SensitivityResult.plot``
* Optional extras: ``pip install -e ".[sensitivity]"`` for SALib (Morris) and PyALE

Supported Methods
-----------------


.. list-table::
   :header-rows: 1

   * - Method
     - Description
     - Perturb strategy
     - Key output columns
   * - ``pfi``
     - Permutation Feature Importance — shuffles each feature and measures metric drop
     - baked
     - ``feature``, ``importance``, ``rank``
   * - ``pdp``
     - Partial Dependence Plot — marginalises over the other predictors
     - raw (baked on a formula fit with no history)
     - ``feature``, ``importance`` on scores; ``feature_value``, ``effect`` on curves
   * - ``ice``
     - Individual Conditional Expectation — one curve per row
     - raw (same fallback as PDP)
     - ``feature``, ``importance``, ``importance_std``; curves carry ``observation_id``
   * - ``ale``
     - Accumulated Local Effects — local alternative to PDP for correlated features
     - baked
     - ``feature``, ``importance``; curves carry ``feature_value``, ``effect``
   * - ``pdp_2d``
     - Joint partial dependence for one pair
     - baked
     - ``feature`` is ``a:b``; curves carry ``feature_value`` and ``feature_value_2``
   * - ``ale_2d``
     - Second-order ALE for one pair
     - baked
     - same shape as ``pdp_2d``, empty cells where no rows fall
   * - ``h_statistic``
     - Friedman's H for named pairs
     - baked
     - ``importance`` is H squared
   * - ``oat``
     - One-At-a-Time — shock each feature on a grid while holding others constant
     - raw
     - ``feature``, ``importance``, ``direction``
   * - ``tornado``
     - Tornado diagram — symmetric ±shock bars
     - raw
     - ``feature``, low and high effects on the curves frame
   * - ``elasticity``
     - Percentage change in prediction per 1% change in feature value
     - raw
     - ``feature``, ``importance``, ``sign_elasticity``
   * - ``morris``
     - Morris elementary effects (requires SALib)
     - raw
     - ``feature``, ``mu``, ``mu_star``, ``sigma``


There is no ``method="scenario"`` dispatcher. Named shocks are expressed with ``oat`` (``shock_grid``), ``tornado`` (``shock_pct``), or ``elasticity`` (``shock_pct``).

Quick Start
-----------


.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   
   rng = np.random.default_rng(0)
   n = 40
   price = rng.uniform(1.0, 5.0, n)
   temp = rng.normal(20.0, 3.0, n)
   promo = rng.uniform(0.0, 1.0, n)
   sales = 10 + 1.5 * price + 0.2 * temp + 2.0 * promo + rng.normal(scale=0.4, size=n)
   data = pd.DataFrame({"price": price, "temp": temp, "promo": promo, "sales": sales})
   train, test = data.iloc[:30], data.iloc[30:]
   fit = (
       workflow()
       .add_formula("sales ~ price + temp + promo")
       .add_model(linear_reg())
       .fit(train)
   )
   
   result = fit.sensitivity(test, method="pfi", n_repeats=3, metric="rmse")
   print(result.scores[["feature", "importance", "rank"]].to_string(index=False))
   
   result = fit.sensitivity(test, method="pdp", variables=["price"], grid_resolution=6)
   print(type(result.plot(plot_type="curve_line")).__name__)
   
   result = fit.sensitivity(test, method="tornado", shock_pct=0.10)
   print(type(result.plot(plot_type="tornado_chart")).__name__)


PFI — Permutation Feature Importance
------------------------------------


.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   
   rng = np.random.default_rng(0)
   n = 40
   price = rng.uniform(1.0, 5.0, n)
   temp = rng.normal(20.0, 3.0, n)
   promo = rng.uniform(0.0, 1.0, n)
   sales = 10 + 1.5 * price + 0.2 * temp + 2.0 * promo + rng.normal(scale=0.4, size=n)
   data = pd.DataFrame({"price": price, "temp": temp, "promo": promo, "sales": sales})
   train, test = data.iloc[:30], data.iloc[30:]
   fit = workflow().add_formula("sales ~ price + temp + promo").add_model(linear_reg()).fit(train)
   result = fit.sensitivity(test, method="pfi", n_repeats=3, metric="rmse")
   print(result.scores[["feature", "importance", "rank"]].to_string(index=False))
   print(type(result.plot(plot_type="importance_bar")).__name__)


Parameters:

* ``n_repeats`` (int, default 10): shuffle repetitions per feature
* ``metric`` (str or None): yardstick-style score used to measure the drop. ``None`` uses R².
* ``variables`` (list, optional): restrict to named features; default = all resolvable predictors

PDP — Partial Dependence
------------------------


.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   
   rng = np.random.default_rng(0)
   n = 40
   price = rng.uniform(1.0, 5.0, n)
   temp = rng.normal(20.0, 3.0, n)
   promo = rng.uniform(0.0, 1.0, n)
   sales = 10 + 1.5 * price + 0.2 * temp + 2.0 * promo + rng.normal(scale=0.4, size=n)
   data = pd.DataFrame({"price": price, "temp": temp, "promo": promo, "sales": sales})
   train, test = data.iloc[:30], data.iloc[30:]
   fit = workflow().add_formula("sales ~ price + temp + promo").add_model(linear_reg()).fit(train)
   result = fit.sensitivity(test, method="pdp", variables=["price", "temp"], grid_resolution=6)
   print(result.curves[["feature", "feature_value", "effect"]].head(4).to_string(index=False))
   print(type(result.plot(plot_type="curve_line")).__name__)


ICE — Individual Conditional Expectation
----------------------------------------


``sample_size`` caps how many observation curves are traced. The default cap is 50.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   
   rng = np.random.default_rng(0)
   n = 40
   price = rng.uniform(1.0, 5.0, n)
   temp = rng.normal(20.0, 3.0, n)
   promo = rng.uniform(0.0, 1.0, n)
   sales = 10 + 1.5 * price + 0.2 * temp + 2.0 * promo + rng.normal(scale=0.4, size=n)
   data = pd.DataFrame({"price": price, "temp": temp, "promo": promo, "sales": sales})
   train, test = data.iloc[:30], data.iloc[30:]
   fit = workflow().add_formula("sales ~ price + temp + promo").add_model(linear_reg()).fit(train)
   result = fit.sensitivity(
       test, method="ice", variables=["price"], sample_size=6, grid_resolution=5
   )
   print(result.curves.head(3).to_string(index=False))
   print(type(result.plot(plot_type="curve_line")).__name__)


ALE — Accumulated Local Effects
-------------------------------


ALE is the local alternative to PDP when predictors are correlated.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   
   rng = np.random.default_rng(0)
   n = 40
   price = rng.uniform(1.0, 5.0, n)
   temp = 15.0 + price + rng.normal(scale=0.4, size=n)
   promo = rng.uniform(0.0, 1.0, n)
   sales = 10 + 1.5 * price + 0.2 * temp + 2.0 * promo + rng.normal(scale=0.4, size=n)
   data = pd.DataFrame({"price": price, "temp": temp, "promo": promo, "sales": sales})
   train, test = data.iloc[:30], data.iloc[30:]
   fit = workflow().add_formula("sales ~ price + temp + promo").add_model(linear_reg()).fit(train)
   result = fit.sensitivity(test, method="ale", variables=["price"])
   print(result.scores[["feature", "importance"]].to_string(index=False))
   print(type(result.plot(plot_type="curve_line")).__name__)


OAT and Tornado
---------------


``oat`` sweeps ``shock_grid`` (fractional shocks by default). ``tornado`` uses one symmetric ``shock_pct``.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   
   rng = np.random.default_rng(0)
   n = 40
   price = rng.uniform(1.0, 5.0, n)
   temp = rng.normal(20.0, 3.0, n)
   promo = rng.uniform(0.0, 1.0, n)
   sales = 10 + 1.5 * price + 0.2 * temp + 2.0 * promo + rng.normal(scale=0.4, size=n)
   data = pd.DataFrame({"price": price, "temp": temp, "promo": promo, "sales": sales})
   train, test = data.iloc[:30], data.iloc[30:]
   fit = workflow().add_formula("sales ~ price + temp + promo").add_model(linear_reg()).fit(train)
   
   oat = fit.sensitivity(test, method="oat", shock_grid=[-0.1, 0.0, 0.1])
   print(oat.scores[["feature", "importance", "direction"]].to_string(index=False))
   
   tornado = fit.sensitivity(test, method="tornado", shock_pct=0.10)
   print(tornado.scores[["feature", "importance"]].to_string(index=False))
   print(type(tornado.plot(plot_type="tornado_chart")).__name__)


Elasticity
----------


``shock_pct`` is the fractional input move. Importance is the absolute elasticity. The baseline prediction mean must not be near zero, or the elasticities come back as ``NaN``.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   
   rng = np.random.default_rng(0)
   n = 40
   price = rng.uniform(1.0, 5.0, n)
   temp = rng.normal(20.0, 3.0, n)
   promo = rng.uniform(0.0, 1.0, n)
   sales = 10 + 1.5 * price + 0.2 * temp + 2.0 * promo + rng.normal(scale=0.4, size=n)
   data = pd.DataFrame({"price": price, "temp": temp, "promo": promo, "sales": sales})
   train, test = data.iloc[:30], data.iloc[30:]
   fit = workflow().add_formula("sales ~ price + temp + promo").add_model(linear_reg()).fit(train)
   result = fit.sensitivity(test, method="elasticity", shock_pct=0.01)
   print(result.scores[["feature", "importance", "sign_elasticity"]].to_string(index=False))


Morris Elementary Effects
-------------------------


Morris screening needs SALib (``pip install -e ".[sensitivity]"``). Without it the engine raises ``SensitivityError``.

.. code-block:: bash

   pip install -e ".[sensitivity]"


.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   
   rng = np.random.default_rng(0)
   n = 40
   price = rng.uniform(1.0, 5.0, n)
   temp = rng.normal(20.0, 3.0, n)
   promo = rng.uniform(0.0, 1.0, n)
   sales = 10 + 1.5 * price + 0.2 * temp + 2.0 * promo + rng.normal(scale=0.4, size=n)
   data = pd.DataFrame({"price": price, "temp": temp, "promo": promo, "sales": sales})
   train, test = data.iloc[:30], data.iloc[30:]
   fit = workflow().add_formula("sales ~ price + temp + promo").add_model(linear_reg()).fit(train)
   try:
       import SALib  # noqa: F401
   except ImportError as exc:
       print("Morris needs SALib:", exc)
   else:
       result = fit.sensitivity(test, method="morris", n_trajectories=4, morris_levels=4)
       print(result.scores[["feature", "importance"]].to_string(index=False))
       print(type(result.plot(plot_type="morris_ee_scatter")).__name__)


Shock Grids
-----------


OAT is the shock-grid method. Each entry of ``shock_grid`` is a fractional change (``shock_type="proportional"``, the default), an additive change, or a change in standard deviations (``shock_type="sd"``).

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   
   rng = np.random.default_rng(0)
   n = 40
   price = rng.uniform(1.0, 5.0, n)
   temp = rng.normal(20.0, 3.0, n)
   promo = rng.uniform(0.0, 1.0, n)
   sales = 10 + 1.5 * price + 0.2 * temp + 2.0 * promo + rng.normal(scale=0.4, size=n)
   data = pd.DataFrame({"price": price, "temp": temp, "promo": promo, "sales": sales})
   train, test = data.iloc[:30], data.iloc[30:]
   fit = workflow().add_formula("sales ~ price + temp + promo").add_model(linear_reg()).fit(train)
   result = fit.sensitivity(
       test,
       method="oat",
       variables=["price"],
       shock_grid=[-0.10, 0.0, 0.10, 0.20],
   )
   print(result.curves[["feature", "feature_value", "effect"]].to_string(index=False))


WorkflowSet — Multi-Model Sensitivity
-------------------------------------


``WorkflowSet`` has no ``fit()`` method. ``sensitivity(train_data, eval_data, ...)`` fits each workflow on ``train_data`` and scores ``eval_data``. Pass ``fits={wflow_id: WorkflowFit}`` to reuse fits you already have; ``eval_data`` is then required.

``compare_sensitivity`` takes the fits themselves, not a previous ``SensitivityResult``. The signature is ``compare_sensitivity(fits, data, method="pfi", *, label="model_id", ...)``.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   from py_workflowsets import WorkflowSet
   from py_sensitivity import compare_sensitivity
   
   rng = np.random.default_rng(0)
   n = 40
   price = rng.uniform(1.0, 5.0, n)
   temp = rng.normal(20.0, 3.0, n)
   promo = rng.uniform(0.0, 1.0, n)
   sales = 10 + 1.5 * price + 0.2 * temp + 2.0 * promo + rng.normal(scale=0.4, size=n)
   data = pd.DataFrame({"price": price, "temp": temp, "promo": promo, "sales": sales})
   train, test = data.iloc[:30], data.iloc[30:]
   
   wf_set = WorkflowSet.from_cross(
       ["sales ~ price + temp + promo"],
       [linear_reg(), linear_reg(penalty=0.1)],
   )
   sens_results = wf_set.sensitivity(train_data=train, eval_data=test, method="pfi", n_repeats=2)
   print(sens_results.scores.groupby("model_id")["feature"].count().to_string())
   
   fits = {
       "ols": workflow().add_formula("sales ~ price + temp + promo").add_model(linear_reg()).fit(train),
       "ridge": workflow()
       .add_formula("sales ~ price + temp + promo")
       .add_model(linear_reg(penalty=0.1))
       .fit(train),
   }
   comparison = compare_sensitivity(fits, test, method="pfi", n_repeats=2)
   print(comparison.scores[["model_id", "feature", "importance"]].to_string(index=False))


Compare Sensitivity
-------------------


.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   from py_sensitivity import compare_sensitivity
   
   rng = np.random.default_rng(0)
   n = 40
   price = rng.uniform(1.0, 5.0, n)
   temp = rng.normal(20.0, 3.0, n)
   promo = rng.uniform(0.0, 1.0, n)
   sales = 10 + 1.5 * price + 0.2 * temp + 2.0 * promo + rng.normal(scale=0.4, size=n)
   data = pd.DataFrame({"price": price, "temp": temp, "promo": promo, "sales": sales})
   train, test = data.iloc[:30], data.iloc[30:]
   fit_a = workflow().add_formula("sales ~ price + temp + promo").add_model(linear_reg()).fit(train)
   fit_b = (
       workflow()
       .add_formula("sales ~ price + temp + promo")
       .add_model(linear_reg(penalty=0.2))
       .fit(train)
   )
   cmp = compare_sensitivity({"model_a": fit_a, "model_b": fit_b}, test, method="pfi", n_repeats=2)
   print(cmp.scores.loc[cmp.scores["model_id"] != "__aggregate__", ["model_id", "feature", "importance"]].to_string(index=False))


SensitivityResult API
---------------------


``plot()`` returns a Plotly figure. ``plot_type`` is one of ``importance_bar``, ``curve_line``, ``heatmap``, ``tornado_chart``, or ``morris_ee_scatter``. There is no ``to_dict()`` method; read ``scores``, ``curves``, and ``metadata``.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   
   rng = np.random.default_rng(0)
   n = 40
   price = rng.uniform(1.0, 5.0, n)
   temp = rng.normal(20.0, 3.0, n)
   promo = rng.uniform(0.0, 1.0, n)
   sales = 10 + 1.5 * price + 0.2 * temp + 2.0 * promo + rng.normal(scale=0.4, size=n)
   data = pd.DataFrame({"price": price, "temp": temp, "promo": promo, "sales": sales})
   train, test = data.iloc[:30], data.iloc[30:]
   fit = workflow().add_formula("sales ~ price + temp + promo").add_model(linear_reg()).fit(train)
   result = fit.sensitivity(test, method="pfi", n_repeats=3)
   print(result.method)
   print(list(result.scores.columns))
   print(sorted(result.metadata))
   print(type(result.plot()).__name__)


Importance across resamples
---------------------------


``importance_over_resamples`` fits each split on its analysis rows and scores importance on the assessment rows. The stored fit is not reused. ``method`` is ``"pfi"``, ``"lofo"``, or ``"shap"`` (mean absolute linear contribution). ``groups`` reports user-named sets of columns as one variable.

``importance_over_resamples`` raises ``SensitivityError`` when every analysed predictor on a split's assessment rows is constant or all-NaN. A point-in-time ``VintageCV`` with ``future_predictors="persistence"`` or ``future_predictors="unavailable"`` can produce that pattern: persistence flattens unpublished predictors to the last training value, and unavailable blanks them, so a permutation of the assessment block does not move the prediction. The error names the split and the ``future_predictors`` value. A split that still has one varying predictor (for example a column listed in ``known_in_advance``) is scored, and the flattened predictors read as zero importance. The example below uses ``time_series_cv`` on predictors that keep moving, so the call returns a summary instead of raising.

See textbook chapter 69 for recipes, time series, and a constant test block.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_rsample import time_series_cv
   from py_sensitivity import importance_over_resamples, plot_importance_stability
   from py_workflows import workflow
   
   rng = np.random.default_rng(0)
   n = 40
   x1 = rng.normal(size=n)
   x2 = rng.normal(size=n)
   y = 1.5 * x1 - 0.8 * x2 + rng.normal(scale=0.3, size=n)
   data = pd.DataFrame(
       {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "x2": x2, "y": y}
   )
   wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
   folds = time_series_cv(data, date_column="date", initial=24, assess=8, slice_limit=2)
   result = importance_over_resamples(wf, resamples=folds, method="pfi", n_repeats=2)
   print(result.summary[["variable", "mean", "sd", "mean_rank"]].to_string(index=False))
   print(type(plot_importance_stability(result)).__name__)


Integration with WorkflowFit
----------------------------


``.sensitivity()`` is available on a workflow fit, a nested fit, and a ``WorkflowSet``.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_workflows import workflow
   from py_workflowsets import WorkflowSet
   
   rng = np.random.default_rng(0)
   n = 32
   rows = []
   for store, bias in (("A", 0.0), ("B", 1.0)):
       x1 = rng.normal(size=16)
       x2 = rng.normal(size=16)
       y = bias + 1.2 * x1 - 0.4 * x2 + rng.normal(scale=0.2, size=16)
       for i in range(16):
           rows.append({"store_id": store, "x1": x1[i], "x2": x2[i], "y": y[i]})
   panel = pd.DataFrame(rows)
   train = panel.iloc[:24]
   test = panel.iloc[24:]
   
   model_fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
   print(model_fit.sensitivity(test, method="pfi", n_repeats=2).method)
   
   single = panel.drop(columns=["store_id"])
   wf_fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(single.iloc[:24])
   print(wf_fit.sensitivity(single.iloc[24:], method="tornado", shock_pct=0.1).method)
   
   nested_fit = (
       workflow()
       .add_formula("y ~ x1 + x2")
       .add_model(linear_reg())
       .fit_nested(panel, group_col="store_id", min_group_size=8)
   )
   print(nested_fit.sensitivity(panel, method="pfi", n_repeats=2).scores["group"].nunique())
   
   wf_set = WorkflowSet.from_cross(["y ~ x1 + x2"], [linear_reg(), linear_reg(penalty=0.1)])
   print(wf_set.sensitivity(train_data=single.iloc[:24], eval_data=single.iloc[24:], method="pdp", variables=["x1"], grid_resolution=5).method)


Free-function API
-----------------


.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_sensitivity import sensitivity
   from py_workflows import workflow
   
   rng = np.random.default_rng(0)
   n = 40
   x1 = rng.normal(size=n)
   x2 = rng.normal(size=n)
   y = 1.5 * x1 - 0.4 * x2 + rng.normal(scale=0.3, size=n)
   data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
   train, test = data.iloc[:30], data.iloc[30:]
   fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
   result = sensitivity(fit, test, method="pfi", n_repeats=2)
   print(result.method, result.scores["feature"].tolist())


Optional Dependencies
---------------------


.. code-block:: bash

   # For Morris elementary effects (SALib) and improved ALE (PyALE):
   pip install -e ".[sensitivity]"
   
   # Included in the full extras bundle:
   pip install -e ".[all]"


Keywords, ``n_jobs``, and caveats
----------------------------------


A keyword the method does not take raises ``SensitivityError`` and lists the allowed names. ``None`` means "not set" and is skipped. PFI accepts ``n_jobs`` and ignores every value other than 1 or ``None``: it warns, and ``metadata['n_jobs']`` is 1.

``metadata['caveats']`` is the list from ``sensitivity_caveats`` (engine notes first, then sample size and correlation). ``metadata['caveats_scanned']`` is True after a scan. ``caveats=False`` leaves both keys unset. The correlation code covers ``pfi``, ``pdp``, ``ice``, ``morris`` and ``oat``.

.. code-block:: python

   import warnings
   import numpy as np
   import pandas as pd
   from py_parsnip import linear_reg
   from py_sensitivity import SensitivityError
   from py_workflows import workflow
   
   rng = np.random.default_rng(0)
   n = 40
   x1 = rng.normal(size=n)
   x2 = rng.normal(size=n)
   y = 1.5 * x1 - 0.4 * x2 + rng.normal(scale=0.3, size=n)
   data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
   train, test = data.iloc[:30], data.iloc[30:]
   fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
   try:
       fit.sensitivity(test, method="pfi", grops=1)
   except SensitivityError as exc:
       print(type(exc).__name__)
   with warnings.catch_warnings(record=True) as caught:
       warnings.simplefilter("always")
       result = fit.sensitivity(test, method="pfi", n_jobs=4, n_repeats=2)
   print(result.metadata["n_jobs"])
   print(any("n_jobs" in str(item.message) for item in caught))
   print(result.metadata["caveats_scanned"], [item["code"] for item in result.metadata["caveats"]])


Stored backtest fits
--------------------


``BacktestResults.sensitivity`` (and the grouped reader) scores fits kept by ``fit_backtests(..., keep_fits=True)`` on each vintage's own test frame. The default backtest raises ``ValueError``. ``future_predictors="persistence"`` or ``"unavailable"`` can make every test predictor constant; the call then raises ``SensitivityError`` and names the policy. Caveats for the folds that did run are on ``attrs['caveats']``.

``importance_over_vintages`` refits instead. It is the other seam, and it does not read ``keep_fits``.

Mixed perturb
-------------


``compare_sensitivity`` sets ``result.perturb`` to ``"mixed"`` when the fits did not use one strategy, and warns with ``metadata['perturb_by_fit']``. A linear formula fit (baked PFI) beside ``naive_reg`` (raw PFI) is the usual case. The ``__aggregate__`` row still averages them. Drop a fit, or pass ``include_aggregate=False``, before quoting that average.

Further Reading
---------------


* :doc:`../examples/sensitivity_analysis` — a short runnable PFI and tornado
* Textbook chapters 112 to 117, from choosing a method through one winter stock draw
* Textbook chapter 69 for recipes, time series, and ``SensitivityError`` on a constant test block
* :doc:`interpretability` — SHAP explanations, a different question from PFI

.. toctree::
   :hidden:

   ../examples/sensitivity_analysis
