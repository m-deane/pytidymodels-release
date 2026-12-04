Hierarchical Reconciliation
============================

This guide covers hierarchical time series reconciliation with py-reconcile, which ensures coherent forecasts across aggregation levels.

Overview
--------

When forecasting hierarchical time series (e.g., sales at total/region/store levels), individual forecasts at different levels may not be coherent -- store-level forecasts may not sum to the regional total. Reconciliation methods adjust forecasts to enforce coherence.

**4 Reconciliation Methods:**

1. **BottomUp**: Sum bottom-level forecasts upward (simple, no information loss at bottom)
2. **TopDown**: Distribute top-level forecasts using historical proportions
3. **MinTrace (OLS)**: Optimal combination minimizing forecast variance (ordinary least squares)
4. **MinTrace (WLS)**: Weighted least squares using variance scaling
5. **OptimalCombination**: Regression-based optimal reconciliation

Quick Start
-----------

.. code-block:: python

   from py_reconcile import HierarchySpec, reconcile

   hierarchy = HierarchySpec.from_groups(data, levels=["region", "store"])
   reconciled = reconcile(base_forecasts, hierarchy, "ols")
   print(reconciled.coherence_check())

.. note::
   To generate a reconciliation comparison chart showing before/after coherence across levels::

      fig = reconciled.plot()
      fig.show()

   Or compare methods visually:

   .. code-block:: python

      import plotly.graph_objects as go

      methods = ["bottom_up", "mint_ols", "optimal"]
      rmse_vals = [results[m]["rmse"] for m in methods]

      fig = go.Figure(go.Bar(x=methods, y=rmse_vals, name="RMSE by Method"))
      fig.update_layout(title="Reconciliation Method Comparison", yaxis_title="RMSE")
      fig.show()

Defining Hierarchies
--------------------

From Group Columns
~~~~~~~~~~~~~~~~~~

The most common approach -- define hierarchy from categorical columns:

.. code-block:: python

   from py_reconcile import HierarchySpec

   # Two-level hierarchy: region -> store
   hierarchy = HierarchySpec.from_groups(
       data,
       levels=["region", "store"]
   )

   # Three-level: country -> region -> store
   hierarchy = HierarchySpec.from_groups(
       data,
       levels=["country", "region", "store"]
   )

From Summing Matrix
~~~~~~~~~~~~~~~~~~~

For custom hierarchies, provide an explicit summing matrix:

.. code-block:: python

   import numpy as np

   # Custom summing matrix (3 bottom series, 1 total)
   S = np.array([
       [1, 1, 1],   # Total = sum of all
       [1, 0, 0],   # Series A
       [0, 1, 0],   # Series B
       [0, 0, 1],   # Series C
   ])

   hierarchy = HierarchySpec(summing_matrix=S)

Reconciliation Methods
-----------------------

Bottom-Up
~~~~~~~~~

Aggregates bottom-level forecasts upward. No information is lost at the bottom level.

.. code-block:: python

   reconciled = reconcile(forecasts, hierarchy, method="bottom_up")

**Pros**: Simple, preserves bottom-level detail
**Cons**: Ignores information at aggregate levels

Top-Down
~~~~~~~~

Distributes top-level forecasts using historical proportions.

.. code-block:: python

   reconciled = reconcile(forecasts, hierarchy, method="top_down")

**Pros**: Uses aggregate patterns
**Cons**: Loses bottom-level detail

MinTrace (OLS)
~~~~~~~~~~~~~~

Optimal combination that minimizes the trace of the forecast error covariance matrix.

.. code-block:: python

   reconciled = reconcile(forecasts, hierarchy, method="mint_ols")

**Pros**: Optimal in terms of forecast variance
**Cons**: Assumes equal error variances

MinTrace (WLS)
~~~~~~~~~~~~~~

Weighted variant that accounts for different error variances at each level.

.. code-block:: python

   reconciled = reconcile(forecasts, hierarchy, method="mint_wls")

**Pros**: Better than OLS when error variances differ
**Cons**: Requires variance estimates

Optimal Combination
~~~~~~~~~~~~~~~~~~~

Regression-based approach for optimal reconciliation.

.. code-block:: python

   reconciled = reconcile(forecasts, hierarchy, method="optimal")

Integration with Workflows
---------------------------

NestedWorkflowFit Integration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Reconcile forecasts from nested workflows directly:

.. code-block:: python

   from py_workflows import workflow
   from py_parsnip import prophet_reg

   # Fit per-store models
   wf = workflow().add_formula("sales ~ date").add_model(prophet_reg())
   nested_fit = wf.fit_nested(data, group_col="store_id")

   # Reconcile
   reconciled_fit = nested_fit.reconcile(
       hierarchy=hierarchy,
       method="mint_ols"
   )

Comparing Methods
~~~~~~~~~~~~~~~~~

Compare reconciliation quality across methods:

.. code-block:: python

   from py_reconcile import reconcile

   methods = ["bottom_up", "top_down", "mint_ols", "mint_wls", "optimal"]
   results = {}

   for method in methods:
       result = reconcile(forecasts, hierarchy, method=method)
       results[method] = {
           "coherent": result.is_coherent(),
           "rmse": result.evaluate(actuals, metric="rmse")
       }

   # Compare
   import pandas as pd
   comparison = pd.DataFrame(results).T
   print(comparison)

When to Use
-----------

**Use reconciliation when:**

* Forecasts are needed at multiple aggregation levels
* Coherence between levels is required (e.g., budgeting)
* Bottom-level data is noisy but aggregate patterns are clear
* Regulatory or business requirements mandate coherent forecasts

**Method selection:**

* **bottom_up**: When bottom-level data is reliable
* **top_down**: When aggregate data is more reliable
* **mint_ols**: General-purpose optimal method
* **mint_wls**: When error variances differ significantly across levels
* **optimal**: When you want regression-based combination

See Also
--------

* :doc:`../api/reconcile` - Complete API reference
* :doc:`workflows` - Workflow integration
* :doc:`time_series` - Time series modeling guide
