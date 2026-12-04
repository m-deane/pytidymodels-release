py-reconcile: Hierarchical Reconciliation
==========================================

The ``py_reconcile`` package provides hierarchical time series reconciliation to ensure coherent forecasts across aggregation levels.

Overview
--------

Hierarchical reconciliation ensures that forecasts at different aggregation levels (e.g., total, region, store) are **coherent** — meaning that disaggregate forecasts sum exactly to the aggregate forecast.  Without reconciliation, independently fitted models at each level will produce contradictions (e.g., regional forecasts that do not sum to the national forecast).

**4 Reconciliation Methods:**

1. **BottomUp**: Aggregate bottom-level forecasts upward. Simple and generally robust; ignores top-level signal.
2. **TopDown**: Disaggregate top-level forecasts down using historical proportions. Preserves aggregate accuracy but may distort bottom-level detail.
3. **MinTrace (OLS)**: Optimal reconciliation that minimises the trace of the forecast error covariance matrix using ordinary least squares. Typically the best all-round method.
4. **MinTrace (WLS)**: Weighted least squares variant that accounts for forecast variance heterogeneity across levels.
5. **OptimalCombination**: Regression-based optimal combination that balances level-specific forecast errors.

Key Concepts
~~~~~~~~~~~~

* **HierarchySpec**: Encodes the hierarchy structure as a summing matrix ``S`` mapping bottom-level series to all-level series.
* **Base forecasts**: Independent per-series forecasts (e.g., from ``NestedWorkflowFit``) that are not yet coherent.
* **Reconciled forecasts**: Adjusted forecasts that are coherent by construction.
* **Coherence check**: ``ReconciliationResults.is_coherent()`` verifies that the summing constraints hold within floating-point tolerance.

Core Classes
------------

.. automodule:: py_reconcile.hierarchy
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: py_reconcile.methods
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: py_reconcile.reconciler
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: py_reconcile.results
   :members:
   :undoc-members:
   :show-inheritance:

Usage Examples
--------------

Basic Reconciliation
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_reconcile import HierarchySpec, reconcile

   # Define hierarchy from group columns
   hierarchy = HierarchySpec.from_groups(
       data,
       levels=["region", "store"]
   )

   # Reconcile forecasts
   reconciled = reconcile(
       forecasts=base_forecasts,
       hierarchy=hierarchy,
       method="mint_ols"
   )

Integration with Workflows
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_workflows import workflow
   from py_parsnip import prophet_reg

   # Fit nested workflow
   wf = workflow().add_formula("sales ~ date").add_model(prophet_reg())
   nested_fit = wf.fit_nested(data, group_col="store_id")

   # Reconcile nested forecasts
   reconciled_fit = nested_fit.reconcile(
       hierarchy=hierarchy,
       method="bottom_up"
   )

Comparing Methods
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_reconcile import reconcile

   methods = ["bottom_up", "top_down", "mint_ols", "mint_wls", "optimal"]

   for method in methods:
       result = reconcile(forecasts, hierarchy, method=method)
       print(f"{method}: coherence = {result.is_coherent()}")

Method Selection Guide
----------------------

.. list-table::
   :header-rows: 1
   :widths: 20 25 30 25

   * - Method
     - Key Benefit
     - Best For
     - Limitation
   * - ``bottom_up``
     - No assumptions on proportions
     - Bottom-level accuracy matters most
     - Ignores top-level signal
   * - ``top_down``
     - Preserves aggregate accuracy
     - Top-level accuracy matters most
     - Distorts individual series
   * - ``mint_ols``
     - Statistically optimal; best overall
     - General purpose (recommended)
     - Requires many observations
   * - ``mint_wls``
     - Handles variance heterogeneity
     - Series with very different scales
     - Slightly more complex
   * - ``optimal``
     - Balances level errors explicitly
     - Mixed-level importance
     - Highest computational cost

See Also
--------

* :doc:`../user_guide/reconciliation` - User guide for hierarchical reconciliation
* :doc:`workflows` - Workflow integration
* `Chapter 26 Notebook <../../_md/26-reconcile-hierarchical.ipynb>`_ - Textbook chapter with worked example

Read next
---------

..
   api-read-next:start

``HierarchySpec.from_groups`` takes ``levels``, a list of column names.

* :doc:`Reconciliation <../user_guide/reconciliation>`
* Textbook chapter ``23-hierarchical-reconciliation`` (Hierarchical reconciliation)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   HierarchySpec(S: numpy.ndarray, names: Tuple[str, ...], bottom_names: Tuple[str, ...], levels: Tuple[str, ...], level_map: Tuple[Tuple[str, Tuple[str, ...]], ...]) -> None
       Specification of a hierarchical time series structure. The summing matrix S maps bottom-level series to all series: y_all = S @ y_bottom Attributes: S: Summing matrix of shape (n_total, n_bottom). names: Series names...
   BottomUp()
       Bottom-up reconciliation: aggregate bottom-level forecasts. The simplest approach: keep base forecasts for bottom-level series unchanged and aggregate them upward using the summing matrix S. The mapping matrix G = [0...
   TopDown(method: str = 'average_proportions', proportions: Optional[numpy.ndarray] = None)
       Top-down reconciliation: disaggregate using historical proportions. Distributes top-level forecasts to bottom series using proportions derived from historical data. Two methods for computing proportions: - "average_pr...
   MinTrace(variant: str = 'ols')
       MinT optimal reconciliation (Wickramasuriya et al., 2019). Finds the reconciled forecasts that minimize the trace of the forecast error covariance matrix, subject to the constraint that forecasts are coherent. The rec...
   OptimalCombination()
       OLS combination reconciliation. Equivalent to MinTrace(variant="ols"). Finds the reconciled forecasts that are closest (in Euclidean sense) to the base forecasts while satisfying the coherence constraint. Examples: >>...
   reconcile(base_forecasts: pandas.core.frame.DataFrame, hierarchy: py_reconcile.hierarchy.HierarchySpec, method: Union[py_reconcile.methods.BottomUp, py_reconcile.methods.TopDown, py_reconcile.methods.MinTrace, py_reconcile.methods.OptimalCombination, List[Union[py_reconcile.methods.BottomUp, py_reconcile.methods.TopDown, py_reconcile.methods.MinTrace, py_reconcile.methods.OptimalCombination]]], residuals: Optional[pandas.core.frame.DataFrame] = None) -> Union[py_reconcile.results.ReconciliationResults, List[py_reconcile.results.ReconciliationResults]]
       Reconcile base forecasts to be coherent with the hierarchy. Applies one or more reconciliation methods to transform base forecasts so that they satisfy the aggregation constraints defined by the hierarchy (i.e., child...
   ReconciliationResults(forecasts: pandas.core.frame.DataFrame, method: str, hierarchy: py_reconcile.hierarchy.HierarchySpec, base_forecasts: pandas.core.frame.DataFrame) -> None
       Results from hierarchical reconciliation. Attributes: forecasts: DataFrame with reconciled forecasts. Columns are series names (matching hierarchy.names). method: Name of the reconciliation method used. hierarchy: Hie...

..
   api-signature-catalog:end
