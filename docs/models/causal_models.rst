Causal Models
=============

Models for causal inference and treatment effect estimation.

causal_forest()
---------------

**Purpose**: Estimates heterogeneous treatment effects using econml's
CausalForestDML (Double Machine Learning). Determines how a treatment
variable affects different subgroups differently, not just the average effect.

**Engines**: econml

**Parameters**:

- ``n_estimators``: Number of trees in the causal forest (default: 200)
- ``max_depth``: Maximum tree depth (default: None, unlimited)
- ``min_samples_leaf``: Minimum samples per leaf (default: 5)

**Example**:

.. code-block:: python

   from py_parsnip import causal_forest

   # Default causal forest
   spec = causal_forest()
   fit = spec.fit(train, "outcome ~ treatment + x1 + x2 + x3")

   # Custom forest with limited depth
   spec = causal_forest(n_estimators=500, max_depth=10, min_samples_leaf=10)
   fit = spec.fit(train, "outcome ~ treatment + x1 + x2")
   preds = fit.predict(test)
   outputs, coefs, stats = fit.extract_outputs()

.. note::

   ``econml`` is an optional dependency. The model specification is always importable,
   but fitting will raise ``ImportError`` if econml is not installed. Install with
   ``pip install econml``.

**How it works**:

1. The CausalForestDML engine uses Double Machine Learning to partial out confounders.
2. The treatment column is identified from the formula.
3. The forest estimates Conditional Average Treatment Effects (CATE) -- how the
   treatment effect varies across observations based on their features.
4. Output follows the standard three-DataFrame pattern (outputs, coefficients, stats).

When to Use
-----------

**causal_forest()**:
- Estimating heterogeneous treatment effects (who benefits most)
- Observational data with confounders
- A/B test analysis with heterogeneous response
- Policy evaluation and targeting

See Also
--------

* :doc:`../api/parsnip` - Complete API reference
* :doc:`ensemble_models` - Other ensemble methods
