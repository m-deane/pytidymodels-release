py-mcp: Model Context Protocol Server
======================================

The ``py_mcp`` package provides a Model Context Protocol (MCP) server for AI tool integration, enabling programmatic access to the full py-tidymodels pipeline through 112 MCP tools. The count is checked against the live server by ``tests/test_mcp/test_annotations_and_counts.py``.

Overview
--------

The MCP server allows AI assistants and LLM-based tools to interact with py-tidymodels programmatically. It exposes the complete modeling pipeline -- from data loading through model fitting, evaluation, and forecasting -- as structured tool calls.

**112 MCP Tools across 20 Modules:**

1. **data** - Data loading, preview, and management
2. **recipes** - Recipe creation, step configuration, prep, bake, juice
3. **modeling** - Model specification, engine selection, fitting
4. **composition** - Workflow creation, inspection, execution, and ``add_postprocessor``
5. **evaluation** - Model evaluation, metrics, and diagnostics
6. **tuning** - Hyperparameter tuning (grid, random, Bayesian, racing) and nested CV (``run_nested_tuning``)
7. **workflowsets** - Multi-model comparison and ranking
8. **advanced** - Forecasting, conformal prediction, interpretation
9. **visualization** - Plot generation for forecasts, residuals, comparison
10. **metadata** - Available models, engines, steps, metrics, and ``list_skills`` (the read-only ``py_skills_ai`` catalogue)
11. **interpretation** - SHAP explanations (``explain_with_shap``) and partial effects (``explain_partial_effects``)
12. **sensitivity** - Model sensitivity analysis (PFI, PDP, ICE, ALE, scenarios)
13. **governance** - Vintage backtests, Diebold-Mariano tests, MLflow, StorySet, grouped plots
14. **search** - Multi-round formula search (``run_formula_search``) with progress, cancellation (``cancel_formula_search``) and resume
15. **optimize** - Prescriptive search of decision inputs on a stored fit (``optimize_inputs``, ``list_optimize_engines``)
16. **planning** - Resampling plans with a leakage audit (``plan_resamples``)
17. **causal** - Treatment-effect estimation with assumption checks (``check_causal_assumptions``, ``estimate_treatment_effect``)
18. **lineage** - Content-hashed dataset snapshots (``snapshot_registered_dataset``, ``list_dataset_snapshots``, ``load_dataset_snapshot``)
19. **signals** - Point-in-time fair-value vs forward-curve scoring of a stored workflow with no client code (``run_signal_workflow``)
20. **readers** - Read-only ``tidy_model``, ``glance_model``, ``augment_model``, ``multi_predict_model`` and ``forecast_table_model`` on stored fits. ``tidy_model`` also exposes a static ``ui://py-tidymodels/tidy-model`` app. None of these tools replace the stored fit.

Long-running tools (``tune_hyperparameters``, ``compare_workflows``, ``run_formula_search``) run in a worker process bounded by ``COMPUTATION_TIMEOUT_SECONDS``, send MCP progress notifications when the client supplies a progress token, and stop their worker when the client cancels the request. Every tool carries MCP annotations (``readOnlyHint``, ``destructiveHint``, ``idempotentHint``, ``openWorldHint``) from ``py_mcp.annotations``.

Core Server
-----------

.. automodule:: py_mcp.server
   :members:
   :undoc-members:
   :show-inheritance:

Tool Modules
------------

Data Tools
~~~~~~~~~~

.. automodule:: py_mcp.tools.data
   :members:
   :undoc-members:
   :show-inheritance:

Recipe Tools
~~~~~~~~~~~~

.. automodule:: py_mcp.tools.recipes
   :members:
   :undoc-members:
   :show-inheritance:

Modeling Tools
~~~~~~~~~~~~~~

.. automodule:: py_mcp.tools.modeling
   :members:
   :undoc-members:
   :show-inheritance:

Composition Tools
~~~~~~~~~~~~~~~~~

.. automodule:: py_mcp.tools.composition
   :members:
   :undoc-members:
   :show-inheritance:

Evaluation Tools
~~~~~~~~~~~~~~~~

.. automodule:: py_mcp.tools.evaluation
   :members:
   :undoc-members:
   :show-inheritance:

Tuning Tools
~~~~~~~~~~~~

.. automodule:: py_mcp.tools.tuning
   :members:
   :undoc-members:
   :show-inheritance:

WorkflowSet Tools
~~~~~~~~~~~~~~~~~

.. automodule:: py_mcp.tools.workflowsets
   :members:
   :undoc-members:
   :show-inheritance:

Advanced Tools
~~~~~~~~~~~~~~

.. automodule:: py_mcp.tools.advanced
   :members:
   :undoc-members:
   :show-inheritance:

Visualization Tools
~~~~~~~~~~~~~~~~~~~

.. automodule:: py_mcp.tools.visualization
   :members:
   :undoc-members:
   :show-inheritance:

Metadata Tools
~~~~~~~~~~~~~~

.. automodule:: py_mcp.tools.metadata
   :members:
   :undoc-members:
   :show-inheritance:

Formula Search Tools
~~~~~~~~~~~~~~~~~~~~

.. automodule:: py_mcp.tools.search
   :members:
   :undoc-members:
   :show-inheritance:

Optimisation Tools
~~~~~~~~~~~~~~~~~~

.. automodule:: py_mcp.tools.optimize
   :members:
   :undoc-members:
   :show-inheritance:

Planning Tools
~~~~~~~~~~~~~~

.. automodule:: py_mcp.tools.planning
   :members:
   :undoc-members:
   :show-inheritance:

Causal Tools
~~~~~~~~~~~~

.. automodule:: py_mcp.tools.causal
   :members:
   :undoc-members:
   :show-inheritance:

Lineage Tools
~~~~~~~~~~~~~

.. automodule:: py_mcp.tools.lineage
   :members:
   :undoc-members:
   :show-inheritance:

Reader Tools
~~~~~~~~~~~~

.. automodule:: py_mcp.tools.readers
   :members:
   :undoc-members:
   :show-inheritance:

Usage Examples
--------------

Starting the Server
~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Start the MCP server
   python -m py_mcp.server

   # Or with custom configuration
   python -m py_mcp.server --port 8001

Standard Workflow via MCP
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # 1. Load data
   load_data(path="data.csv", name="my_data")

   # 2. Create recipe
   create_recipe(formula="y ~ .", data_name="my_data")
   add_recipe_step(step="step_normalize", columns=["x1", "x2"])
   prep_recipe()

   # 3. Create and fit model
   create_model(type="linear_reg", engine="sklearn")
   create_workflow(recipe="my_recipe", model="my_model")
   fit_workflow(data_name="my_data")

   # 4. Evaluate
   evaluate_model(data_name="test_data", metrics=["rmse", "rsq"])

See Also
--------

* :doc:`parsnip` - Model specification API
* :doc:`recipes` - Recipe and preprocessing API
* :doc:`workflows` - Workflow API
* :doc:`workflowsets` - WorkflowSet API

Read next
---------

..
   api-read-next:start

``create_server`` builds the MCP server. Tool modules live under ``py_mcp.tools``.

* Textbook chapter ``44-mcp-for-modelers`` (MCP for modelers)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   create_server()
       Create and return the configured MCP server instance.
   __version__ <str>
       str(object='') -> str str(bytes_or_buffer[, encoding[, errors]]) -> str Create a new string object from the given object. If encoding or errors is specified, then the object must expose a data buffer that will be deco...

..
   api-signature-catalog:end
