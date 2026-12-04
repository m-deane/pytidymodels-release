py-sensitivity
==============

Perturbation analysis on a fitted model. Version 1.1.0. Import the names below
from ``py_sensitivity``. Every name in ``__all__`` is listed here.

.. code-block:: python

   from py_sensitivity import (
       sensitivity, compare_sensitivity, SensitivityResult,
       PreprocessBridge, VariableBinding,
       SensitivityError, MissingHistoryBufferError,
       UnresolvedVariableError, IncompatibleMethodError,
       is_time_series_fit, is_raw_path_fit, required_history_buffer,
       TIME_SERIES_MODEL_TYPES, SUPPORTED_METHODS, sensitivity_caveats,
       h_statistic, ImportanceStability, importance_over_resamples,
       build_importance_resamples, plot_importance_stability,
       plot_sensitivity, importance_bar, curve_line, heatmap_2d,
       tornado_chart, morris_ee_scatter,
   )

``SUPPORTED_METHODS`` has 11 names: ``pfi``, ``pdp``, ``pdp_2d``, ``ice``,
``ale``, ``ale_2d``, ``oat``, ``tornado``, ``elasticity``, ``morris``,
``h_statistic``. Anything else raises ``SensitivityError`` before a fit is
touched. There is no ``sobol`` and no ``scenario``.

sensitivity
-----------

.. code-block:: python

   sensitivity(
       fit, data, method="pfi", variables=None, target=None, perturb=None, *,
       n_repeats=10, sample_size=None, history_buffer=None,
       exclude_deterministic=True, exclude_features=None, random_state=42,
       n_jobs=1, caveats=True, **method_kwargs,
   ) -> SensitivityResult

``n_repeats`` defaults to 10. ``metric`` is not a parameter of this function.
Pass it in ``method_kwargs`` for PFI, where ``None`` means R squared. The short
names ``r_squared``, ``mse``, ``neg_mse``, ``rmse`` and ``neg_rmse`` are
accepted.

Default ``perturb`` is baked for ``pfi``, ``ale``, ``ale_2d``, ``pdp_2d`` and
``h_statistic``, and raw for ``pdp``, ``ice``, ``oat``, ``tornado``,
``elasticity`` and ``morris``. A raw-path time-series fit defaults to raw for
every method except the three baked-only ones. On a formula workflow with no
history-dependent steps, a raw default falls back to baked with no warning.
``perturb="raw"`` passed by the caller warns, then falls back the same way.
``perturb="shuffled"`` raises ``SensitivityError``.

A keyword the method does not take raises ``SensitivityError`` and lists the
allowed names (the engine's own parameters, plus the shared bag
``grid_resolution``, ``n_bins``, ``n_trajectories``, ``shock_pct``). A keyword
passed as ``None`` is skipped. PFI accepts ``n_jobs`` and ignores every value
other than 1 or ``None``: it warns, and ``metadata['n_jobs']`` is 1.

``caveats=True`` (the default) stores ``sensitivity_caveats`` output on
``metadata['caveats']`` and sets ``metadata['caveats_scanned']`` to True.
``caveats=False`` leaves both keys unset.

``fit.sensitivity(...)`` on ``ModelFit``, ``WorkflowFit``,
``NestedWorkflowFit`` and ``WorkflowSet`` calls this function.
``BacktestResults.sensitivity`` lives on ``py_backtest`` and is documented in
the user guide. It needs ``keep_fits=True``.

SensitivityResult
------------------

Attributes: ``method``, ``perturb``, ``scores``, ``curves``, ``metadata``.

Methods: ``top_n``, ``filter_variables``, ``to_frames``,
``confidence_intervals(alpha=0.05)``, ``plot(plot_type=None, **kwargs)``.
There is no ``to_dict()``. ``plot_type`` is one of ``importance_bar``,
``curve_line``, ``heatmap``, ``tornado_chart``, ``morris_ee_scatter``.

``confidence_intervals`` fills ``ci_lower`` and ``ci_upper`` for PFI only,
including on a comparison's per-fit rows. Aggregate rows and every other
method get missing bounds. ``importance_std`` is shuffle noise for PFI
(``np.std``, divisor ``n``), the spread along the shock grid for OAT, a copy
of Morris ``sigma``, and the spread of surface cells for a 2-D method.

Score columns always include ``feature``, ``importance``, ``importance_std``,
``rank`` and ``importance_category`` when the method produces them. Curve
frames use ``feature_value`` and ``effect``, plus ``feature_value_2`` on the
2-D methods and ``observation_id`` on ICE.

compare_sensitivity
--------------------

.. code-block:: python

   compare_sensitivity(
       fits, data, method="pfi", *,
       label="model_id", aggregate="mean", include_aggregate=True,
       allow_partial_aggregate=False, data_selector=None, **kwargs,
   ) -> SensitivityResult

``fits`` is a dict of fitted objects. The dict keys become ``model_id``
(or ``group`` when ``label="group"``). This function does not accept a dict
of ``SensitivityResult``. Aggregate rows (``__aggregate__``) are added for
``pfi``, ``pdp``, ``ice`` and ``ale``. Elasticity and Morris never get one.
``metadata['perturb_by_fit']`` records the strategy each fit used.
``result.perturb`` is ``"mixed"`` when they differ, and a ``UserWarning``
names the map.

PreprocessBridge and VariableBinding
-------------------------------------

``PreprocessBridge(fit, history_buffer=None)`` maps a user-facing name to the
baked columns that descend from it. ``resolve_variables`` returns a list of
``VariableBinding`` (``baked_columns``, ``primary_column``,
``requires_history``, ``origin_steps``). ``required_history()`` is the row
count from ``required_history_buffer``. ``is_raw_path()`` mirrors
``is_raw_path_fit``.

A ``history_buffer`` shorter than that row count raises
``MissingHistoryBufferError``. A name that matches no raw or baked column
raises ``UnresolvedVariableError``.

Exceptions
----------

``SensitivityError``
    Unknown method, unknown keyword, bad ``perturb``, no resolvable
    variables, a metric the survival path rejects.

``MissingHistoryBufferError``
    Subclass. The raw perturbation asked for more history than the buffer has.

``UnresolvedVariableError``
    Subclass. The variable name does not resolve.

``IncompatibleMethodError``
    Subclass. ``pdp_2d``, ``ale_2d`` and ``h_statistic`` need a baked model
    matrix. A raw-path fit raises this before a grid is built. The message
    says "raw-path time-series engine" even when ``is_time_series_fit`` is
    False, which is the case for ``survival_reg``.

Time-series predicates
----------------------

``is_time_series_fit(fit)``
    False for ``None``, for ``survival_reg``, and for an ordinary formula
    fit. True when the engine has ``fit_raw`` (and the model is not
    ``survival_reg``), or when ``spec.model_type`` is in
    ``TIME_SERIES_MODEL_TYPES`` (37 names, including ``arima_reg`` and
    ``naive_reg``; not ``survival_reg``).

``is_raw_path_fit(fit)``
    True for every time-series fit and for ``survival_reg``. This is the
    predicate for "do not score a baked matrix".

``required_history_buffer(prepared_steps)``
    Minimum history rows for a raw perturbation. An empty list returns 0.
    The same count is ``PreprocessBridge.required_history()``.

sensitivity_caveats
-------------------

.. code-block:: python

   sensitivity_caveats(
       method, data, features=None, target=None, n_bins=None,
       corr_threshold=0.8, min_rows=100, min_rows_per_bin=10,
   ) -> list

Each item is a dict with ``code`` and ``message``. Codes:

* ``small_sample`` when ``len(data) < min_rows``.
* ``correlated_features`` for ``pfi``, ``pdp``, ``ice``, ``morris`` and
  ``oat``, when a pair of numeric columns has absolute correlation at or
  above ``corr_threshold``. The message is method-specific. At most 50 pairs
  are kept, and more than 500 numeric columns skips the scan
  (``correlation_scan_skipped``).
* ``sparse_ale_bins`` (ALE only) when ``n_bins`` is set and the average rows
  per bin are under ``min_rows_per_bin``.

Morris also writes ``morris_off_support`` from the engine, ahead of this scan.

h_statistic
-----------

``h_statistic(fit, data, pairs, grid_resolution=20)`` returns Friedman's H
on the percentile grid (not on the raw rows). The ratio is clipped to
``[0, 1]``. The same calculation is ``method="h_statistic"``, with
``importance`` equal to H squared and ``interaction_variance`` in squared
outcome units. Unknown pair names are skipped with a warning.

Stability
---------

``importance_over_resamples(workflow, resamples, method="pfi", groups=None, n_repeats=5, metric=None, random_state=42)``
    Refits each analysis window and scores the assessment rows. ``method``
    is ``"pfi"``, ``"lofo"`` or ``"shap"`` (linear contribution only; a tree
    raises ``SensitivityError``). A ``WorkflowFit`` is accepted only so the
    workflow can be refit. The stored fit is never scored. Returns
    ``ImportanceStability`` with ``.detail`` and ``.summary``
    (``mean``, ``sd``, ``cv``, ``mean_rank``, ``rank_sd``).

``build_importance_resamples(data, max_splits=5)``
    ``time_series_cv`` when a datetime column is present, otherwise v-fold.

``plot_importance_stability(result)``
    Plotly figure of the per-split importances.

A point-in-time assessment block whose analysed predictors are all constant
or all missing raises ``SensitivityError`` and names ``future_predictors``.

Plot helpers
------------

``plot_sensitivity(result, plot_type=None, **kwargs)``
    Picks the helper from ``result.method``. Unknown ``plot_type`` raises
    ``ValueError`` and lists the five names.

``importance_bar(result, top_n=None, title=None)``
    Bar chart for PFI, elasticity and similar one-row-per-feature results.

``curve_line(result, feature=None, max_ice_curves=50)``
    One line for PDP, ALE and OAT. ICE draws up to ``max_ice_curves`` lines
    plus the average.

``heatmap_2d(result, feature=None, title=None, height=450)``
    ``pdp_2d`` or ``ale_2d``. A result with no ``feature_value_2`` raises
    ``ValueError``.

``tornado_chart(result, title=None)``
    One trace per side of the shock.

``morris_ee_scatter(result)``
    ``mu_star`` against ``sigma``.

Optional extra
--------------

Morris needs SALib. A richer ALE needs PyALE. Both install with
``pip install -e ".[sensitivity]"``. Without SALib, ``method="morris"``
raises ``SensitivityError``.
