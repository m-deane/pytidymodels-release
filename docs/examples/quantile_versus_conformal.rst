Quantile band versus split conformal
====================================

``boost_tree(quantiles=[0.1, 0.5, 0.9])`` returns ``.pred``, ``.pred_lower``, ``.pred_upper`` and ``.pred_q10`` / ``.pred_q50`` / ``.pred_q90``.

``WorkflowFit.conformal_predict(new_data, alpha=0.2, method="split")`` returns a residual interval and ``.conf_method``.

.. image:: ../_static/images/examples/ex_ws7_quantile_vs_conformal.png
   :alt: Quantile band and a wider split conformal band on the same test points
   :width: 100%

See :doc:`../user_guide/conformal`.
