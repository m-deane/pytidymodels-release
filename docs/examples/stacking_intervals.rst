Stacking with a residual interval
=================================

``predict(new_data, type="pred_int", alpha=0.1)`` on a blended stack returns ``.pred``, ``.pred_lower`` and ``.pred_upper``.

In-sample candidates draw a warning: there is no ``.fold`` column, so the meta-learner can overfit. Use ``fit_resamples`` for the candidates you ship.

.. image:: ../_static/images/examples/ex_ws7_stack_interval.png
   :alt: Stacked predictions with a constant-width residual band
   :width: 100%

See :doc:`../api/stacks`.
