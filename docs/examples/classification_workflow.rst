Classification workflow
=======================

``logistic_reg`` with ``type="prob"`` returns ``.pred_<class>``.

On an 80-row draw (seed 2026) training accuracy is 0.6875, and ``.pred_1`` runs from 0.083 to 0.962.

.. image:: ../_static/images/examples/ex_ws7_logistic_probability.png
   :alt: Logistic probability curve against observed classes
   :width: 100%

The textbook page ``classification_workflow.md`` is the runnable copy.
See :doc:`../models/classification_models` and :doc:`../api/parsnip`.
