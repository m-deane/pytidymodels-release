Rule models
===========

``C5_rules(trees=3, min_n=4)`` on a linear threshold (seed 2026, 80 rows) had training accuracy 1.0 and 19 rules.
``rule_fit(trees=15, tree_depth=2, engine="xrf").set_mode("regression")`` had training RMSE 0.186.

.. image:: ../_static/images/examples/ex_ws7_rule_models.png
   :alt: Bar showing 19 rules from the C5 training fit
   :width: 70%

See :doc:`../models/classification_models`.
