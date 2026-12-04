Classification and rule models
==============================

``logistic_reg(penalty=None, mixture=None, engine="sklearn")`` is classification.
``penalty`` maps to ``C = 1 / penalty`` when it is positive. ``mixture`` is the L1 ratio.
``type="class"`` returns ``.pred_class``. ``type="prob"`` returns ``.pred_<class>``.

``discrim_linear(penalty=None, regularization_method=None, engine="sklearn")`` is LDA.
``discrim_quad(regularization=None, engine="sklearn")`` is QDA. Both are classification.

``C5_rules(trees=1, min_n=2, engine="c5")`` is a pure-Python rule classifier. It is not the C5.0 binary.
``trees`` is in ``[1, 100]``.

``cubist_rules(committees=1, neighbors=0, max_rules=None, engine="cubist")`` is a model tree.
Fitting needs ``pip install -e ".[cubist]"``. ``neighbors > 0`` warns that in-sample values are optimistic.

``rule_fit`` engines are ``imodels`` (default) and ``xrf``. Mode starts as ``unknown``; call ``set_mode`` before fit.
``xrf`` accepts ``trees``, ``learn_rate``, ``min_n``, ``loss_reduction``, ``sample_size`` and ``mtry``.
Helpers: ``rule_fit_penalty_path``, ``rule_fit_multi_predict``.

On an 80-row problem (seed 2026) ``logistic_reg`` ``.pred_1`` runs from 0.083 to 0.962 and training accuracy is 0.6875.
An ``xrf`` fit with ``trees=15`` had training RMSE 0.186.

.. image:: ../_static/images/examples/ex_ws7_logistic_probability.png
   :alt: Logistic probability rises from about 0.08 to about 0.96 as x goes from -2.5 to 2.5
   :width: 100%

The curve is ``.pred_1``. The dots are the observed class.

The runnable copy of the fit is the textbook page ``classification_models.md``.
