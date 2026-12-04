---
name: interpret_shap_guard
description: Stop SHAP on a raw-path time-series fit and on a PyMC fit.
---

# SHAP guard

Use this before `py_parsnip.ModelFit.explain` or `py_parsnip.ModelFit.explain_plot`.

1. On a tabular fit, both methods run SHAP through py_interpret.
2. `py_parsnip.ModelFit.explain_plot` calls `py_parsnip.ModelFit.explain`. A raw-path time-series fit raises `NotImplementedError` there, because forge does not apply to `fit_raw`. For a GAM, use `py_interpret.partial_effects`.
3. A PyMC fit raises `NotImplementedError` from the same method. Use the posterior summaries on the Bayesian fit.

Failure modes:

- `explain_plot` on `arima_reg` or `prophet_reg` raises `NotImplementedError`.
- A tabular `explain` with shap missing raises `ImportError`. The message tells you to install shap.
