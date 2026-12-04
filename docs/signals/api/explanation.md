# Explanation Module

SHAP-based divergence decomposition to understand what drives the gap between fundamental values and forward prices. When no exogenous feature columns are available the explainer may reconstruct levels from fundamental/forward values; `ExplanationResult.used_synthetic_features` is then `True` and a `UserWarning` is emitted — treat that path as level reconstruction, not driver attribution.

## explain_divergence()

Convenience function for quick divergence explanation.

::: py_signals.explanation.shap_explainer.explain_divergence
    options:
      show_root_heading: true

---

## DivergenceExplainer

::: py_signals.explanation.shap_explainer.DivergenceExplainer
    options:
      members_order: source
      show_root_heading: true

---

## ExplanationResult

::: py_signals.explanation.shap_explainer.ExplanationResult
    options:
      members_order: source
      show_root_heading: true

---

## FeatureContribution

::: py_signals.explanation.shap_explainer.FeatureContribution
    options:
      show_root_heading: true
