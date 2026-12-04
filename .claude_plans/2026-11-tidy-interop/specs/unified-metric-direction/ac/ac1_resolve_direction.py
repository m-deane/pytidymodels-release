"""AC1: py_yardstick resolves direction from the registry, then one built-in table; unknown -> minimise + warn."""
import warnings
from py_yardstick.directions import register_metric_direction, resolve_metric_direction

expected = {"r_squared": "maximize", "rsq": "maximize", "accuracy": "maximize", "roc_auc": "maximize",
            "rmse": "minimize", "mae": "minimize", "aic": "minimize", "bic": "minimize",
            "deviance": "minimize", "rmsle": "minimize", "pinball": "minimize", "quantile_loss": "minimize"}
for name, want in expected.items():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a built-in name must not warn
        assert resolve_metric_direction(name) == want, (name, resolve_metric_direction(name))

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    assert resolve_metric_direction("ac1_unknown_metric") == "minimize"
assert any("ac1_unknown_metric" in str(x.message) and "register_metric_direction" in str(x.message) for x in w), [str(x.message) for x in w]

register_metric_direction("ac1_custom_ic", "maximize")
assert resolve_metric_direction("ac1_custom_ic") == "maximize"
print("AC1 PASS")
