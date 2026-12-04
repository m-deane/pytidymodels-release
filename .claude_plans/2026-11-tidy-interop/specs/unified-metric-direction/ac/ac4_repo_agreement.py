"""AC4: py_tune and py_workflowsets resolve every known metric the same way as py_yardstick."""
import importlib, warnings
warnings.simplefilter("ignore")
from py_yardstick.directions import BUILTIN_METRIC_DIRECTIONS, resolve_metric_direction
from py_workflowsets.ranking import _is_lower_better
tune = importlib.import_module("py_tune.tune")

names = set(BUILTIN_METRIC_DIRECTIONS) | {"aic", "bic", "deviance", "rmsle", "pinball", "quantile_loss", "ac4_unknown_metric"}
bad = []
for m in sorted(names):
    want_max = resolve_metric_direction(m) == "maximize"
    ws_max = not _is_lower_better(m)
    tu_max = tune._resolve_maximize(m, tune._INFER)
    if not (want_max == ws_max == tu_max):
        bad.append((m, want_max, ws_max, tu_max))
assert not bad, f"(metric, yardstick_max, workflowsets_max, tune_max): {bad}"
print("AC4 PASS")
