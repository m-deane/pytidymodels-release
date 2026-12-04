"""AC5: assess_signal refuses a multi-group panel without group=, and group='A' equals the A-only panel."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
from _fixture import STACKED, PANEL_A
from py_signals import assess_signal
from py_signals.exceptions import ConfigurationError

try:
    assess_signal(STACKED, "2024-12")
except ConfigurationError as e:
    assert "group" in str(e), str(e)
else:
    raise AssertionError("multi-group panel without group= must raise ConfigurationError")

KEYS = ("current_divergence", "direction", "strength", "convergence_probability", "expected_return")
got = assess_signal(STACKED, "2024-12", group="A")
want = assess_signal(PANEL_A, "2024-12")
for k in KEYS:
    assert repr(getattr(got, k)) == repr(getattr(want, k)), (k, getattr(got, k), getattr(want, k))
print("AC5 PASS")
