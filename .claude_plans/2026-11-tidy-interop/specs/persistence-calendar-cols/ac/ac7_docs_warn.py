"""AC7 (falsifying): public docstrings name known_columns and warn that persistence
carries calendar features forward."""
import inspect
from py_backtest import VintageCV, vintage_cv
from py_backtest.vintage_split import VintageSplit

for name, doc in (("VintageCV", inspect.getdoc(VintageCV)), ("VintageCV.__init__", inspect.getdoc(VintageCV.__init__)),
                  ("vintage_cv", inspect.getdoc(vintage_cv)), ("VintageSplit", inspect.getdoc(VintageSplit))):
    if "known_columns" not in doc:
        raise SystemExit(f"FAIL: {name} docstring lacks known_columns")
for name, doc in (("VintageCV.__init__", inspect.getdoc(VintageCV.__init__)), ("VintageSplit", inspect.getdoc(VintageSplit))):
    if "calendar" not in doc.lower() or "wrong" not in doc.lower():
        raise SystemExit(f"FAIL: {name} lacks calendar-persistence warning")
print("AC7 OK")
