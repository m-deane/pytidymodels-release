"""AC3: with more than one workflow and no wflow_id, the adapter raises ValueError naming the workflow ids;
an unknown wflow_id also raises ValueError."""
from _fixture import DEFAULT, IDS
from py_signals.tidymodels import vintaged_forecast_from_backtest

assert len(IDS) > 1
try:
    vintaged_forecast_from_backtest(DEFAULT)
except ValueError as e:
    assert all(i in str(e) for i in IDS), str(e)
else:
    raise AssertionError("no ValueError without wflow_id")
try:
    vintaged_forecast_from_backtest(DEFAULT, wflow_id="no_such_wflow")
except ValueError as e:
    assert "no_such_wflow" in str(e), str(e)
else:
    raise AssertionError("no ValueError for unknown wflow_id")
print("AC3 pass")
