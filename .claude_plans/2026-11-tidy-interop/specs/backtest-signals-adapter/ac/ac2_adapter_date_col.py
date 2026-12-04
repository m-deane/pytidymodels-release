"""AC2: the adapter reads results.date_col, so a backtest whose date column is 'ds' gives the same forecast."""
import pandas as pd
from _fixture import CUSTOM, DEFAULT, IDS
from py_signals.tidymodels import vintaged_forecast_from_backtest

a = vintaged_forecast_from_backtest(DEFAULT, wflow_id=IDS[0]).to_dataframe()
b = vintaged_forecast_from_backtest(CUSTOM, wflow_id=IDS[0]).to_dataframe()
pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
print("AC2 pass")
