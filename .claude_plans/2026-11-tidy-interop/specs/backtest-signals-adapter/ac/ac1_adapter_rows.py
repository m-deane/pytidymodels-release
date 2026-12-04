"""AC1: vintaged_forecast_from_backtest maps one workflow's backtest predictions row for row:
vintage_date -> observation_date, date month -> target_period, .pred -> fundamental_value,
vintage_date -> data_vintage."""
import sys
import pandas as pd
from _fixture import DEFAULT, IDS
from py_signals.tidymodels import vintaged_forecast_from_backtest

wid = IDS[0]
vf = vintaged_forecast_from_backtest(DEFAULT, wflow_id=wid)
got = vf.to_dataframe().sort_values(["observation_date", "target_period"]).reset_index(drop=True)
p = DEFAULT.collect_predictions()
p = p[p.wflow_id == wid]
exp = pd.DataFrame({
    "observation_date": pd.to_datetime(p.vintage_date).values,
    "target_period": pd.to_datetime(p.date).dt.strftime("%Y-%m").values,
    "fundamental_value": p[".pred"].astype(float).values,
}).sort_values(["observation_date", "target_period"]).reset_index(drop=True)
assert len(got) == len(exp) > 0, (len(got), len(exp))
assert (pd.to_datetime(got.observation_date) == exp.observation_date).all()
assert (got.target_period.astype(str) == exp.target_period).all()
assert ((got.value - exp.fundamental_value).abs() < 1e-12).all()
assert (pd.to_datetime(got.data_vintage) == pd.to_datetime(got.observation_date)).all()
print("AC1 pass")
