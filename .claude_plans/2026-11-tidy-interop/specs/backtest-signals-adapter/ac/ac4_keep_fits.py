"""AC4: signals_from_workflow(keep_fits=True) keeps one fitted workflow per vintage on SignalResult.fits;
by default SignalResult.fits is None."""
import warnings
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_signals.tidymodels import signals_from_workflow
from py_workflows import workflow

warnings.simplefilter("ignore")
rng = np.random.default_rng(11)
vintages = list(pd.date_range("2024-01-31", periods=8, freq="MS") + pd.Timedelta(days=14))
dates = pd.date_range("2022-01-01", periods=48, freq="MS")
x = rng.normal(size=len(dates))
hist = pd.DataFrame({"date": dates, "x": x, "y": 2.0 * x + rng.normal(0, 0.1, len(dates))})
hist["publication_date"] = hist["date"] + pd.Timedelta(days=20)

def frames_for(v):
    fit = hist[hist.publication_date <= v].copy()
    m0 = v.replace(day=1)
    pred = pd.DataFrame({"date": [m0, m0 + pd.DateOffset(months=1)], "x": [1.0, 1.0],
                         "publication_date": [v, v]})
    return fit, pred

rows, periods = [], set()
for v in vintages:
    for off in (0, 1):
        p = v.replace(day=1) + pd.DateOffset(months=off)
        rows.append({"observation_date": v, "target_period": f"{p:%Y-%m}", "forward_value": 1.5})
        periods.add(f"{p:%Y-%m}")
fwd = pd.DataFrame(rows)
st = pd.DataFrame({"settlement_period": sorted(periods), "settlement_value": 2.0})
wf = workflow().add_formula("y ~ x").add_model(linear_reg())
kw = dict(predictors=["x"], outcome="y", assess=False)

default = signals_from_workflow(wf, vintages, frames_for, fwd, st, **kw)
assert default.fits is None
kept = signals_from_workflow(wf, vintages, frames_for, fwd, st, keep_fits=True, **kw)
assert list(kept.fits) == vintages, list(kept.fits)
for v, fit in kept.fits.items():
    pred = fit.predict(frames_for(v)[1][["x"]])[".pred"]
    assert len(pred) == 2
# fits are the per-vintage refits: different vintages see different training data
c = [float(f.predict(pd.DataFrame({"x": [1.0]}))[".pred"].iloc[0]) for f in kept.fits.values()]
assert len(set(np.round(c, 12))) > 1, c
print("AC4 pass")
