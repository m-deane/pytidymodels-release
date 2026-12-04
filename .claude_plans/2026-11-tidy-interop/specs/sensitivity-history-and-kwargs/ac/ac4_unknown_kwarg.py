import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from _fixture import workflow_fit, fail
from py_sensitivity import sensitivity, SensitivityError, SUPPORTED_METHODS

fit, df = workflow_fit(lambda r: r.step_lag(["x"], lags=[1]))
try:
    sensitivity(fit, df, method="pdp", variables=["z"], grid_resoluton=3, target="y")
except SensitivityError as e:
    m = str(e)
    if "grid_resoluton" not in m or "grid_resolution" not in m:
        fail(f"message does not name bad and allowed keys: {m[:200]}")
else:
    fail("pdp accepted grid_resoluton=3 silently")
survivors = []
for method in sorted(SUPPORTED_METHODS):
    try:
        sensitivity(fit, df, method=method, variables=["z", "x"], bogus_kw=1, target="y")
        survivors.append(method)
    except SensitivityError as e:
        if "bogus_kw" not in str(e):
            survivors.append(f"{method}: wrong error {str(e)[:60]}")
    except Exception as e:
        survivors.append(f"{method}: {type(e).__name__}")
if survivors:
    fail(survivors)
print("ok")
