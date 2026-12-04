import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
import numpy as np
from _fixture import workflow_fit, fail
from py_sensitivity.preprocess import PreprocessBridge

fit, df = workflow_fit(lambda r: r.step_cumcount_sign(["x"]))
train, evalset = df.iloc[:100].copy(), df.iloc[100:].copy()
b = PreprocessBridge(fit, history_buffer=train)
full = b.bake(df.copy())
got = b.bake_with_history(evalset)
col = [c for c in full.columns if c.endswith("signrun")][0]
want = full[col].to_numpy()[-len(got):]
if not np.array_equal(got[col].to_numpy(), want):
    fail(f"eval-slice bake {got[col].to_numpy()[:6]} != full-series {want[:6]}")
print("ok")
