import sys, warnings; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from _fixture import workflow_fit, fail
from py_sensitivity import sensitivity

fit, df = workflow_fit(lambda r: r.step_cumcount_sign(["x"]))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    res = sensitivity(fit, df, method="pdp", variables=["x"], perturb="raw", grid_resolution=5, target="y")
msgs = [str(i.message) for i in w if "falling back" in str(i.message)]
if msgs:
    fail(f"downgrade warning emitted: {msgs[0][:90]}")
from py_sensitivity import core
from py_sensitivity.preprocess import PreprocessBridge
used = core._maybe_fallback_to_baked("raw", PreprocessBridge(fit), warn=False)
if used != "raw":
    fail(f"dispatcher resolves perturb='raw' to {used!r}")
# x_signrun must be shocked: the bridge bake of a shocked raw x changes the run-length column
from py_sensitivity.preprocess import PreprocessBridge
b = PreprocessBridge(fit)
shocked = df.copy(); shocked["x"] = -shocked["x"].iloc[::-1].to_numpy()
base = b.bake_with_history(df.copy())
alt = b.bake_with_history(shocked)
col = [c for c in base.columns if c.endswith("signrun")]
if not col or (base[col[0]].to_numpy() == alt[col[0]].to_numpy()).all():
    fail(f"signrun column not responding to raw x: {col}")
print("ok")
