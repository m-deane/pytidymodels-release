import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from _fixture import workflow_fit, fail
from py_sensitivity import sensitivity

fit, df = workflow_fit(lambda r: r.step_lag(["x"], lags=[1]))
shared_bag = dict(grid_resolution=4, n_bins=5, n_trajectories=3, shock_pct=0.1)
runs = {
    "pfi": dict(metric="rmse"),
    "pdp": dict(grid_resolution=3),
    "ice": dict(grid_resolution=3),
    "ale": dict(n_bins=4),
    "oat": dict(shock_type="proportional"),
    "tornado": dict(shock_pct=0.1),
    "elasticity": dict(shock_pct=0.1),
    "morris": dict(n_trajectories=3),
}
bad = []
for method, kw in runs.items():
    for label, extra in (("own", kw), ("bag", shared_bag)):
        try:
            sensitivity(fit, df, method=method, variables=["z", "x"], target="y", n_repeats=2, sample_size=40, random_state=1, **extra)
        except Exception as e:
            if method == "morris" and "SALib" in str(e):
                continue
            bad.append((method, label, f"{type(e).__name__}: {str(e)[:80]}"))
r = sensitivity(fit, df, method="pdp", variables=["z"], target="y", grid_resolution=3)
n = r.scores.shape[0] if hasattr(r, "scores") else None
grid_sizes = r.curves.groupby("feature").size().tolist() if getattr(r, "curves", None) is not None else None
if grid_sizes and set(grid_sizes) != {3}:
    bad.append(("pdp grid", grid_sizes))
if bad:
    fail(bad)
print("ok")
