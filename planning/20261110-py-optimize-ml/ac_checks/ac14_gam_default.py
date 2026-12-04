"""AC-14. Fails on main: cross-sectional GAM smoothing uses the yearly fallback.

Non-time-series data (freq is None) must resolve adjust_deg_free to 10.
A yearly short series stays at 3.
"""
from py_parsnip.utils.default_params import resolve_default_params

cross = resolve_default_params("gen_additive_mod", "pygam", {}, freq=None, n_obs=80)
yearly = resolve_default_params("gen_additive_mod", "pygam", {}, freq="YS", n_obs=20)
cross_value = cross.get("adjust_deg_free")
yearly_value = yearly.get("adjust_deg_free")
if cross_value != 10:
    raise SystemExit(f"cross-section adjust_deg_free={cross_value}")
if yearly_value != 3:
    raise SystemExit(f"yearly short adjust_deg_free={yearly_value}")
print("AC-14 pass")
