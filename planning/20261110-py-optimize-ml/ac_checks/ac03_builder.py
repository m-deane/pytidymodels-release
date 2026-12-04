"""AC-3. Fails on main: opt_spec is not exported.

OptSpec is immutable: each verb returns a new object. Invalid objective,
unknown engine, and fit() with no decision variables raise ValueError.
"""
from py_optimize import OptSpec, opt_spec

spec = opt_spec(object(), baseline={"x": 0.0}, decision_vars={"x": (-1.0, 1.0)})
chained = spec.set_objective("maximize")
if not isinstance(chained, OptSpec):
    raise SystemExit("set_objective did not return an OptSpec")
if chained is spec:
    raise SystemExit("OptSpec verb returned the same object; verbs must return a new OptSpec")
try:
    spec.set_objective("target")
except ValueError:
    pass
else:
    raise SystemExit("set_objective('target') without a target did not raise")
try:
    spec.set_engine("nope")
except ValueError as exc:
    if "differential_evolution" not in str(exc):
        raise SystemExit(f"unknown engine message does not list registered engines: {exc}") from exc
else:
    raise SystemExit("set_engine('nope') did not raise")
try:
    opt_spec(object(), baseline={}, decision_vars={}).fit()
except ValueError:
    pass
else:
    raise SystemExit("fit() with no decision variables did not raise")
print("AC-3 pass")
