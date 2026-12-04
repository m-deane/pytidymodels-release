"""AC5: target convergence still uses the shared mean (oracle: mean of slope*spend == target)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _fixture import nested_fit, SLOPES, CAP
from py_optimize import optimize_shared

r = optimize_shared(
    nested_fit(), baseline={"spend": 0.0}, decision_vars={"spend": (0.0, 10.0)},
    shared_constraints=[{"coef": {"spend": 1.0}, "ub": CAP}],
    objective="target", target=5.0, seed=1, max_evals=50, n_starts=1,
)
mean = sum(SLOPES[g] * r.best_inputs[g]["spend"] for g in SLOPES) / 2
assert abs(mean - 5.0) <= 5e-6 and r.converged is True, (mean, r.converged)
print("ok")
