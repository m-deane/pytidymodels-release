"""AC-2. Fails on main: OptimizeResult has no augment method."""
import pandas as pd

from py_optimize.result import OptimizeResult

history = pd.DataFrame(
    {
        "eval": [0, 1],
        "feasible": [True, True],
        "violation": [0.0, 0.0],
        "predicted": [1.0, 3.0],
        "objective": [1.0, 3.0],
        "x": [0.0, 1.5],
    }
)
result = OptimizeResult(
    best_inputs={"x": 1.5},
    predicted=3.0,
    baseline_predicted=1.0,
    improvement=2.0,
    history=history,
    n_evals=2,
    converged=True,
    method="differential_evolution+polish",
    warnings=[],
    sign_check=pd.DataFrame(),
    baseline_inputs={"x": 0.0},
)
frame = result.augment()
expected = [".eval", "x", ".pred", ".objective", ".violation", ".feasible", ".best"]
if list(frame.columns) != expected:
    raise SystemExit(f"columns {list(frame.columns)} != {expected}")
if len(frame) != 2 or frame[".best"].tolist() != [False, True]:
    raise SystemExit(f"rows {frame['.best'].tolist()}")
print("AC-2 pass")
