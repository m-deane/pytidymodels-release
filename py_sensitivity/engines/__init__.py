"""
Sensitivity engine registry.

Each engine module exposes a single ``run(...)`` callable that takes the
shared invocation context (fit, bridge, target, options) and returns a
:class:`py_sensitivity.result.SensitivityResult`.
"""

from py_sensitivity.engines.ale import run as run_ale
from py_sensitivity.engines.ale_2d import run as run_ale_2d
from py_sensitivity.engines.h_statistic import run as run_h_statistic
from py_sensitivity.engines.ice import run as run_ice
from py_sensitivity.engines.morris import run as run_morris
from py_sensitivity.engines.pdp import run as run_pdp
from py_sensitivity.engines.pdp_2d import run as run_pdp_2d
from py_sensitivity.engines.pfi import run as run_pfi
from py_sensitivity.engines.scenario import (
    run_elasticity,
    run_oat,
    run_tornado,
)

ENGINE_REGISTRY = {
    "pfi": run_pfi,
    "pdp": run_pdp,
    "pdp_2d": run_pdp_2d,
    "ice": run_ice,
    "ale": run_ale,
    "ale_2d": run_ale_2d,
    "oat": run_oat,
    "tornado": run_tornado,
    "elasticity": run_elasticity,
    "morris": run_morris,
    "h_statistic": run_h_statistic,
}

__all__ = [
    "ENGINE_REGISTRY",
    "run_pfi",
    "run_pdp",
    "run_pdp_2d",
    "run_ice",
    "run_ale",
    "run_ale_2d",
    "run_oat",
    "run_tornado",
    "run_elasticity",
    "run_morris",
    "run_h_statistic",
]
