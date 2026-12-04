"""Model-level parallelism that stays single-threaded inside an outer worker pool.

A lone forest fit on a large matrix is faster with every core. The same
setting inside ``parallel_map`` oversubscribes the machine, because each
worker would start its own pool. Small matrices are faster on one thread
than they are once a process pool has to start.
"""

from __future__ import annotations

from typing import Optional

# The scope flag lives in Layer 0 so py_recipes' own worker pools can set it.
from py_core.worker_threads import in_outer_parallel, outer_parallel_scope  # noqa: F401

# sklearn 1.9.1 RandomForestRegressor, 50 trees, 16 features, median of 3 fits.
# Apple M1, 8 cores (4 performance + 4 efficiency), 2026-10-24. Other jobs were
# running (load average 8 to 30), so treat these as rough:
#   rows     n_jobs=None   n_jobs=4   n_jobs=-1
#   500      0.246s        0.094s     0.068s
#   2_000    0.713s        0.400s     0.263s
#   5_000    1.752s        0.940s     0.585s
#   8_000    4.019s        1.372s     0.865s
#   12_000   5.208s        1.582s     1.349s
#   20_000   10.920s       4.071s     3.299s
#   50_000   28.865s       9.038s     11.148s (min 8.823s)
# On this host all cores won from 100 rows up. On the earlier 4-core cloud
# host (2026-10-23) the pool lost at 200 rows x 100 trees (0.072s vs 0.083s)
# and won at 2_000 rows x 50 trees (0.145s vs 0.112s). 2_000 rows is the
# smallest size where both hosts measured a win.
LARGE_FIT_MIN_ROWS = 2000


def resolve_ensemble_n_jobs(
    inner_n_jobs: Optional[int],
    n_rows: int,
    *,
    min_rows: int = LARGE_FIT_MIN_ROWS,
) -> Optional[int]:
    """Return the ``n_jobs`` value for a tree ensemble, or None to leave the default.

    An explicit ``ModelSpec.inner_n_jobs`` always wins. Inside an outer worker
    the ensemble uses one thread. A lone fit with at least ``min_rows`` uses
    every core. Smaller lone fits keep the estimator default.
    """
    if inner_n_jobs is not None:
        return int(inner_n_jobs)
    if in_outer_parallel():
        return 1
    if int(n_rows) >= int(min_rows):
        return -1
    return None
