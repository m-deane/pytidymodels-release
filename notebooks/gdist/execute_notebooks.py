"""Execute the gdist notebooks in an order that builds the vintage cache first."""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]
FINAL = Path(__file__).resolve().parent / "final"
ASOF = Path(__file__).resolve().parent / "asof"
E2E = Path(__file__).resolve().parent / "e2e"
ASOF_ORDER = [
    "28-2-vintage-data-structure.ipynb",
    "28-1-why-vintages.ipynb",
    "28-3-vintage-cv.ipynb",
    "28-4-vintage-split.ipynb",
    "01-eda-as-of-date.ipynb",
    "02-feature-selection-as-of-date.ipynb",
    "03-feature-engineering-as-of-date.ipynb",
    "04-model-creation-as-of-date.ipynb",
    "28-5-backtest-results.ipynb",
    "28-6a-plot-accuracy-over-time.ipynb",
    "28-6b-plot-horizon-comparison.ipynb",
    "28-6c-plot-horizon-error-timeline.ipynb",
    "28-6d-plot-horizon-model-comparison.ipynb",
    "28-6e-plot-vintage-drift.ipynb",
    "28-6f-plot-revision-impact.ipynb",
    "28-6g-plot-residual-diagnostics.ipynb",
    "28-6h-plot-forecast-vs-actual.ipynb",
    "28-6i-plot-model-comparison-matrix.ipynb",
    "28-6j-plot-confidence-intervals.ipynb",
    "28-6k-plot-vintage-cv-folds.ipynb",
    "28-7-practical-indicator-backtest.ipynb",
    "28-8-fold-aware-feature-selection.ipynb",
    "28-9-grouped-panel-backtest.ipynb",
]


def _run(path: Path, timeout: int) -> None:
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    )
    client.execute()
    nbformat.write(nb, path)


def main() -> int:
    os.chdir(ROOT)
    timeout = int(os.environ.get("GDIST_NB_TIMEOUT", "600"))
    only = os.environ.get("GDIST_NB_ONLY")
    paths = sorted(FINAL.glob("*.ipynb"))
    asof = {name: ASOF / name for name in ASOF_ORDER}
    missing = [name for name, path in asof.items() if not path.exists()]
    if missing:
        raise SystemExit(f"missing as-of notebooks: {missing}")
    paths.extend(asof[name] for name in ASOF_ORDER)
    # e2e/ runs last: Parts 4-5 read the selection Part 3 writes, so lexical order is the run order.
    paths.extend(sorted(E2E.glob("*.ipynb")))
    if only:
        needles = [part.strip() for part in only.split(",") if part.strip()]
        paths = [path for path in paths if any(needle in path.name for needle in needles)]
    failures = []
    for path in paths:
        print(f"RUN {path.name}", flush=True)
        try:
            _run(path, timeout)
            print(f"OK  {path.name}", flush=True)
        except Exception as exc:
            failures.append((path.name, str(exc).splitlines()[-1] if str(exc) else type(exc).__name__))
            print(f"FAIL {path.name}", flush=True)
            traceback.print_exc()
    print(f"completed {len(paths) - len(failures)} / {len(paths)}")
    for name, message in failures:
        print(f"  {name}: {message}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
