"""
py-hardhat: Internal preprocessing layer for py-tidymodels

This package provides the low-level formula → matrix conversion layer
that sits between recipes (user-facing feature engineering) and models.

Key functions:
- mold(): Convert formula + data → model-ready format with Blueprint
- forge(): Apply Blueprint to new data for prediction
- check_formula_expressions() / UnsafeFormulaError / allow_unsafe_formulas():
  the allow-list mold() applies to formula terms that are evaluated as Python
- read_sql(): Run a SQL query (DuckDB or SQLAlchemy) into a mold()-ready DataFrame
- snapshot_dataset() / load_snapshot() / list_snapshots(): immutable dataset
  lineage snapshots (distinct from py_backtest's CV-oriented "vintage" concept)

The Blueprint ensures consistent data structure between training and prediction.
"""

from py_hardhat.blueprint import Blueprint, TSBlueprint, MoldedData
from py_hardhat.mold import mold
from py_hardhat.forge import forge
from py_hardhat.formula_safety import (
    UnsafeFormulaError,
    allow_unsafe_formulas,
    check_formula_expressions,
)
from py_hardhat.io import read_sql
from py_hardhat.lineage import (
    SnapshotInfo,
    snapshot_dataset,
    load_snapshot,
    list_snapshots,
)

__all__ = [
    "Blueprint",
    "TSBlueprint",
    "MoldedData",
    "mold",
    "forge",
    "UnsafeFormulaError",
    "allow_unsafe_formulas",
    "check_formula_expressions",
    "read_sql",
    "SnapshotInfo",
    "snapshot_dataset",
    "load_snapshot",
    "list_snapshots",
]
__version__ = "1.1.0"
