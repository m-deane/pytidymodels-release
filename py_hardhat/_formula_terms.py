"""Quote column names for formulas built from data columns (dot expansion, rebuilt recipe formulas).

A recipe step can emit a column whose name is not a Python identifier: ``step_fourier`` with a
non-integer period names its columns ``fourier_p365.2_k1_sin``, and other steps can produce names
with spaces, dashes or brackets. Formulaic parses an unquoted ``a.b`` as an attribute lookup and
``a-b`` as subtraction, so the rebuilt formula silently refers to the wrong (or a missing) column.
``Q("...")`` is formulaic's quoting call and is allowed by ``py_hardhat``'s formula guard.
"""

from __future__ import annotations

import keyword
from typing import Iterable


def formula_term(col: str) -> str:
    """Return ``col`` unchanged when formulaic can read it as a bare name, else ``Q("col")``."""
    col = str(col)
    if col.isidentifier() and not keyword.iskeyword(col):
        return col
    escaped = col.replace("\\", "\\\\").replace('"', '\\"')
    return f'Q("{escaped}")'


def formula_rhs(cols: Iterable[str]) -> str:
    """Join columns into a formula right-hand side, quoting each one that needs it."""
    return " + ".join(formula_term(c) for c in cols)
