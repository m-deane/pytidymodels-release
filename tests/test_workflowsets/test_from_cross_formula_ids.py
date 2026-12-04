"""WorkflowSet.from_cross(formulas=..., ids=...) must use the supplied ids.

``ids`` was honoured only on the deprecated ``preproc=`` list path; with
``formulas=`` the ids were silently replaced by ``formula_1``, ``formula_2``.
Found by the gdist e2e notebooks, which kept the deprecated ``preproc`` dict
(with its DeprecationWarning muted) just to get readable workflow ids.
"""

import warnings

from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet


def test_formulas_use_supplied_ids():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        ws = WorkflowSet.from_cross(
            formulas=["y ~ x1", "y ~ x1 + x2"], models=[linear_reg()], ids=["core", "full"]
        )
    assert sorted(ws.workflows) == ["core_linear_reg", "full_linear_reg"]


def test_formulas_without_ids_keep_generated_names():
    ws = WorkflowSet.from_cross(formulas=["y ~ x1", "y ~ x2"], models=[linear_reg()])
    assert sorted(ws.workflows) == ["formula_1_linear_reg", "formula_2_linear_reg"]


def test_short_ids_list_falls_back_to_generated_names():
    ws = WorkflowSet.from_cross(formulas=["y ~ x1", "y ~ x2"], models=[linear_reg()], ids=["core"])
    assert sorted(ws.workflows) == ["core_linear_reg", "formula_2_linear_reg"]
