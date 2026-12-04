"""Docstring drift guards (A4-05, A4-08): documentation names what the code supports."""

import inspect
import re

import py_sensitivity
from py_parsnip import optional_methods
from py_sensitivity import SUPPORTED_METHODS, SensitivityResult
from py_sensitivity import core as sens_core


def test_result_docstring_documents_importance_std_per_method():
    doc = SensitivityResult.__doc__
    assert "importance_std" in doc and "sigma" in doc
    tail = doc.split("importance_std", 1)[1]
    for m in sorted(SUPPORTED_METHODS):
        assert re.search(r"``" + m + r"``", tail), m


def test_result_docstring_table_is_well_formed_rst_simple_table():
    lines = [l for l in SensitivityResult.__doc__.splitlines() if l.strip()]
    rules = [l for l in lines if set(l.strip()) <= {"=", " "} and "=" in l]
    assert len(rules) == 3
    widths = [len(r.split()[0]) for r in rules]
    # first column must be wide enough for the longest method label
    labels = [
        l.strip().split("  ")[0] for l in lines if l.strip().startswith("``") and "  " in l.strip()
    ]
    assert max(len(x) for x in labels if x.count("``") == 2) <= widths[0]


def test_optional_methods_docstring_not_phase_one():
    doc = inspect.getdoc(optional_methods.model_fit_sensitivity)
    assert "Phase 1" not in doc and "in this phase" not in doc
    assert "SUPPORTED_METHODS" in doc
    for m in SUPPORTED_METHODS:
        assert f"``'{m}'``" in doc, m


def test_package_docstrings_name_workflowset_not_results():
    assert "WorkflowSetResults" not in py_sensitivity.__doc__
    assert "WorkflowSetResults" not in sens_core.__doc__
    assert "WorkflowSet" in py_sensitivity.__doc__
