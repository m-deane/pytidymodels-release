"""Both import orders of py_parsnip and py_bayes must succeed.

High A1. ``py_parsnip`` does not import ``py_bayes`` at package import.
``get_engine`` imports it on a ``pymc*`` miss, and the PyMC engines import
``pymc`` inside methods. A fresh interpreter is required: an in-process
import only proves one order.
"""

import subprocess
import sys

import pytest

_ORDERS = (
    "import py_parsnip; import py_bayes",
    "import py_bayes; import py_parsnip",
)

_REGISTERED = """
import sys
{order}
from py_parsnip.engine_registry import ENGINE_REGISTRY
assert ("linear_reg", "pymc") in ENGINE_REGISTRY
assert ("poisson_bayes", "pymc") in ENGINE_REGISTRY
assert "pymc" not in sys.modules
print("ok")
"""


def _run(code):
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("order", _ORDERS)
def test_parsnip_and_bayes_import_in_either_order(order):
    result = _run(order + "; print('ok')")
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


@pytest.mark.parametrize("order", _ORDERS)
def test_bayes_registers_engines_without_importing_pymc(order):
    result = _run(_REGISTERED.format(order=order))
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
