"""R-X04: smoke-execute extra-free `_md` notebooks via nbclient."""

from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

REPO = Path(__file__).resolve().parents[2]
MD = REPO / "_md"

SMOKE = [
    "08-recipe-combinations-example.ipynb",
    "32-recipe-steps-selection.ipynb",
]


@pytest.mark.slow
@pytest.mark.parametrize("name", SMOKE)
def test_smoke_execute_extra_free_notebook(name):
    path = MD / name
    assert path.is_file(), path
    nb = nbformat.read(path, as_version=4)
    client = nbclient.NotebookClient(
        nb,
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(MD)}},
    )
    client.execute()
