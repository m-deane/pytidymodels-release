"""Public export smoke for iterative_search."""

from py_workflowsets import IterativeSearchResults, iterative_search


def test_iterative_search_exported_from_package():
    import py_workflowsets as pkg

    assert "iterative_search" in pkg.__all__
    assert "IterativeSearchResults" in pkg.__all__
    assert callable(iterative_search)
    assert IterativeSearchResults is not None
