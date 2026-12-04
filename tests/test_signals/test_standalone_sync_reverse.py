"""Known-answer test for the canonical -> standalone reverse check (A1-15).

test_standalone_sync.py skips when the sibling checkout is absent, so this file
checks the helper on a temporary tree and always runs.
"""

from test_signals.test_standalone_sync import _unmirrored


def test_unmirrored_detects_a_missing_module(tmp_path):
    canonical, standalone = tmp_path / "c", tmp_path / "s"
    (canonical / "core").mkdir(parents=True)
    (standalone / "core").mkdir(parents=True)
    (canonical / "core" / "kept.py").write_text("x = 1\n")
    (standalone / "core" / "kept.py").write_text("x = 1\n")
    (canonical / "core" / "new.py").write_text("x = 1\n")
    (canonical / "tidymodels.py").write_text("x = 1\n")
    assert _unmirrored(canonical, standalone) == ["core/new.py"]
