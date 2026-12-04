"""Guards that the Streamlit-served textbook quickstart matches live API defaults.

GUIDE-QS-BIDIR: ``streamlit_docs`` reads ``textbook/textbook/``, so that tree
must not advertise the pre-2026-06-24 ``inplace=True`` defaults or wide-format
``stats[['rmse', ...]]`` access.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TEXTBOOK_QS = REPO_ROOT / "textbook" / "textbook" / "quickstart"


def test_textbook_complete_recipe_value_changing_defaults_are_non_overwrite():
    text = (TEXTBOOK_QS / "COMPLETE_RECIPE_REFERENCE.md").read_text(encoding="utf-8")
    for step, suffix in (
        ("step_log", "_log"),
        ("step_sqrt", "_sqrt"),
        ("step_inverse", "_inverse"),
        ("step_boxcox", "_boxcox"),
        ("step_yeojohnson", "_yeojohnson"),
    ):
        assert f"{step}(" in text
        assert f"inplace=False, suffix='{suffix}'" in text, (
            f"{step} signature in textbook COMPLETE_RECIPE_REFERENCE.md must "
            f"document inplace=False and suffix='{suffix}' (live Recipe default)"
        )
        heading = [line for line in text.splitlines() if line.startswith(f"#### `{step}(")]
        assert heading, f"missing heading for {step}"
        assert (
            "inplace=True" not in heading[0]
        ), f"{step} heading still documents inplace=True as the default: {heading[0]}"


def test_textbook_getting_started_stats_are_long_format():
    text = (TEXTBOOK_QS / "GETTING_STARTED_GUIDE.md").read_text(encoding="utf-8")
    assert "stats[['split', 'rmse'" not in text
    assert "stats[['split', 'rmse', 'mae', 'r_squared']]" not in text
    assert "is in *long* format" in text
    assert "stats['metric'].isin" in text
