"""Design note documents horizon-path search (AC 30).

The note must name ``optimize_path`` and must stop calling horizon search
out of scope. Reconciliation may stay out of scope. Wave 1 helpers are
named only when they already exist; later public contracts are the
approved spec, not new helpers invented here.
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_DOC = _ROOT / "docs" / "design" / "optimisation.md"

# Binding sentence in Time-series limits before this change.
_HORIZON_OUT_OF_SCOPE = (
    "Horizon search would be a different problem "
    "(choosing future exogenous paths) and is out of scope."
)

# Symbols the note has to use. Wave 1 names exist on main after #410.
# ``optimize_path`` and the Wave 2/3 companions are the approved contract.
_REQUIRED = (
    "optimize_path",
    "best_path",
    "expand_path_vars",
    "encode_path",
    "decode_path",
    "path_label",
    "parse_path_constraints",
    "path_violation",
    "RampConstraint",
    "CumulativeConstraint",
    "prediction_path",
    "score_horizon",
    "horizon_score",
    "risk_score",
    "make_forecast_score_fn",
    "make_roll_forward_score_fn",
    "optimize_shared",
    "allow_horizon",
)


def _flat(text: str) -> str:
    return " ".join(text.split())


def _section(text: str, heading: str) -> str:
    marker = "## " + heading
    if marker not in text:
        return ""
    body = text.split(marker, 1)[1]
    if "\n## " in body:
        body = body.split("\n## ", 1)[0]
    return body


def test_design_doc_documents_optimize_path():
    """The design note documents optimize_path and horizon search."""
    text = _DOC.read_text(encoding="utf-8")
    flat = _flat(text)
    problems = []
    missing = [name for name in _REQUIRED if name not in text]
    if missing:
        problems.append("does not document " + ", ".join(missing))
    if _HORIZON_OUT_OF_SCOPE in flat:
        problems.append("horizon search is still out of scope")
    limits = _flat(_section(text, "Time-series limits"))
    if "out of scope" in limits.lower():
        problems.append("Time-series limits still says out of scope")
    out_of_scope = _flat(_section(text, "Out of scope"))
    if "forecast-horizon optimisation" in out_of_scope:
        problems.append("Out of scope still lists horizon optimisation")
    assert not problems, "; ".join(problems)
