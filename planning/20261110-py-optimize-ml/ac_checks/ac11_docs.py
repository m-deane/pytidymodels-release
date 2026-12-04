"""AC-11. Fails on main: the optimisation docs do not mention the grammar."""
from pathlib import Path

paths = [
    Path("docs/design/optimisation.md"),
    Path("docs/api/optimisation.rst"),
    Path("docs/user_guide/optimisation.rst"),
    Path("CLAUDE.md"),
]
needles = {
    Path("docs/design/optimisation.md"): (
        "opt_spec",
        "augment",
        "tree_milp",
        "slsqp",
        "The only optional solvers are cma and optuna",
    ),
    Path("docs/api/optimisation.rst"): ("opt_spec", "augment"),
    Path("docs/user_guide/optimisation.rst"): ("opt_spec", "set_engine"),
    Path("CLAUDE.md"): ("opt_spec",),
}
for path, words in needles.items():
    text = path.read_text()
    missing = [word for word in words if word not in text]
    if missing:
        raise SystemExit(f"MISSING {missing} in {path}")
print("AC-11 pass")
