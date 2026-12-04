"""Guard: version specifiers in the Space Dockerfile's pip list must be quoted.

Unquoted `pkg>=1.0` in a RUN line is a shell redirection: /bin/sh installs
`pkg` unpinned and writes pip's stdout to a file named `=1.0`.
"""

import re
from pathlib import Path

DOCKERFILE = Path(__file__).resolve().parents[2] / "react-dashboard" / "deploy" / "Dockerfile"


def test_pip_specifiers_are_quoted():
    bad = []
    for n, line in enumerate(DOCKERFILE.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith("#"):
            continue
        unquoted = re.sub(r'"[^"]*"|\'[^\']*\'', "", line)
        if re.search(r"[<>]", unquoted):
            bad.append(f"{n}: {line.strip()}")
    assert not bad, "unquoted pip specifiers (shell redirections): " + "; ".join(bad)
