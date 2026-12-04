"""AC-M1-2. The five reader tools check bounds before the library call.

Falsify: call tidy, glance, augment, or multi_predict before validate_reader_bounds,
or accept a callable, a secret key, or an Ask Omega token.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
READERS = ROOT / "py_mcp" / "tools" / "readers.py"
TOOLS = (
    "tidy_model",
    "glance_model",
    "augment_model",
    "multi_predict_model",
    "forecast_table_model",
)
CALLS = ("tidy(", "glance(", "augment(", "multi_predict(", "forecast_table(")


def main() -> int:
    if not READERS.is_file():
        print(f"missing {READERS.relative_to(ROOT)}")
        return 1
    text = READERS.read_text(encoding="utf-8")
    if "def validate_reader_bounds(" not in text:
        print("validate_reader_bounds is missing")
        return 1
    if "ASK_OMEGA" not in text or "api_key" not in text or "callable" not in text:
        print("reader tools do not name the callable, secret, and Ask Omega refusals")
        return 1
    if "os.environ" in text:
        print("reader tools read the environment")
        return 1
    for name, call in zip(TOOLS, CALLS):
        start = text.find(f"def {name}(")
        if start < 0:
            print(f"missing {name}")
            return 1
        nxt = text.find("\ndef ", start + 1)
        body = text[start:] if nxt < 0 else text[start:nxt]
        bounds_at = body.find("validate_reader_bounds(")
        call_at = body.find(call)
        if bounds_at < 0 or call_at < 0 or bounds_at > call_at:
            print(f"{name} does not check bounds before {call}")
            return 1
        for banned in (".fit(", ".refit(", ".update(", "fit_nested(", "exec(", "eval("):
            if banned in body:
                print(f"{name} contains {banned}")
                return 1
    print("AC-M1-2 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
