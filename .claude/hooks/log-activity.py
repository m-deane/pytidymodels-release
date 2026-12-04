#!/usr/bin/env python3
"""PostToolUse hook: append a one-line activity record to .claude/activity.md.

Claude Code passes the hook payload as JSON on STDIN (not via environment
variables). This script parses that JSON, formats a single line, and appends it
to the activity log. It is best-effort and silent by design: any parse or IO
failure is swallowed (exit 0) so the hook never interferes with the tool call.

Wire up in settings.json (matcher is a TOOL-NAME regex, not a permission glob):

    { "matcher": "Write|Edit|MultiEdit|NotebookEdit|Bash",
      "hooks": [ { "type": "command",
                   "command": "python3 \"${CLAUDE_PROJECT_DIR:-.}/.claude/hooks/log-activity.py\"" } ] }

The log path is resolved relative to this file (.claude/hooks/ -> .claude/), so
it is correct regardless of the hook's working directory or environment.

SIZE BOUND. The log is append-only and gitignored, so nothing ever reclaimed it —
and turn-boundary.py reads it IN FULL on every Stop hook, making per-turn cost
rise monotonically forever. Both writers sync and wire downstream, so the growth
was inherited by every consuming repo. It is now capped at ACTIVITY_MAX_BYTES
(default 256 KiB) and rotated by dropping the oldest whole lines, keeping the
most recent ~75%. Override with ACTIVITY_MAX_BYTES; set 0 to disable rotation.
"""
import sys
import os
import json
import datetime

ROTATE_KEEP = 0.75
# Fourth field. Default observed: the line records a tool call that happened.
# inferred is accepted when the payload says so. Anything else stays observed.
# Old three-field lines stay valid. turn-boundary.py and trajectory-report.py
# ignore this field, so a line they do not fully understand still summarises.
FIDELITY_VALUES = ("observed", "inferred")


def fidelity_of(data: dict) -> str:
    raw = data.get("fidelity")
    if isinstance(raw, str) and raw.strip().lower() in FIDELITY_VALUES:
        return raw.strip().lower()
    return "observed"


def _max_bytes() -> int:
    try:
        return int(os.environ.get("ACTIVITY_MAX_BYTES") or 262144)
    except ValueError:
        return 262144


def rotate_if_needed(log_path: str) -> None:
    """Trim the oldest whole lines once the log exceeds its cap. Best-effort."""
    cap = _max_bytes()
    if cap <= 0:
        return
    try:
        if os.path.getsize(log_path) <= cap:
            return
        keep = int(cap * ROTATE_KEEP)
        with open(log_path, "rb") as fh:
            fh.seek(-keep, os.SEEK_END)
            tail = fh.read()
        # Drop the partial first line so the file always starts on a record.
        nl = tail.find(b"\n")
        tail = tail[nl + 1:] if nl != -1 else tail
        header = (
            f"<!-- rotated {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            f" — older entries dropped at the {cap} byte cap -->\n"
        ).encode("utf-8")
        tmp = log_path + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(header)
            fh.write(tail)
        os.replace(tmp, log_path)
    except Exception:
        return  # rotation is best-effort and must never break the hook


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except Exception:
        return 0  # malformed/empty payload — do nothing

    tool = data.get("tool_name", "") or ""
    tool_input = data.get("tool_input", {}) or {}
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if tool == "Bash":
        detail = (tool_input.get("command") or "").replace("\n", " ")[:120]
        label = "Bash "
    elif tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        detail = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
        # Don't log writes to the activity log or the TODO file themselves.
        if os.path.basename(detail) in ("activity.md", "TODO.md"):
            return 0
        label = "Write" if tool == "Write" else "Edit "
    else:
        return 0  # tool not tracked

    if not detail:
        return 0

    log_path = os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "activity.md")
    )
    try:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"{ts} | {label} | {detail} | fidelity={fidelity_of(data)}\n")
    except Exception:
        return 0  # log not writable — stay silent
    rotate_if_needed(log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
