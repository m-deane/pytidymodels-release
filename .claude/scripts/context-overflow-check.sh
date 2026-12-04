#!/usr/bin/env bash
# Emit a context-usage warning when the session passes a threshold.
#
# Wired as a PostToolUse hook (see .claude/settings.json and, for downstream
# repos, .claude/scripts/merge-activity-hooks.py). Three contracts matter and
# all three were broken before 2026-08-02 — see
# .claude/reviews/2026-08-02-context-and-cost-management.md §2:
#
#   1. TRANSCRIPT PATH comes from the hook payload on STDIN as `transcript_path`.
#      It is NOT in an environment variable. The old `CLAUDE_TRANSCRIPT` env read
#      never resolved, and the `find -mmin -5 | head -1` fallback selected an
#      arbitrary recent JSONL — frequently a SUBAGENT transcript, not this
#      session's. The fallbacks are retained only for manual CLI invocation.
#   2. OUTPUT CHANNEL must be structured JSON on stdout. Anthropic's hooks
#      reference: "For most events, stdout is written to the debug log but not
#      shown in the transcript. The exceptions are UserPromptSubmit,
#      UserPromptExpansion, and SessionStart." PostToolUse is NOT an exception,
#      so the old bare `printf CONTEXT_WARNING...` was written to the debug log
#      and never reached the model. `hookSpecificOutput.additionalContext` is the
#      documented channel that does: it "passes a string from your hook into
#      Claude's context window", wrapped in a system reminder.
#   3. WINDOW SIZE is configurable via CONTEXT_WINDOW_TOKENS. It was hardcoded to
#      200000 in two languages, which under-reports ~5x on a 1M-context model.
#
# RE-DERIVING CONTEXT_WINDOW_TOKENS (2026-09-08). The value is not discoverable
# from any file in this repo, but a LOWER BOUND is measurable from the session's
# own transcript: every assistant entry carries `message.usage`, and
# input_tokens + cache_read_input_tokens + cache_creation_input_tokens +
# output_tokens is the context actually sent for that request. The largest such
# sum that did NOT error is a proven floor.
#
#   python3 - <<'EOF'
#   import json, glob, os
#   t = max(glob.glob(os.path.expanduser('~/.claude/projects/*/*.jsonl')), key=os.path.getmtime)
#   mx = 0
#   for line in open(t, encoding='utf-8', errors='ignore'):
#       try: u = (json.loads(line).get('message') or {}).get('usage') or {}
#       except Exception: continue
#       if u: mx = max(mx, sum(u.get(k, 0) for k in (
#           'input_tokens','cache_read_input_tokens',
#           'cache_creation_input_tokens','output_tokens')))
#   print(mx)
#   EOF
#
# Measured this way on 2026-09-08: 405537 tokens in one successful request —
# proof the 200000 default was wrong by >2x, which is why this hook fired
# "100%" on nearly every call of a long session. `settings.json` now sets
# 1000000. That figure is the next standard tier ABOVE the measured floor and is
# NOT itself verified; re-run the snippet and raise it if a larger request
# succeeds. Erring high means the warning fires late rather than constantly —
# the opposite failure, and the one worth re-checking after a model change.
#
# Env overrides: CONTEXT_OVERFLOW_THRESHOLD (percent, default 80)
#                CONTEXT_WINDOW_TOKENS      (tokens,  default 200000)
# Always exits 0 — advisory only, never interferes with a tool call.
# Pure bash + Python 3 standard library. No network, no API key.

set -euo pipefail

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  echo "usage: context-overflow-check.sh"
  echo "Advisory PostToolUse hook: reads a transcript_path JSON payload on stdin"
  echo "(or falls back to CLAUDE_TRANSCRIPT / recent transcript discovery for a"
  echo "manual CLI run) and warns via hookSpecificOutput when usage crosses"
  echo "CONTEXT_OVERFLOW_THRESHOLD percent of CONTEXT_WINDOW_TOKENS. Always exits 0."
  exit 0
fi

THRESHOLD="${CONTEXT_OVERFLOW_THRESHOLD:-80}"
WINDOW="${CONTEXT_WINDOW_TOKENS:-200000}"
# Whether the window was configured or defaulted is load-bearing for the reader:
# a warning computed from the 200000 default on a larger-context model is a
# misconfiguration, not an overflow, and is indistinguishable from a real one
# unless the message says so. Observed 2026-09-07: this hook fired
# "100% of a 200000-token window" on nearly every tool call of a long session
# while CONTEXT_WINDOW_TOKENS was unset, and the session had ample headroom.
if [ -n "${CONTEXT_WINDOW_TOKENS:-}" ]; then
  WINDOW_SRC="configured"
else
  WINDOW_SRC="DEFAULT — CONTEXT_WINDOW_TOKENS is unset; if this model's window is larger, this warning is a misconfiguration, not an overflow"
fi

# Stdin is a pipe when invoked as a hook, a TTY when invoked by hand. The two
# cases must NOT share a fallback path: guessing a transcript in hook context is
# what made the old version fire warnings computed from an unrelated subagent
# transcript. In hook context, no `transcript_path` means exit silently.
HOOK_CONTEXT=0
PAYLOAD=""
if [ ! -t 0 ]; then
  HOOK_CONTEXT=1
  PAYLOAD="$(cat 2>/dev/null || true)"
fi

TRANSCRIPT=""
if [ -n "$PAYLOAD" ]; then
  TRANSCRIPT="$(printf '%s' "$PAYLOAD" | python3 -c "
import json, sys
try:
    print(json.load(sys.stdin).get('transcript_path', '') or '')
except Exception:
    pass
" 2>/dev/null || true)"
fi

if [ -z "$TRANSCRIPT" ]; then
  # Hook context with no usable payload: report nothing rather than guess.
  [ "$HOOK_CONTEXT" -eq 1 ] && exit 0
  # Manual CLI invocation only — best-effort discovery.
  TRANSCRIPT="${CLAUDE_TRANSCRIPT:-}"
  if [ -z "$TRANSCRIPT" ] && [ -d "$HOME/.claude/projects" ]; then
    TRANSCRIPT="$(find "$HOME/.claude/projects" -name "*.jsonl" -type f -mmin -5 2>/dev/null | head -1)"
  fi
fi

[ -z "$TRANSCRIPT" ] && exit 0
[ ! -f "$TRANSCRIPT" ] && exit 0

# Most recent assistant usage record, as a percentage of the window.
PERCENT=$(WINDOW="$WINDOW" python3 -c "
import json, os, sys

path = sys.argv[1]
if not os.path.realpath(path).startswith(os.path.expanduser('~/.claude/')):
    sys.exit(0)
try:
    window = int(os.environ.get('WINDOW') or 200000)
except ValueError:
    window = 200000
if window <= 0:
    sys.exit(0)

# Tail-read: transcripts grow without bound, and this runs on every matched tool
# call. readlines() over the whole file made the hook O(transcript size) per call.
try:
    with open(path, 'rb') as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        span = min(size, 262144)
        f.seek(size - span)
        lines = f.read().decode('utf-8', 'replace').splitlines()
    for line in reversed(lines[-40:]):
        try:
            d = json.loads(line.strip())
        except (json.JSONDecodeError, ValueError):
            continue
        if d.get('type') != 'assistant':
            continue
        u = (d.get('message') or {}).get('usage') or {}
        total = (u.get('input_tokens', 0)
                 + u.get('cache_read_input_tokens', 0)
                 + u.get('cache_creation_input_tokens', 0))
        if total > 0:
            print(int(min(100, (total / window) * 100)))
            break
except Exception:
    pass
" "$TRANSCRIPT" 2>/dev/null || true)

[ -z "$PERCENT" ] && exit 0
[ "$PERCENT" -ge "$THRESHOLD" ] || exit 0

# Structured output — the documented channel that reaches the model.
PERCENT="$PERCENT" THRESHOLD="$THRESHOLD" WINDOW="$WINDOW" WINDOW_SRC="$WINDOW_SRC" python3 -c "
import json, os
pct, thr, win = os.environ['PERCENT'], os.environ['THRESHOLD'], os.environ['WINDOW']
src = os.environ['WINDOW_SRC']
msg = (f'CONTEXT_WARNING: context usage is at {pct}% of a {win}-token window '
       f'[{src}] (threshold {thr}%). Checkpoint any pending work now, then compact or '
       f'start a fresh session. Run /context-budget for a prune/checkpoint/proceed call.')
print(json.dumps({'hookSpecificOutput': {
    'hookEventName': 'PostToolUse', 'additionalContext': msg}}))
"
