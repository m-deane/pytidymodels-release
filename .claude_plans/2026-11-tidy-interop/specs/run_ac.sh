#!/usr/bin/env bash
# usage: run_ac.sh <spec-slug> <worktree-root>   — prints one line per AC script with its real exit code
S=$(cd "$(dirname "$0")" && pwd); spec=$1; root=$2; fail=0
for f in "$S/$spec"/ac/ac*.py; do
  out=$(cd "$S/$spec/ac" && REPO_ROOT="$root" PYTHONPATH="$root:$S/$spec/ac" python3 -B "$f" 2>&1); rc=$?
  name=${f##*/}; echo "$name exit=$rc :: $(printf '%s' "$out" | tail -1 | cut -c1-160)"
  [ $rc -ne 0 ] && fail=1
done
exit $fail
