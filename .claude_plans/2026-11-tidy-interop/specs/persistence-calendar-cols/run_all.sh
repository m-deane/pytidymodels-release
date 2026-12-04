#!/bin/bash
# usage: PYTHONPATH=<code root> bash run_all.sh   (prints exit codes)
d=$(cd "$(dirname "$0")" && pwd)
for f in "$d"/ac/ac*.py; do
  out=$(python3 -B "$f" 2>&1); rc=$?
  echo "$(basename $f) exit=$rc :: $(echo "$out" | tail -1)"
done
