#!/bin/bash
# Checks for incomplete sprint work in .claude/checkpoints/
if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  echo "usage: check-incomplete-sprints.sh"
  echo "Scans .claude/checkpoints/*/manifest.json for agents missing their output file."
  exit 0
fi
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -d "$SCRIPT_DIR/../checkpoints" ] || exit 0
CHECKPOINT_DIR="$(cd "$SCRIPT_DIR/../checkpoints" && pwd)"

if [ ! -d "$CHECKPOINT_DIR" ]; then
  exit 0
fi

found=0
for manifest in "$CHECKPOINT_DIR"/*/manifest.json; do
  [ -f "$manifest" ] || continue
  sprint_dir="$(dirname "$manifest")"
  sprint_name="$(basename "$sprint_dir")"

  # Check each agent listed in manifest for missing output file
  # Use env vars instead of string interpolation to prevent Python code injection
  # via crafted checkpoint directory names containing single quotes
  incomplete=$(MANIFEST="$manifest" SPRINT_DIR="$sprint_dir" SPRINT_NAME="$sprint_name" python3 -c "
import json, os
manifest = os.environ['MANIFEST']
sprint_dir = os.environ['SPRINT_DIR']
sprint_name = os.environ['SPRINT_NAME']
try:
    with open(manifest) as f:
        data = json.load(f)
    agents = data.get('agents', [])
    missing = [a['name'] for a in agents if not os.path.exists(sprint_dir + '/' + a['name'] + '.md')]
    if missing:
        print('Sprint ' + data.get('id', sprint_name) + ' incomplete: ' + ', '.join(missing))
except Exception:
    pass
" 2>/dev/null)

  if [ -n "$incomplete" ]; then
    echo "WARNING: $incomplete"
    found=1
  fi
done

exit $found
