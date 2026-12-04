#!/bin/bash
# Regenerate every script-backed textbook figure in the ayu night-owl theme.
# Order matters: the recovered 2026-10 generators run first, then the current
# generators, which own the newer versions of shared outputs (e.g. sa_ch44/48).
cd "$(dirname "$0")/../.." || exit 1
RECOVERED="wave_c g1_operator_hub g2 g3 g4 g5_subject style_a_chapter visual_upgrade"
CURRENT="ch39_panel ch42_ch49_ch95_ch105 ch44_ch48 ws8a_ch01_33 quickstart ch79_ch83 ch84_path ch85_diagnostics ch86_selection ch87_refinery ch88_pipeline_spreads ch89_gas_storage ch95_wape part10_signals part11_optim part12_sens part12_sens_extra sens_chapter part13_story concept_diagrams code_output"
LIST="${*:-$RECOVERED $CURRENT}"
for n in $LIST; do
  echo "== $n"; timeout 900 python3 textbook/scripts/generate_${n}_figures.py 2>&1 | grep -v findfont | tail -3 || true
done
[ $# -eq 0 ] && { echo "== style preview"; python3 textbook/scripts/generate_ddods_style_preview.py 2>&1 | tail -1; }
[ $# -eq 0 ] && (cd textbook-site && for f in scripts/generate_*.py; do python3 "$f" >/dev/null 2>&1 || echo "FAIL $f"; done)
echo ALLDONE
