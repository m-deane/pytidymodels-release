#!/bin/zsh
# Run every config in _e2e_configs through the harness, capture JSON verdicts.
cd "/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/react-dashboard/tests"
source ../../py-tidymodels2/bin/activate
OUT=/tmp/e2e_results
mkdir -p "$OUT"
for f in _e2e_configs/*.json; do
  base=$(basename "$f" .json)
  python e2e_harness.py "$f" > "$OUT/$base.json" 2> "$OUT/$base.err"
  ec=$?
  echo "$ec $base"
done
