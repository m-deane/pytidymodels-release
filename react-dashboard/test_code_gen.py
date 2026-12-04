"""
Full-loop test: generate Python code from workflow builder pattern,
run it, and produce JSON compatible with the React dashboard import.

Usage:
    cd /Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels
    source py-tidymodels2/bin/activate
    python react-dashboard/test_code_gen.py
"""

import pandas as pd
import numpy as np
import json
import sys
import os

# Ensure the project root is on the path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from py_parsnip import linear_reg, rand_forest
from py_recipes import Recipe
from py_workflows import Workflow
from py_rsample import vfold_cv
from py_yardstick import metric_set, rmse, mae, r_squared

# ============================================
# Step 1: Load the boston_housing dataset
# ============================================
csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend", "sample_data", "boston_housing.csv")
print(f"Loading data from: {csv_path}")
df = pd.read_csv(csv_path)
print(f"Data shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Target (medv) range: {df['medv'].min():.1f} - {df['medv'].max():.1f}")
print()

# ============================================
# Step 2: Define recipe and models
# ============================================
recipe = Recipe("medv ~ .", df)
lr = linear_reg()
rf = rand_forest(trees=100).set_mode("regression")

# ============================================
# Step 3: Fit each model and extract outputs
# ============================================
all_outputs = []
all_stats = []
all_coefficients = []

models = [
    (lr, "linear_reg"),
    (rf, "rand_forest"),
]

for model, model_name in models:
    print(f"--- Fitting {model_name} ---")
    wf = Workflow().add_recipe(recipe).add_model(model)
    fit = wf.fit(df)
    outputs, coefficients, stats = fit.extract_outputs()

    print(f"  Outputs shape: {outputs.shape}, columns: {list(outputs.columns)}")
    print(f"  Coefficients shape: {coefficients.shape}, columns: {list(coefficients.columns)}")
    print(f"  Stats shape: {stats.shape}, columns: {list(stats.columns)}")

    # Add model identification columns expected by dashboard
    # Dashboard OutputRow expects: model_id, model, wflow_id, split, actuals, fitted, residuals
    outputs["model_id"] = model_name
    outputs["model"] = model_name
    outputs["wflow_id"] = f"recipe_1_{model_name}"

    # Ensure 'split' column exists (extract_outputs should provide it)
    if "split" not in outputs.columns:
        outputs["split"] = "train"

    # Dashboard StatRow expects: model_id, model, wflow_id, metric, value, split
    stats["model_id"] = model_name
    stats["model"] = model_name
    stats["wflow_id"] = f"recipe_1_{model_name}"

    # Dashboard CoefficientRow expects: model_id, model, wflow_id, variable, coefficient
    if len(coefficients) > 0:
        coefficients["model_id"] = model_name
        coefficients["model"] = model_name
        coefficients["wflow_id"] = f"recipe_1_{model_name}"
        # Ensure both 'variable' and 'coefficient' columns exist
        if "variable" not in coefficients.columns and "term" in coefficients.columns:
            coefficients["variable"] = coefficients["term"]
        if "coefficient" not in coefficients.columns and "estimate" in coefficients.columns:
            coefficients["coefficient"] = coefficients["estimate"]

    all_outputs.append(outputs)
    all_stats.append(stats)
    if len(coefficients) > 0:
        all_coefficients.append(coefficients)

    print(f"  Done: {len(outputs)} output rows, {len(stats)} stat rows, {len(coefficients)} coef rows")
    print()

# ============================================
# Step 4: Combine all results
# ============================================
combined_outputs = pd.concat(all_outputs, ignore_index=True)
combined_stats = pd.concat(all_stats, ignore_index=True)
combined_coefficients = pd.concat(all_coefficients, ignore_index=True) if all_coefficients else pd.DataFrame()

print("=" * 60)
print("Combined results:")
print(f"  Outputs: {len(combined_outputs)} rows")
print(f"  Stats: {len(combined_stats)} rows")
print(f"  Coefficients: {len(combined_coefficients)} rows")
print()

# Show sample of each
print("--- Sample Outputs ---")
print(combined_outputs.head(3).to_string())
print()

print("--- Sample Stats ---")
print(combined_stats.head(10).to_string())
print()

if len(combined_coefficients) > 0:
    print("--- Sample Coefficients ---")
    print(combined_coefficients.head(5).to_string())
    print()

# ============================================
# Step 5: Convert to JSON for dashboard import
# ============================================

def convert_value(v):
    """Convert numpy/pandas types to JSON-serializable Python types."""
    if isinstance(v, (np.integer,)):
        return int(v)
    elif isinstance(v, (np.floating,)):
        if np.isnan(v) or np.isinf(v):
            return None
        return float(v)
    elif isinstance(v, np.ndarray):
        return v.tolist()
    elif isinstance(v, pd.Timestamp):
        return str(v)
    elif pd.isna(v):
        return None
    return v


def df_to_records(dataframe):
    """Convert DataFrame to list of dicts with proper type handling."""
    records = dataframe.to_dict(orient="records")
    return [
        {k: convert_value(v) for k, v in record.items()}
        for record in records
    ]


result = {
    "metadata": {"workflowName": "Code Gen Test Run"},
    "outputs": df_to_records(combined_outputs),
    "stats": df_to_records(combined_stats),
    "coefficients": df_to_records(combined_coefficients) if len(combined_coefficients) > 0 else [],
}

output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_results.json")
with open(output_path, "w") as f:
    json.dump(result, f, indent=2, default=str)

print(f"Results saved to: {output_path}")
print(f"JSON file size: {os.path.getsize(output_path) / 1024:.1f} KB")

# ============================================
# Step 6: Validate the JSON structure
# ============================================
print()
print("=" * 60)
print("JSON Structure Validation:")

with open(output_path, "r") as f:
    loaded = json.load(f)

# Check required fields
checks = []

# Metadata
has_metadata = "metadata" in loaded and "workflowName" in loaded["metadata"]
checks.append(("metadata.workflowName", has_metadata))

# Outputs
outputs_list = loaded.get("outputs", [])
if len(outputs_list) > 0:
    first_output = outputs_list[0]
    for field in ["model_id", "model", "wflow_id", "split", "actuals", "fitted", "residuals"]:
        checks.append((f"outputs[0].{field}", field in first_output))

# Stats
stats_list = loaded.get("stats", [])
if len(stats_list) > 0:
    first_stat = stats_list[0]
    for field in ["model_id", "model", "wflow_id", "metric", "value"]:
        checks.append((f"stats[0].{field}", field in first_stat))

# Coefficients
coefficients_list = loaded.get("coefficients", [])
if len(coefficients_list) > 0:
    first_coef = coefficients_list[0]
    for field in ["model_id", "model", "wflow_id", "variable", "coefficient"]:
        checks.append((f"coefficients[0].{field}", field in first_coef))

all_passed = True
for name, passed in checks:
    status = "PASS" if passed else "FAIL"
    if not passed:
        all_passed = False
    print(f"  [{status}] {name}")

print()
if all_passed:
    print("ALL CHECKS PASSED - JSON is ready for dashboard import")
else:
    print("SOME CHECKS FAILED - review the output above")

print()
print(f"Total output rows: {len(outputs_list)}")
print(f"Total stat rows: {len(stats_list)}")
print(f"Total coefficient rows: {len(coefficients_list)}")
print(f"Unique models: {set(o['model_id'] for o in outputs_list)}")
print(f"Unique workflows: {set(o['wflow_id'] for o in outputs_list)}")
print(f"Unique splits: {set(o['split'] for o in outputs_list)}")
if stats_list:
    print(f"Metrics available: {set(s['metric'] for s in stats_list)}")
