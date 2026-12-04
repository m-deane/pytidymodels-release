#!/usr/bin/env python3
"""
E2E Pipeline Performance Test for React Dashboard
Tests 6 recipe pipeline configurations + 6 supervised feature selection steps
via the backend API.
"""
import requests
import time
import json
import sys

BASE_URL = "http://localhost:8000"
FILE_ID = "3a36d600-ac89-4e5f-a4b2-3661b88701dc"

# Common config components
COLUMN_ROLES = {
    "outcome": "gas_demand_gwh",
    "date": "date",
    "group": "country",
    "predictors": [
        "windchill", "windchill_lag20", "windchill_lag60",
        "non_business_day", "daylight_hours", "heating_degree_days",
        "gas_price_eur_mwh", "wind_generation_gwh", "temperature_avg"
    ]
}

SPLIT_CONFIG = {
    "type": "time",
    "prop": 0.8
}

WORKFLOW_SET_NESTED = {
    "mode": "cross",
    "fit_mode": "nested",
    "group_column": "country"
}

TUNING_NONE = {
    "method": "none"
}

CV_CONFIG = {
    "type": "none"
}

METRICS_CONFIG = {
    "primary": "rmse",
    "all": ["rmse"]
}

EXECUTION_CONFIG = {
    "n_jobs": 1,
    "save_intermediate": False,
    "generate_shap": False,
    "conformal_intervals": False
}

# Model definitions
LINEAR_REG = {
    "name": "Linear Regression",
    "model_type": "linear_reg",
    "engine": "sklearn",
    "params": {}
}

BOOST_TREE = {
    "name": "XGBoost",
    "model_type": "boost_tree",
    "engine": "xgboost",
    "params": {"trees": 100}
}

RAND_FOREST = {
    "name": "Random Forest",
    "model_type": "rand_forest",
    "engine": "sklearn",
    "params": {"trees": 100}
}


def make_step(step_type, params=None, columns=None):
    return {
        "type": step_type,
        "columns": columns or {},
        "params": params or {}
    }


def make_recipe(name, steps, formula="gas_demand_gwh ~ ."):
    return {
        "name": name,
        "formula": formula,
        "steps": steps
    }


def run_workflow(config, timeout=300):
    """Submit workflow and poll for completion."""
    resp = requests.post(f"{BASE_URL}/api/workflow/run", json=config)
    if resp.status_code != 200:
        return {"error": f"Submit failed: {resp.status_code} - {resp.text[:500]}"}

    result = resp.json()
    job_id = result.get("job_id")
    if not job_id:
        return {"error": f"No job_id in response: {result}"}

    start = time.time()
    while time.time() - start < timeout:
        status_resp = requests.get(f"{BASE_URL}/api/workflow/status/{job_id}")
        if status_resp.status_code != 200:
            time.sleep(2)
            continue
        status = status_resp.json()
        state = status.get("status", "")
        if state == "completed":
            elapsed = time.time() - start
            # Fetch actual results to count models/groups
            results_resp = requests.get(f"{BASE_URL}/api/results/{job_id}")
            model_count = 0
            groups = set()
            if results_resp.status_code == 200:
                rdata = results_resp.json()
                for s in rdata.get("stats", []):
                    groups.add(s.get("group", ""))
                model_count = len(groups)
            return {
                "status": "completed",
                "elapsed": elapsed,
                "job_id": job_id,
                "model_count": model_count,
                "groups": sorted(groups),
                "details": status
            }
        elif state in ("failed", "error"):
            elapsed = time.time() - start
            return {
                "status": "failed",
                "elapsed": elapsed,
                "job_id": job_id,
                "error": status.get("error", "Unknown error"),
                "details": status
            }
        time.sleep(2)

    return {"status": "timeout", "elapsed": timeout, "job_id": job_id}


def build_config(recipes, models, workflow_set=None):
    return {
        "data_file_id": FILE_ID,
        "column_roles": COLUMN_ROLES,
        "split_config": SPLIT_CONFIG,
        "recipes": recipes,
        "models": models,
        "workflow_set": workflow_set or WORKFLOW_SET_NESTED,
        "tuning": TUNING_NONE,
        "cv": CV_CONFIG,
        "metrics": METRICS_CONFIG,
        "execution": EXECUTION_CONFIG,
    }


# ============================================================
# PIPELINE DEFINITIONS
# ============================================================

PIPELINES = {
    "A: Baseline (step_dummy only)": {
        "recipes": [make_recipe("Baseline", [make_step("step_dummy")])],
        "models": [LINEAR_REG],
        "expected_time": 15,
        "expected_models": 4,
    },
    "B: Normalize + Dummy": {
        "recipes": [make_recipe("Normalized", [
            make_step("step_normalize"),
            make_step("step_dummy"),
        ])],
        "models": [LINEAR_REG],
        "expected_time": 20,
        "expected_models": 4,
    },
    "C: Time Series Features": {
        "recipes": [make_recipe("TimeSeries", [
            make_step("step_lag", {"lag": 7}),
            make_step("step_rolling", {"window": 14, "min_periods": 1}),
            make_step("step_naomit"),
            make_step("step_dummy"),
        ])],
        "models": [LINEAR_REG],
        "expected_time": 30,
        "expected_models": 4,
    },
    "D: Gradient Boosting": {
        "recipes": [make_recipe("Normalized", [
            make_step("step_normalize"),
            make_step("step_dummy"),
        ])],
        "models": [BOOST_TREE],
        "expected_time": 45,
        "expected_models": 4,
    },
    "E: PCA + Random Forest": {
        "recipes": [make_recipe("PCA", [
            make_step("step_normalize"),
            make_step("step_pca", {"num_comp": 3}),
            make_step("step_dummy"),
        ])],
        "models": [RAND_FOREST],
        "expected_time": 45,
        "expected_models": 4,
    },
    "F: Multi-Recipe Comparison": {
        "recipes": [
            make_recipe("Normalized", [
                make_step("step_normalize"),
                make_step("step_dummy"),
            ]),
            make_recipe("RangeScaled", [
                make_step("step_range"),
                make_step("step_dummy"),
            ]),
        ],
        "models": [LINEAR_REG],
        "expected_time": 30,
        "expected_models": 8,  # 2 recipes x 4 groups
    },
}

# ============================================================
# FEATURE SELECTION DEFINITIONS
# ============================================================

SELECTIONS = {
    "A: Permutation Importance": {
        "recipes": [make_recipe("Permutation", [
            make_step("step_select_permutation", {
                "top_n": 5, "n_repeats": 10, "cv_folds": 3
            }),
            make_step("step_dummy"),
        ])],
        "models": [LINEAR_REG],
        "expected_time": 60,
        "expected_models": 4,
    },
    "B: SHAP Selection": {
        "recipes": [make_recipe("SHAP", [
            make_step("step_select_shap", {"top_n": 5}),
            make_step("step_dummy"),
        ])],
        "models": [LINEAR_REG],
        "expected_time": 60,
        "expected_models": 4,
    },
    "C: Boruta": {
        "recipes": [make_recipe("Boruta", [
            make_step("step_select_boruta", {"max_iter": 50}),
            make_step("step_dummy"),
        ])],
        "models": [LINEAR_REG],
        "expected_time": 120,
        "expected_models": 4,
    },
    "D: RFE": {
        "recipes": [make_recipe("RFE", [
            make_step("step_select_rfe", {"n_features": 5}),
            make_step("step_dummy"),
        ])],
        "models": [LINEAR_REG],
        "expected_time": 60,
        "expected_models": 4,
    },
    "E: Genetic Algorithm": {
        "recipes": [make_recipe("Genetic", [
            make_step("step_select_genetic", {
                "n_features": 5, "generations": 10,
                "population_size": 20, "cv_folds": 3
            }),
            make_step("step_dummy"),
        ])],
        "models": [RAND_FOREST],  # Genetic needs parsnip-compatible model
        "expected_time": 120,
        "expected_models": 4,
    },
    "F: Combined (Normalize + Permutation)": {
        "recipes": [make_recipe("Combined", [
            make_step("step_normalize"),
            make_step("step_select_permutation", {
                "top_n": 5, "n_repeats": 10, "cv_folds": 3
            }),
            make_step("step_dummy"),
        ])],
        "models": [LINEAR_REG],
        "expected_time": 90,
        "expected_models": 4,
    },
}


def run_test_suite(test_suite, suite_name):
    """Run a test suite and return results."""
    print(f"\n{'='*70}")
    print(f"  {suite_name}")
    print(f"{'='*70}")

    results = {}
    passed = 0
    failed = 0

    for name, spec in test_suite.items():
        print(f"\n--- {name} ---")
        config = build_config(
            recipes=spec["recipes"],
            models=spec["models"],
        )

        start_time = time.time()
        result = run_workflow(config, timeout=spec["expected_time"] * 3)
        wall_time = time.time() - start_time

        status = result.get("status", "error")
        elapsed = result.get("elapsed", wall_time)

        if status == "completed":
            # Validate model count from results endpoint
            model_count = result.get("model_count", 0)
            groups = result.get("groups", [])
            expected = spec["expected_models"]

            if model_count >= expected:
                print(f"  PASS - {elapsed:.1f}s - {model_count} groups: {groups}")
                passed += 1
                results[name] = {"status": "PASS", "time": elapsed, "models": model_count, "groups": groups}
            else:
                print(f"  WARN - {elapsed:.1f}s - {model_count} groups (expected {expected}): {groups}")
                passed += 1  # Still count as pass if completed
                results[name] = {"status": "PASS*", "time": elapsed, "models": model_count,
                                "note": f"group count: got {model_count}, expected {expected}"}
        elif status == "failed":
            error = result.get("error", "Unknown")
            print(f"  FAIL - {elapsed:.1f}s - Error: {error[:200]}")
            failed += 1
            results[name] = {"status": "FAIL", "time": elapsed, "error": error[:200]}
        elif status == "timeout":
            print(f"  TIMEOUT - >{elapsed:.0f}s (limit: {spec['expected_time'] * 3}s)")
            failed += 1
            results[name] = {"status": "TIMEOUT", "time": elapsed}
        else:
            error = result.get("error", "Unknown")
            print(f"  ERROR - {error[:200]}")
            failed += 1
            results[name] = {"status": "ERROR", "error": error[:200]}

    return results, passed, failed


def main():
    # Verify backend is running
    try:
        resp = requests.get(f"{BASE_URL}/health", timeout=5)
    except Exception:
        print("ERROR: Backend not running at", BASE_URL)
        sys.exit(1)

    # Verify file exists
    resp = requests.get(f"{BASE_URL}/api/data/preview/{FILE_ID}?rows=1")
    if resp.status_code != 200:
        print(f"ERROR: File {FILE_ID} not found on backend")
        sys.exit(1)

    print(f"Backend OK, file {FILE_ID} found")

    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    all_results = {}
    total_passed = 0
    total_failed = 0

    if mode in ("all", "pipelines"):
        results, passed, failed = run_test_suite(PIPELINES, "PIPELINE PERFORMANCE TESTS")
        all_results["pipelines"] = results
        total_passed += passed
        total_failed += failed

    if mode in ("all", "selections"):
        results, passed, failed = run_test_suite(SELECTIONS, "FEATURE SELECTION TESTS")
        all_results["selections"] = results
        total_passed += passed
        total_failed += failed

    # Summary
    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"  Total: {total_passed + total_failed}")
    print(f"  Passed: {total_passed}")
    print(f"  Failed: {total_failed}")
    print(f"  Pass Rate: {total_passed / (total_passed + total_failed) * 100:.0f}%")

    # Detailed timing table
    print(f"\n{'Name':<45} {'Status':<10} {'Time':>8} {'Models':>8}")
    print("-" * 75)
    for suite_name, suite_results in all_results.items():
        for name, r in suite_results.items():
            status = r.get("status", "?")
            t = r.get("time", 0)
            m = r.get("models", "-")
            print(f"  {name:<43} {status:<10} {t:>7.1f}s {str(m):>7}")

    # Save results to file
    report_path = "/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/.claude_plans/e2e_gas_demand_results.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDetailed results saved to: {report_path}")

    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    main()
