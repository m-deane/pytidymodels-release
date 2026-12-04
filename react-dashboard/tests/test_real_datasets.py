"""
Comprehensive Real Dataset Testing for py-tidymodels Dashboard
Tests the full py-tidymodels integration without any mock data.
"""

import requests
import time
import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

API = "http://localhost:8000/api"

@dataclass
class TestResult:
    name: str
    category: str
    status: str  # 'pass', 'fail', 'error'
    duration_ms: float
    error: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)


def upload_file(file_path: str) -> Optional[str]:
    """Upload a CSV file and return file_id."""
    with open(file_path, 'rb') as f:
        files = {'file': (Path(file_path).name, f, 'text/csv')}
        resp = requests.post(f"{API}/data/upload", files=files)

    if resp.status_code == 200:
        return resp.json()['file_id']
    else:
        print(f"Upload failed: {resp.status_code} - {resp.text[:200]}")
        return None


def run_workflow(config: Dict[str, Any], timeout: int = 120) -> Dict[str, Any]:
    """Run a workflow and return results."""
    resp = requests.post(f"{API}/workflow/run", json=config)
    if resp.status_code != 200:
        return {"status": "error", "error": f"Failed to start: {resp.text[:200]}"}

    job_id = resp.json()['job_id']
    start_time = time.time()

    while time.time() - start_time < timeout:
        status_resp = requests.get(f"{API}/workflow/status/{job_id}")
        status = status_resp.json()

        if status['status'] == 'completed':
            # Fetch actual results
            try:
                stats_resp = requests.get(f"{API}/results/{job_id}/stats")
                stats = stats_resp.json() if stats_resp.status_code == 200 else []
                return {
                    "status": "completed",
                    "job_id": job_id,
                    "stats": stats,
                    "duration": time.time() - start_time
                }
            except Exception as e:
                return {"status": "completed", "job_id": job_id, "stats": [], "error": str(e)}

        elif status['status'] == 'failed':
            return {"status": "failed", "error": status.get('error', 'Unknown error')}

        time.sleep(0.5)

    return {"status": "timeout", "error": f"Exceeded {timeout}s timeout"}


def run_one_model(
    file_id: str,
    model_type: str,
    model_name: str,
    target: str,
    predictors: List[str],
    date_col: Optional[str] = None,
    engine: str = "sklearn",
    params: Dict[str, Any] = None,
    cv_folds: int = 3,
) -> TestResult:
    """Test a single model type."""
    start = time.time()

    config = {
        "data_file_id": file_id,
        "column_roles": {
            "target": target,
            "predictors": predictors,
            "date": date_col,
        },
        "split_config": {"prop": 0.8},
        "recipes": [{
            "name": "basic",
            "formula": f"{target} ~ {' + '.join(predictors)}",
            "steps": []
        }],
        "models": [{
            "name": model_name,
            "model_type": model_type,
            "engine": engine,
            "params": params or {}
        }],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "fit_resamples"},
        "cv": {"type": "vfold_cv", "v": cv_folds},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "rsq"]},
        "execution": {"n_jobs": 1, "save_intermediate": False, "generate_shap": False, "conformal_intervals": False}
    }

    result = run_workflow(config)
    duration = (time.time() - start) * 1000

    if result["status"] == "completed":
        stats = result.get("stats", [])
        metrics = {}
        for s in stats:
            if s.get("metric") in ["rmse", "mae", "rsq"]:
                metrics[s["metric"]] = s.get("value", s.get("mean"))

        return TestResult(
            name=f"{model_name} ({model_type})",
            category="Model",
            status="pass",
            duration_ms=duration,
            metrics=metrics
        )
    else:
        return TestResult(
            name=f"{model_name} ({model_type})",
            category="Model",
            status="fail",
            duration_ms=duration,
            error=result.get("error", "Unknown")
        )


def run_tuning_method(
    file_id: str,
    method: str,
    target: str,
    predictors: List[str],
    date_col: Optional[str] = None,
) -> TestResult:
    """Test a tuning method."""
    start = time.time()

    config = {
        "data_file_id": file_id,
        "column_roles": {
            "target": target,
            "predictors": predictors,
            "date": date_col,
        },
        "split_config": {"prop": 0.8},
        "recipes": [{
            "name": "basic",
            "formula": f"{target} ~ {' + '.join(predictors)}",
            "steps": []
        }],
        "models": [{
            "name": "linear_reg",
            "model_type": "linear_reg",
            "engine": "sklearn",
            "params": {}
        }],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": method, "grid_levels": 3},
        "cv": {"type": "vfold_cv", "v": 3},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "save_intermediate": False, "generate_shap": False, "conformal_intervals": False}
    }

    result = run_workflow(config, timeout=180)
    duration = (time.time() - start) * 1000

    if result["status"] == "completed":
        return TestResult(
            name=f"Tuning: {method}",
            category="Tuning",
            status="pass",
            duration_ms=duration,
        )
    else:
        return TestResult(
            name=f"Tuning: {method}",
            category="Tuning",
            status="fail",
            duration_ms=duration,
            error=result.get("error", "Unknown")
        )


def run_multiple_models(
    file_id: str,
    target: str,
    predictors: List[str],
    date_col: Optional[str] = None,
) -> TestResult:
    """Test running multiple models in a workflow set."""
    start = time.time()

    config = {
        "data_file_id": file_id,
        "column_roles": {
            "target": target,
            "predictors": predictors,
            "date": date_col,
        },
        "split_config": {"prop": 0.8},
        "recipes": [{
            "name": "basic",
            "formula": f"{target} ~ {' + '.join(predictors)}",
            "steps": []
        }],
        "models": [
            {"name": "linear_reg", "model_type": "linear_reg", "engine": "sklearn", "params": {}},
            {"name": "decision_tree", "model_type": "decision_tree", "engine": "sklearn", "params": {}},
            {"name": "rand_forest", "model_type": "rand_forest", "engine": "sklearn", "params": {"trees": 50}},
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "fit_resamples"},
        "cv": {"type": "vfold_cv", "v": 3},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "rsq"]},
        "execution": {"n_jobs": 1, "save_intermediate": False, "generate_shap": False, "conformal_intervals": False}
    }

    result = run_workflow(config, timeout=120)
    duration = (time.time() - start) * 1000

    if result["status"] == "completed":
        stats = result.get("stats", [])
        # Count unique models in results
        models_found = set(s.get("model") for s in stats if s.get("model"))

        return TestResult(
            name="Multiple Models Comparison",
            category="WorkflowSet",
            status="pass",
            duration_ms=duration,
            metrics={"models_run": len(models_found)}
        )
    else:
        return TestResult(
            name="Multiple Models Comparison",
            category="WorkflowSet",
            status="fail",
            duration_ms=duration,
            error=result.get("error", "Unknown")
        )


def run_time_series_cv(
    file_id: str,
    target: str,
    predictors: List[str],
    date_col: str,
) -> TestResult:
    """Test time series cross-validation."""
    start = time.time()

    config = {
        "data_file_id": file_id,
        "column_roles": {
            "target": target,
            "predictors": predictors,
            "date": date_col,
        },
        "split_config": {"prop": 0.8, "split_type": "time"},
        "recipes": [{
            "name": "basic",
            "formula": f"{target} ~ {' + '.join(predictors)}",
            "steps": []
        }],
        "models": [{
            "name": "linear_reg",
            "model_type": "linear_reg",
            "engine": "sklearn",
            "params": {}
        }],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "fit_resamples"},
        "cv": {
            "type": "time_series_cv",
            "initial": 20,
            "assess": 5,
            "skip": 0,
            "slices": 3,
            "cumulative": True,
        },
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "save_intermediate": False, "generate_shap": False, "conformal_intervals": False}
    }

    result = run_workflow(config, timeout=120)
    duration = (time.time() - start) * 1000

    if result["status"] == "completed":
        return TestResult(
            name="Time Series CV",
            category="CV",
            status="pass",
            duration_ms=duration,
        )
    else:
        return TestResult(
            name="Time Series CV",
            category="CV",
            status="fail",
            duration_ms=duration,
            error=result.get("error", "Unknown")
        )


def run_all_tests():
    """Run comprehensive tests with real datasets."""
    print("=" * 70)
    print("COMPREHENSIVE REAL DATASET TESTING")
    print("=" * 70)
    print(f"API: {API}")
    print()

    # Check backend health
    try:
        resp = requests.get(f"{API.replace('/api', '')}/health")
        if resp.status_code != 200:
            print("ERROR: Backend not healthy")
            return 1
        print("✓ Backend is healthy")
    except Exception as e:
        print(f"ERROR: Cannot connect to backend: {e}")
        return 1

    results: List[TestResult] = []

    # ========================================
    # Upload Real Datasets
    # ========================================
    print("\n" + "=" * 70)
    print("PHASE 1: UPLOADING REAL DATASETS")
    print("=" * 70)

    preem_path = Path("/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/react-dashboard/backend/uploads/preem.csv")
    refinery_path = Path("/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/react-dashboard/backend/uploads/refinery_margins.csv")

    print(f"\nUploading {preem_path.name}...")
    preem_id = upload_file(str(preem_path))
    if preem_id:
        print(f"  ✓ Uploaded: {preem_id}")
    else:
        print("  ✗ Failed to upload preem.csv")
        return 1

    print(f"\nUploading {refinery_path.name}...")
    refinery_id = upload_file(str(refinery_path))
    if refinery_id:
        print(f"  ✓ Uploaded: {refinery_id}")
    else:
        print("  ✗ Failed to upload refinery_margins.csv")
        return 1

    # Preem dataset config
    preem_target = "target"
    preem_predictors = [
        "mean_med_diesel_crack_input1_trade_month_lag2",
        "mean_nwe_hsfo_crack_trade_month_lag1",
        "mean_nwe_lsfo_crack_trade_month",
        "new_sweet_sr_margin"
    ]
    preem_date = "date"

    # Refinery margins config
    refinery_target = "refinery_kbd"
    refinery_predictors = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
    refinery_date = "date"

    # ========================================
    # Test All Models
    # ========================================
    print("\n" + "=" * 70)
    print("PHASE 2: TESTING ALL SUPPORTED MODELS")
    print("=" * 70)

    models_to_test = [
        ("linear_reg", "Linear Regression", "sklearn", {}),
        ("poisson_reg", "Poisson Regression", "sklearn", {}),
        ("decision_tree", "Decision Tree", "sklearn", {}),
        ("rand_forest", "Random Forest", "sklearn", {"trees": 50}),
        ("boost_tree", "XGBoost", "xgboost", {"trees": 50}),
        ("svm_rbf", "SVM RBF", "sklearn", {}),
        ("svm_linear", "SVM Linear", "sklearn", {}),
        ("nearest_neighbor", "K-NN", "sklearn", {"neighbors": 5}),
    ]

    for model_type, model_name, engine, params in models_to_test:
        print(f"\nTesting {model_name}...", end=" ", flush=True)
        result = run_one_model(
            preem_id, model_type, model_name,
            preem_target, preem_predictors, preem_date,
            engine, params
        )
        results.append(result)

        if result.status == "pass":
            metrics_str = ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                    for k, v in result.metrics.items())
            print(f"✓ PASS ({result.duration_ms:.0f}ms) [{metrics_str}]")
        else:
            print(f"✗ FAIL: {result.error}")

    # ========================================
    # Test Tuning Methods
    # ========================================
    print("\n" + "=" * 70)
    print("PHASE 3: TESTING TUNING METHODS")
    print("=" * 70)

    tuning_methods = [
        "fit_resamples",
        "tune_grid",
        # Note: Other methods like tune_bayes may require tunable parameters
    ]

    for method in tuning_methods:
        print(f"\nTesting {method}...", end=" ", flush=True)
        result = run_tuning_method(
            preem_id, method,
            preem_target, preem_predictors, preem_date
        )
        results.append(result)

        if result.status == "pass":
            print(f"✓ PASS ({result.duration_ms:.0f}ms)")
        else:
            print(f"✗ FAIL: {result.error}")

    # ========================================
    # Test WorkflowSet (Multiple Models)
    # ========================================
    print("\n" + "=" * 70)
    print("PHASE 4: TESTING WORKFLOWSET")
    print("=" * 70)

    print("\nTesting multiple models comparison...", end=" ", flush=True)
    result = run_multiple_models(
        refinery_id, refinery_target, refinery_predictors, refinery_date
    )
    results.append(result)

    if result.status == "pass":
        print(f"✓ PASS ({result.duration_ms:.0f}ms) [models: {result.metrics.get('models_run', 0)}]")
    else:
        print(f"✗ FAIL: {result.error}")

    # ========================================
    # Test Time Series CV
    # ========================================
    print("\n" + "=" * 70)
    print("PHASE 5: TESTING TIME SERIES CROSS-VALIDATION")
    print("=" * 70)

    print("\nTesting time series CV...", end=" ", flush=True)
    result = run_time_series_cv(
        preem_id, preem_target, preem_predictors, preem_date
    )
    results.append(result)

    if result.status == "pass":
        print(f"✓ PASS ({result.duration_ms:.0f}ms)")
    else:
        print(f"✗ FAIL: {result.error}")

    # ========================================
    # Summary
    # ========================================
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    passed = sum(1 for r in results if r.status == "pass")
    failed = sum(1 for r in results if r.status == "fail")
    total = len(results)

    print(f"\nTotal:  {total}")
    print(f"Passed: {passed} ({100*passed/total:.0f}%)")
    print(f"Failed: {failed}")

    # Group by category
    categories = {}
    for r in results:
        if r.category not in categories:
            categories[r.category] = {"pass": 0, "fail": 0}
        categories[r.category][r.status] += 1

    print("\nBy Category:")
    for cat, counts in categories.items():
        print(f"  {cat}: {counts['pass']}/{counts['pass']+counts['fail']} passed")

    if failed > 0:
        print("\nFailed Tests:")
        for r in results:
            if r.status == "fail":
                print(f"  - {r.name}: {r.error}")

    print("\n" + "=" * 70)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(run_all_tests())
