"""
Comprehensive testing for React Dashboard Backend - Passes 3-4
Time Series (arima_reg) and Boosting (boost_tree) models
"""

import pytest

# Guard: skip entire module if requests is missing or server is unreachable
pytest.importorskip("requests")

import requests
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional

# Configuration
BACKEND_URL = "http://localhost:8000"
API_PREFIX = "/api"
DATA_FILE = str(Path(__file__).parent.parent / "_md/__data/preem.csv")


def _is_backend_alive(url: str = BACKEND_URL, timeout: float = 2.0) -> bool:
    """Return True if the backend server responds within timeout."""
    try:
        requests.get(url, timeout=timeout)
        return True
    except Exception:
        return False


BACKEND_ALIVE = _is_backend_alive()

pytestmark = pytest.mark.skipif(
    not BACKEND_ALIVE,
    reason=f"Dashboard backend not reachable at {BACKEND_URL} — skipping dashboard tests",
)


class DashboardTester:
    """Test suite for dashboard backend."""

    def __init__(self, backend_url: str):
        self.backend_url = backend_url
        self.api_url = f"{backend_url}{API_PREFIX}"
        self.file_id = None

    def check_health(self) -> bool:
        """Verify backend is running."""
        try:
            response = requests.get(f"{self.backend_url}/health", timeout=5)
            if response.status_code == 200:
                print(f"✓ Backend health check passed: {response.json()}")
                return True
            else:
                print(f"✗ Backend health check failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"✗ Cannot connect to backend: {e}")
            return False

    def upload_data(self, file_path: str) -> Optional[str]:
        """Upload data file and return file_id."""
        print(f"\n{'='*60}")
        print(f"UPLOADING DATA: {file_path}")
        print(f"{'='*60}")

        try:
            with open(file_path, "rb") as f:
                files = {"file": (Path(file_path).name, f, "text/csv")}
                response = requests.post(f"{self.api_url}/data/upload", files=files, timeout=30)

            if response.status_code == 200:
                data = response.json()
                file_id = data["file_id"]
                print(f"✓ Upload successful")
                print(f"  File ID: {file_id}")
                print(f"  Rows: {data['rows']}")
                print(f"  Columns: {len(data['columns'])}")
                print(f"  Column names: {[c['name'] for c in data['columns']]}")
                return file_id
            else:
                print(f"✗ Upload failed: {response.status_code}")
                print(f"  Response: {response.text}")
                return None

        except Exception as e:
            print(f"✗ Upload error: {e}")
            return None

    def create_workflow_config(
        self,
        file_id: str,
        model_type: str,
        engine: str,
        model_params: Dict[str, Any],
        recipe_steps: list,
        outcome: str = "target",
        date_col: str = "date",
    ) -> Dict[str, Any]:
        """Create a full workflow configuration."""

        # Get the data to determine predictors
        response = requests.get(f"{self.api_url}/data/{file_id}/columns")
        if response.status_code == 200:
            columns = response.json()
            all_columns = [c["name"] for c in columns]
            # Exclude outcome and date from predictors
            predictors = [c for c in all_columns if c not in [outcome, date_col]]
        else:
            # Fallback to empty list if columns endpoint fails
            print(f"  Warning: Could not fetch columns, using empty predictor list")
            print(f"  Response: {response.status_code} - {response.text[:200]}")
            predictors = []

        config = {
            "data_file_id": file_id,
            "column_roles": {
                "outcome": outcome,
                "target": outcome,
                "date": date_col,
                "predictors": predictors,
            },
            "split_config": {"type": "initial_time_split", "prop": 0.8},
            "recipes": [
                {"name": f"{model_type}_recipe", "formula": "target ~ .", "steps": recipe_steps}
            ],
            "models": [
                {
                    "name": f"{model_type}_{engine}",
                    "model_type": model_type,
                    "engine": engine,
                    "params": model_params,
                }
            ],
            "workflow_set": {"mode": "individual", "fit_mode": "standard"},
            "tuning": {"method": "fit_resamples", "grid_levels": 5, "max_iterations": 50},
            "cv": {
                "type": "time_series_cv",
                "initial": 30,
                "assess": 10,
                "skip": 0,
                "slices": 3,
                "cumulative": False,
            },
            "metrics": {"primary": "rmse", "all": ["rmse", "mae", "r_squared"]},
            "execution": {
                "n_jobs": 1,
                "save_intermediate": False,
                "generate_shap": False,
                "conformal_intervals": False,
            },
        }

        return config

    def run_workflow(self, config: Dict[str, Any], test_name: str) -> Optional[str]:
        """Execute workflow and return job_id."""
        print(f"\n{'='*60}")
        print(f"RUNNING WORKFLOW: {test_name}")
        print(f"{'='*60}")
        print(f"Model: {config['models'][0]['model_type']} ({config['models'][0]['engine']})")
        print(f"Recipe steps: {len(config['recipes'][0]['steps'])}")

        try:
            # Validate workflow first
            print("\nValidating workflow...")
            response = requests.post(f"{self.api_url}/workflow/validate", json=config, timeout=30)

            if response.status_code == 200:
                validation = response.json()
                if validation["valid"]:
                    print("✓ Validation passed")
                else:
                    print(f"✗ Validation failed:")
                    for error in validation["errors"]:
                        print(f"  - {error}")
                    return None

                if validation["warnings"]:
                    print("⚠ Warnings:")
                    for warning in validation["warnings"]:
                        print(f"  - {warning}")
            else:
                print(f"✗ Validation request failed: {response.status_code}")
                print(f"  Response: {response.text}")
                return None

            # Execute workflow
            print("\nExecuting workflow...")
            response = requests.post(f"{self.api_url}/workflow/run", json=config, timeout=30)

            if response.status_code == 200:
                data = response.json()
                job_id = data["job_id"]
                print(f"✓ Workflow started")
                print(f"  Job ID: {job_id}")
                return job_id
            else:
                print(f"✗ Execution failed: {response.status_code}")
                print(f"  Response: {response.text}")
                return None

        except Exception as e:
            print(f"✗ Workflow error: {e}")
            return None

    def wait_for_completion(self, job_id: str, timeout: int = 300) -> Optional[Dict[str, Any]]:
        """Wait for job completion and return status."""
        print(f"\nWaiting for job completion (timeout: {timeout}s)...")

        start_time = time.time()
        last_progress = -1

        while time.time() - start_time < timeout:
            try:
                response = requests.get(f"{self.api_url}/workflow/status/{job_id}", timeout=10)

                if response.status_code == 200:
                    status = response.json()

                    # Show progress updates
                    if status["progress"] != last_progress:
                        print(f"  Progress: {status['progress']:.1f}% - {status['status']}")
                        last_progress = status["progress"]

                    if status["status"] == "completed":
                        print(f"✓ Job completed in {time.time() - start_time:.1f}s")
                        return status
                    elif status["status"] == "failed":
                        print(f"✗ Job failed: {status.get('error', 'Unknown error')}")
                        return status
                    elif status["status"] == "cancelled":
                        print(f"✗ Job cancelled")
                        return status

                    time.sleep(2)
                else:
                    print(f"✗ Status check failed: {response.status_code}")
                    return None

            except Exception as e:
                print(f"✗ Error checking status: {e}")
                return None

        print(f"✗ Timeout after {timeout}s")
        return None

    def get_results(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve workflow results."""
        print(f"\n{'='*60}")
        print(f"RETRIEVING RESULTS")
        print(f"{'='*60}")

        try:
            response = requests.get(f"{self.api_url}/results/{job_id}", timeout=30)

            if response.status_code == 200:
                results = response.json()
                print(f"✓ Results retrieved successfully")

                # Print summary
                print(f"\nResults Summary:")
                print(f"  Outputs: {len(results.get('outputs', []))} rows")
                print(f"  Coefficients: {len(results.get('coefficients', []))} rows")
                print(f"  Stats: {len(results.get('stats', []))} rows")
                print(f"  Model Stats: {len(results.get('model_stats', []))} rows")

                return results
            else:
                print(f"✗ Failed to retrieve results: {response.status_code}")
                print(f"  Response: {response.text}")
                return None

        except Exception as e:
            print(f"✗ Error retrieving results: {e}")
            return None

    def verify_time_series_outputs(self, results: Dict[str, Any]) -> bool:
        """Verify time series specific outputs for arima_reg."""
        print(f"\n{'='*60}")
        print(f"VERIFYING TIME SERIES OUTPUTS")
        print(f"{'='*60}")

        success = True

        # Check outputs
        outputs = results.get("outputs", [])
        if outputs:
            first_output = outputs[0]
            print(f"\n✓ Outputs structure:")
            print(f"  Columns: {list(first_output.keys())}")

            # Check for forecast column
            if "forecast" in first_output:
                print(f"  ✓ Forecast column present")
            else:
                print(f"  ✗ Missing forecast column")
                success = False

            # Check for fitted values
            if "fitted" in first_output:
                print(f"  ✓ Fitted values present")
            else:
                print(f"  ⚠ Missing fitted values (may be expected)")
        else:
            print(f"✗ No outputs found")
            success = False

        # Check coefficients
        coefficients = results.get("coefficients", [])
        if coefficients:
            print(f"\n✓ Coefficients structure:")
            print(f"  Number of coefficients: {len(coefficients)}")
            first_coef = coefficients[0]
            print(f"  Columns: {list(first_coef.keys())}")

            # Check for AR/MA parameters
            coef_names = [c.get("term", "") for c in coefficients]
            has_ar = any("ar" in str(name).lower() for name in coef_names)
            has_ma = any("ma" in str(name).lower() for name in coef_names)

            if has_ar or has_ma:
                print(f"  ✓ AR/MA coefficients present")
            else:
                print(f"  ⚠ No AR/MA coefficients found (may use different naming)")
        else:
            print(f"✗ No coefficients found")
            success = False

        # Check model stats
        stats = results.get("model_stats", [])
        if stats:
            first_stat = stats[0]
            print(f"\n✓ Model stats structure:")
            print(f"  Columns: {list(first_stat.keys())}")

            # Check for AIC/BIC
            if "aic" in first_stat or "AIC" in first_stat:
                print(f"  ✓ AIC present: {first_stat.get('aic', first_stat.get('AIC', 'N/A'))}")
            else:
                print(f"  ⚠ AIC not found (may be in different format)")

            if "bic" in first_stat or "BIC" in first_stat:
                print(f"  ✓ BIC present: {first_stat.get('bic', first_stat.get('BIC', 'N/A'))}")
            else:
                print(f"  ⚠ BIC not found (may be in different format)")
        else:
            print(f"✗ No model stats found")
            success = False

        return success

    def verify_boosting_outputs(self, results: Dict[str, Any]) -> bool:
        """Verify boosting specific outputs for boost_tree."""
        print(f"\n{'='*60}")
        print(f"VERIFYING BOOSTING OUTPUTS")
        print(f"{'='*60}")

        success = True

        # Check outputs
        outputs = results.get("outputs", [])
        if outputs:
            first_output = outputs[0]
            print(f"\n✓ Outputs structure:")
            print(f"  Columns: {list(first_output.keys())}")

            # Check for predictions
            if "prediction" in first_output or "fitted" in first_output:
                print(f"  ✓ Predictions present")
            else:
                print(f"  ✗ Missing predictions")
                success = False
        else:
            print(f"✗ No outputs found")
            success = False

        # Check coefficients (feature importance)
        coefficients = results.get("coefficients", [])
        if coefficients:
            print(f"\n✓ Feature importance structure:")
            print(f"  Number of features: {len(coefficients)}")
            first_coef = coefficients[0]
            print(f"  Columns: {list(first_coef.keys())}")

            # Check for importance values
            if "importance" in first_coef or "estimate" in first_coef:
                print(f"  ✓ Importance values present")
                # Show top 5 features
                sorted_coefs = sorted(
                    coefficients,
                    key=lambda x: abs(x.get("importance", x.get("estimate", 0))),
                    reverse=True,
                )[:5]
                print(f"  Top 5 features:")
                for coef in sorted_coefs:
                    term = coef.get("term", "unknown")
                    importance = coef.get("importance", coef.get("estimate", 0))
                    print(f"    - {term}: {importance}")
            else:
                print(f"  ⚠ No importance values found")
        else:
            print(f"✗ No coefficients/feature importance found")
            success = False

        # Check model stats
        stats = results.get("model_stats", [])
        if stats:
            first_stat = stats[0]
            print(f"\n✓ Model stats structure:")
            print(f"  Columns: {list(first_stat.keys())}")

            # Check for standard metrics
            metrics_found = []
            for metric in ["rmse", "mae", "r_squared", "RMSE", "MAE", "R²"]:
                if metric in first_stat:
                    value = first_stat[metric]
                    print(f"  ✓ {metric}: {value}")
                    metrics_found.append(metric)

            if len(metrics_found) >= 2:
                print(f"  ✓ Multiple metrics present")
            else:
                print(f"  ⚠ Limited metrics found")
        else:
            print(f"✗ No model stats found")
            success = False

        return success

    def run_pass_3(self):
        """Execute Pass 3: Time Series Model (arima_reg)."""
        print(f"\n{'#'*60}")
        print(f"# PASS 3: TIME SERIES MODEL (arima_reg)")
        print(f"{'#'*60}")

        if not self.file_id:
            print("✗ No file uploaded. Upload data first.")
            return False

        # Create workflow config
        config = self.create_workflow_config(
            file_id=self.file_id,
            model_type="arima_reg",
            engine="statsmodels",
            model_params={},
            recipe_steps=[
                {
                    "type": "step_lag",
                    "columns": {"type": "specific", "columns": ["target"]},
                    "params": {"lag": [1, 2, 3]},
                },
                {"type": "step_naomit", "columns": {"type": "all_numeric"}, "params": {}},
            ],
        )

        # Run workflow
        job_id = self.run_workflow(config, "ARIMA Time Series")
        if not job_id:
            return False

        # Wait for completion
        status = self.wait_for_completion(job_id, timeout=300)
        if not status or status["status"] != "completed":
            return False

        # Get results
        results = self.get_results(job_id)
        if not results:
            return False

        # Verify time series specific outputs
        return self.verify_time_series_outputs(results)

    def run_pass_4(self):
        """Execute Pass 4: Boosting Model (boost_tree)."""
        print(f"\n{'#'*60}")
        print(f"# PASS 4: BOOSTING MODEL (boost_tree)")
        print(f"{'#'*60}")

        if not self.file_id:
            print("✗ No file uploaded. Upload data first.")
            return False

        # Create workflow config
        config = self.create_workflow_config(
            file_id=self.file_id,
            model_type="boost_tree",
            engine="xgboost",
            model_params={"trees": 100, "tree_depth": 6, "learn_rate": 0.1},
            recipe_steps=[
                {"type": "step_normalize", "columns": {"type": "all_numeric"}, "params": {}}
            ],
        )

        # Run workflow
        job_id = self.run_workflow(config, "XGBoost Gradient Boosting")
        if not job_id:
            return False

        # Wait for completion
        status = self.wait_for_completion(job_id, timeout=300)
        if not status or status["status"] != "completed":
            return False

        # Get results
        results = self.get_results(job_id)
        if not results:
            return False

        # Verify boosting specific outputs
        return self.verify_boosting_outputs(results)


def main():
    """Run comprehensive tests."""
    print(f"{'='*60}")
    print(f"DASHBOARD BACKEND COMPREHENSIVE TESTING")
    print(f"Passes 3-4: Time Series & Boosting Models")
    print(f"{'='*60}")

    tester = DashboardTester(BACKEND_URL)

    # Check backend health
    if not tester.check_health():
        print("\n✗ Backend not available. Please start the backend server.")
        return

    # Upload data
    file_id = tester.upload_data(DATA_FILE)
    if not file_id:
        print("\n✗ Data upload failed. Cannot proceed with tests.")
        return

    tester.file_id = file_id

    # Run Pass 3: Time Series
    pass3_success = tester.run_pass_3()

    # Run Pass 4: Boosting
    pass4_success = tester.run_pass_4()

    # Final summary
    print(f"\n{'='*60}")
    print(f"FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"Pass 3 (arima_reg): {'✓ PASSED' if pass3_success else '✗ FAILED'}")
    print(f"Pass 4 (boost_tree): {'✓ PASSED' if pass4_success else '✗ FAILED'}")
    print(
        f"\nOverall: {'✓ ALL TESTS PASSED' if (pass3_success and pass4_success) else '✗ SOME TESTS FAILED'}"
    )


if __name__ == "__main__":
    main()
