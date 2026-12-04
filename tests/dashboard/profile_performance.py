"""
Performance profiling script for Model Health Check Dashboard.

Tests:
1. Load time profiling (initial load)
2. Interactive performance (filter changes)
3. Memory leak testing (sustained use)
4. Bottleneck identification

Benchmarks:
- Initial load: <5 seconds (target)
- Filter changes: <2 seconds (target)
- Memory: <500MB footprint (target)
- No memory leaks >100MB over 10 minutes
"""

import time
import psutil
import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class PerformanceProfiler:
    """Profile dashboard performance and memory usage."""

    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.baseline_memory = None
        self.results = {
            "load_times": {},
            "callback_times": {},
            "memory_snapshots": [],
            "bottlenecks": [],
        }

    def get_memory_usage_mb(self):
        """Get current memory usage in MB."""
        return self.process.memory_info().rss / 1024 / 1024

    def profile_data_load(self, data_path: str):
        """Profile loading dashboard data from pickle files."""
        print("\n=== PROFILING DATA LOAD ===")

        # Profile outputs.csv load
        start = time.time()
        outputs = pd.read_csv(data_path / "outputs.csv")
        load_time = time.time() - start
        self.results["load_times"]["outputs_csv"] = load_time
        print(f"✓ outputs.csv load: {load_time:.3f}s ({len(outputs)} rows)")

        # Profile stats.csv load
        start = time.time()
        stats = pd.read_csv(data_path / "stats.csv")
        load_time = time.time() - start
        self.results["load_times"]["stats_csv"] = load_time
        print(f"✓ stats.csv load: {load_time:.3f}s ({len(stats)} rows)")

        # Profile coefficients.csv load
        start = time.time()
        coefficients = pd.read_csv(data_path / "coefficients.csv")
        load_time = time.time() - start
        self.results["load_times"]["coefficients_csv"] = load_time
        print(f"✓ coefficients.csv load: {load_time:.3f}s ({len(coefficients)} rows)")

        # Profile processed_data.csv load (if exists)
        processed_path = data_path / "processed_data.csv"
        if processed_path.exists():
            start = time.time()
            processed = pd.read_csv(processed_path)
            load_time = time.time() - start
            self.results["load_times"]["processed_csv"] = load_time
            print(f"✓ processed_data.csv load: {load_time:.3f}s ({len(processed)} rows)")
        else:
            processed = pd.DataFrame()
            print("  processed_data.csv not found - skipping")

        # Profile cv_res.pkl load (if exists)
        cv_path = data_path / "cv_res.pkl"
        if cv_path.exists():
            start = time.time()
            cv_results = pd.read_pickle(cv_path)
            load_time = time.time() - start
            self.results["load_times"]["cv_pkl"] = load_time
            print(f"✓ cv_res.pkl load: {load_time:.3f}s")

        total_load_time = sum(self.results["load_times"].values())
        print(f"\nTotal data load time: {total_load_time:.3f}s")

        mem_usage = self.get_memory_usage_mb()
        self.baseline_memory = mem_usage
        print(f"Memory after data load: {mem_usage:.1f}MB")

        return outputs, stats, coefficients, processed

    def profile_data_processing(self, outputs, stats, coefficients):
        """Profile common data processing operations."""
        print("\n=== PROFILING DATA PROCESSING ===")

        # Profile create_model_unique_id (used frequently)
        from py_visualize.dash.utils.data_processing import create_model_unique_id

        start = time.time()
        outputs_with_id = create_model_unique_id(outputs)
        process_time = time.time() - start
        self.results["callback_times"]["create_model_unique_id"] = process_time
        print(f"✓ create_model_unique_id: {process_time:.3f}s")

        # Profile filter_data operation
        from py_visualize.dash.utils.data_processing import filter_data

        start = time.time()
        filtered = filter_data(outputs_with_id, split="test")
        process_time = time.time() - start
        self.results["callback_times"]["filter_data"] = process_time
        print(f"✓ filter_data (split='test'): {process_time:.3f}s ({len(filtered)} rows)")

        # Profile metric calculation
        from py_visualize.dash.utils.metrics import calculate_metric

        # Extract actuals and fitted from filtered data
        if "actuals" in filtered.columns and "fitted" in filtered.columns:
            actuals = filtered["actuals"].values
            fitted = filtered["fitted"].values

            start = time.time()
            rmse = calculate_metric(actuals, fitted, "rmse")
            process_time = time.time() - start
            self.results["callback_times"]["calculate_metric"] = process_time
            print(f"✓ calculate_metric (RMSE): {process_time:.3f}s")
        else:
            print("  Skipping metric calculation - missing actuals/fitted columns")

        # Profile aggregation
        from py_visualize.dash.utils.data_processing import aggregate_outputs_by_workflow

        start = time.time()
        agg = aggregate_outputs_by_workflow(outputs_with_id)
        process_time = time.time() - start
        self.results["callback_times"]["aggregate_outputs"] = process_time
        print(f"✓ aggregate_outputs_by_workflow: {process_time:.3f}s")

        mem_usage = self.get_memory_usage_mb()
        mem_increase = mem_usage - self.baseline_memory
        print(f"\nMemory after processing: {mem_usage:.1f}MB (+{mem_increase:.1f}MB)")

    def profile_copy_operations(self):
        """Profile overhead of .copy() operations."""
        print("\n=== PROFILING .copy() OVERHEAD ===")

        # Create test DataFrame (similar size to dashboard data)
        test_df = pd.DataFrame(
            {
                "model_id": np.random.choice(["m1", "m2", "m3"], 1000),
                "date": pd.date_range("2020-01-01", periods=1000),
                "value": np.random.randn(1000),
                "fitted": np.random.randn(1000),
            }
        )

        # Profile copy operation
        start = time.time()
        for _ in range(33):  # 33 copies as found in code
            _ = test_df.copy()
        copy_time = time.time() - start
        print(f"✓ 33 DataFrame.copy() calls: {copy_time:.3f}s")

        # Profile view operation (no copy)
        start = time.time()
        for _ in range(33):
            _ = test_df
        view_time = time.time() - start
        print(f"✓ 33 DataFrame view calls: {view_time:.3f}s")

        overhead = copy_time - view_time
        print(f"\nCopy overhead: {overhead:.3f}s ({overhead/copy_time*100:.1f}% of copy time)")

        self.results["bottlenecks"].append(
            {
                "issue": "Defensive .copy() calls",
                "count": 33,
                "overhead_ms": overhead * 1000,
                "recommendation": "Replace unnecessary copies with views or in-place operations",
            }
        )

    def profile_callback_simulation(self, outputs):
        """Simulate callback execution times."""
        print("\n=== PROFILING CALLBACK SIMULATION ===")

        from py_visualize.dash.utils.data_processing import (
            create_model_unique_id,
            filter_data,
            get_model_unique_values,
        )

        # Simulate model dropdown change
        start = time.time()
        outputs_with_id = create_model_unique_id(outputs)
        model_options = get_model_unique_values(outputs_with_id)
        callback_time = time.time() - start
        self.results["callback_times"]["model_dropdown_update"] = callback_time
        print(f"✓ Model dropdown update: {callback_time:.3f}s ({len(model_options)} models)")

        # Simulate filter change (split toggle)
        start = time.time()
        test_data = filter_data(outputs_with_id, split="test")
        train_data = filter_data(outputs_with_id, split="train")
        callback_time = time.time() - start
        self.results["callback_times"]["split_filter_toggle"] = callback_time
        print(f"✓ Split filter toggle: {callback_time:.3f}s")

        # Simulate metric calculation update
        from py_visualize.dash.utils.metrics import calculate_metric

        if "actuals" in test_data.columns and "fitted" in test_data.columns:
            actuals = test_data["actuals"].values
            fitted = test_data["fitted"].values

            start = time.time()
            metrics = []
            for metric_name in ["rmse", "mae", "mape", "rsq", "huber", "smape"]:
                try:
                    val = calculate_metric(actuals, fitted, metric_name)
                    metrics.append(val)
                except:
                    pass
            callback_time = time.time() - start
            self.results["callback_times"]["metric_calculation_6_metrics"] = callback_time
            print(f"✓ {len(metrics)} metric calculations: {callback_time:.3f}s")
        else:
            print("  Skipping metric calculations - missing actuals/fitted columns")

    def test_memory_leak(self, outputs):
        """Test for memory leaks over repeated operations."""
        print("\n=== TESTING MEMORY LEAKS ===")

        from py_visualize.dash.utils.data_processing import create_model_unique_id, filter_data

        baseline = self.get_memory_usage_mb()
        print(f"Baseline memory: {baseline:.1f}MB")

        # Simulate 50 rapid filter changes
        for i in range(50):
            outputs_with_id = create_model_unique_id(outputs)
            _ = filter_data(outputs_with_id, split="test")
            _ = filter_data(outputs_with_id, split="train")

            if i % 10 == 9:
                mem = self.get_memory_usage_mb()
                increase = mem - baseline
                self.results["memory_snapshots"].append(
                    {"iteration": i + 1, "memory_mb": mem, "increase_mb": increase}
                )
                print(f"  Iteration {i+1}: {mem:.1f}MB (+{increase:.1f}MB)")

        final_memory = self.get_memory_usage_mb()
        total_increase = final_memory - baseline

        print(f"\nFinal memory: {final_memory:.1f}MB")
        print(f"Total increase: {total_increase:.1f}MB")

        if total_increase > 100:
            self.results["bottlenecks"].append(
                {
                    "issue": "Potential memory leak",
                    "increase_mb": total_increase,
                    "recommendation": "Investigate DataFrame accumulation in callbacks",
                }
            )
            print("⚠ WARNING: Memory increased >100MB - potential leak detected")
        else:
            print("✓ No significant memory leak detected")

    def identify_code_bottlenecks(self):
        """Identify architectural bottlenecks from code analysis."""
        print("\n=== CODE BOTTLENECK ANALYSIS ===")

        # H-CS1: Monolithic callback file
        self.results["bottlenecks"].append(
            {
                "issue": "H-CS1: Monolithic callback function",
                "file": "py_visualize/dash/callbacks/model_comparison_cb.py",
                "lines": 5855,
                "recommendation": "Split into separate callback modules by functionality",
            }
        )
        print("✗ H-CS1: 5,855-line monolithic callback file")

        # H-PERF1: Defensive copies
        self.results["bottlenecks"].append(
            {
                "issue": "H-PERF1: Excessive DataFrame.copy() calls",
                "count": 89,
                "files_affected": 11,
                "recommendation": "Audit copy calls - use views where data is read-only",
            }
        )
        print("✗ H-PERF1: 89 DataFrame.copy() calls across 11 files")

        # Check for large callback registration
        print("✗ H-CS1: Single 4,496-line callback registration function")
        self.results["bottlenecks"].append(
            {
                "issue": "H-CS1: Single massive callback registration",
                "function": "register_model_comparison_callbacks",
                "lines_of_code": 4496,
                "recommendation": "Decompose into focused callback registration functions",
            }
        )

    def print_summary(self):
        """Print performance summary and recommendations."""
        print("\n" + "=" * 80)
        print("PERFORMANCE PROFILING SUMMARY")
        print("=" * 80)

        # Load times
        print("\n📊 DATA LOAD PERFORMANCE:")
        total_load = sum(self.results["load_times"].values())
        target_load = 5.0
        status = "✓ PASS" if total_load < target_load else "✗ FAIL"
        print(f"  Total load time: {total_load:.3f}s (target: <{target_load}s) {status}")

        for name, time_val in self.results["load_times"].items():
            print(f"    - {name}: {time_val:.3f}s")

        # Callback times
        print("\n⚡ CALLBACK PERFORMANCE:")
        for name, time_val in self.results["callback_times"].items():
            target = 2.0
            status = "✓" if time_val < target else "✗"
            print(f"  {status} {name}: {time_val:.3f}s")

        # Memory usage
        print("\n💾 MEMORY USAGE:")
        if self.baseline_memory:
            status = "✓ PASS" if self.baseline_memory < 500 else "✗ FAIL"
            print(f"  Baseline: {self.baseline_memory:.1f}MB (target: <500MB) {status}")

        if self.results["memory_snapshots"]:
            final_snapshot = self.results["memory_snapshots"][-1]
            leak_status = "✓ PASS" if final_snapshot["increase_mb"] < 100 else "✗ FAIL"
            print(
                f"  Memory leak test: +{final_snapshot['increase_mb']:.1f}MB (target: <100MB) {leak_status}"
            )

        # Bottlenecks
        print("\n🔍 IDENTIFIED BOTTLENECKS:")
        for i, bottleneck in enumerate(self.results["bottlenecks"], 1):
            print(f"\n  {i}. {bottleneck['issue']}")
            for key, val in bottleneck.items():
                if key != "issue":
                    print(f"     {key}: {val}")

        # Recommendations
        print("\n💡 OPTIMIZATION RECOMMENDATIONS:")
        print(
            "  1. Split model_comparison_cb.py into focused modules (5,855 lines → <500 lines each)"
        )
        print("  2. Audit 89 DataFrame.copy() calls - replace with views where possible")
        print("  3. Decompose register_model_comparison_callbacks into separate functions")
        print("  4. Consider caching frequently-accessed data (model options, unique values)")
        print("  5. Use DataFrame.query() instead of boolean indexing for large filters")
        print("  6. Profile callback chains to identify slowest interactions")


def main():
    """Run performance profiling."""
    profiler = PerformanceProfiler()

    # Find dashboard data - check multiple possible locations
    possible_paths = [
        Path("_md"),
        Path("_md/_outputs/dashboard_data"),
        Path("_md/_md/dashboard_data"),
    ]

    data_path = None
    for path in possible_paths:
        if (path / "outputs.csv").exists():
            data_path = path
            break

    if data_path is None:
        print("ERROR: Dashboard data not found")
        print(
            "Expected outputs.csv in: _md/, _md/_outputs/dashboard_data, or _md/_md/dashboard_data"
        )
        return

    print(f"Using data from: {data_path}")

    # Run profiling
    outputs, stats, coefficients, processed = profiler.profile_data_load(data_path)
    profiler.profile_data_processing(outputs, stats, coefficients)
    profiler.profile_copy_operations()
    profiler.profile_callback_simulation(outputs)
    profiler.test_memory_leak(outputs)
    profiler.identify_code_bottlenecks()

    # Print summary
    profiler.print_summary()

    # Save results
    results_file = Path("tests/dashboard/performance_profile_results.txt")
    results_file.parent.mkdir(parents=True, exist_ok=True)

    with open(results_file, "w") as f:
        f.write("Performance Profiling Results\n")
        f.write("=" * 80 + "\n\n")

        f.write("Load Times:\n")
        for name, time_val in profiler.results["load_times"].items():
            f.write(f"  {name}: {time_val:.3f}s\n")

        f.write("\nCallback Times:\n")
        for name, time_val in profiler.results["callback_times"].items():
            f.write(f"  {name}: {time_val:.3f}s\n")

        f.write("\nMemory Snapshots:\n")
        for snapshot in profiler.results["memory_snapshots"]:
            f.write(
                f"  Iteration {snapshot['iteration']}: "
                f"{snapshot['memory_mb']:.1f}MB (+{snapshot['increase_mb']:.1f}MB)\n"
            )

        f.write("\nBottlenecks:\n")
        for i, bottleneck in enumerate(profiler.results["bottlenecks"], 1):
            f.write(f"\n{i}. {bottleneck['issue']}\n")
            for key, val in bottleneck.items():
                if key != "issue":
                    f.write(f"   {key}: {val}\n")

    print(f"\n✓ Results saved to: {results_file}")


if __name__ == "__main__":
    main()
