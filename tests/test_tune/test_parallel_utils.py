"""
Tests for parallel processing utilities.

Tests validation, CPU detection, and Windows compatibility functions.
"""

import pytest
import warnings
import os
from unittest.mock import patch

from py_tune.parallel_utils import (
    get_cpu_count,
    validate_n_jobs,
    get_joblib_backend,
    check_windows_compatibility,
    format_parallel_info,
)
import py_workflows.parallel_utils as wf_parallel_utils
from py_workflows.parallel_utils import (
    cap_workers_for_large_groups,
    OOM_GROUP_THRESHOLD,
    MAX_WORKERS_LARGE_GROUPS,
)


class TestGetCpuCount:
    """Test CPU count detection."""

    def test_returns_positive_integer(self):
        """CPU count should be positive integer."""
        count = get_cpu_count()
        assert isinstance(count, int)
        assert count >= 1

    def test_fallback_on_error(self):
        """Should return 1 if detection fails."""
        with patch("os.cpu_count", return_value=None):
            count = get_cpu_count()
            assert count == 1


class TestValidateNJobs:
    """Test n_jobs validation and warnings."""

    def test_none_returns_1(self):
        """n_jobs=None should return 1 (sequential)."""
        result = validate_n_jobs(None, task_count=10)
        assert result == 1

    def test_1_returns_1(self):
        """n_jobs=1 should return 1 (sequential)."""
        result = validate_n_jobs(1, task_count=10)
        assert result == 1

    def test_positive_integer_returned(self):
        """Positive n_jobs should be returned as-is."""
        result = validate_n_jobs(4, task_count=10)
        assert result == 4

    def test_minus_1_resolves_to_all_cores(self):
        """n_jobs=-1 should resolve to all CPU cores."""
        cpu_count = get_cpu_count()
        result = validate_n_jobs(-1, task_count=10)
        assert result == cpu_count

    def test_minus_2_resolves_correctly(self):
        """n_jobs=-2 should resolve to all cores - 1."""
        cpu_count = get_cpu_count()
        expected = max(1, cpu_count - 1)
        result = validate_n_jobs(-2, task_count=10)
        assert result == expected

    def test_warns_when_n_jobs_exceeds_cpu_count(self):
        """Should warn when n_jobs > available CPU cores."""
        cpu_count = get_cpu_count()
        excessive_jobs = cpu_count + 2

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            validate_n_jobs(excessive_jobs, task_count=10)
            matched = [
                x
                for x in w
                if issubclass(x.category, UserWarning)
                and "requested but only" in str(x.message)
                and "available" in str(x.message)
            ]
            assert (
                len(matched) >= 1
            ), f"Expected warning about exceeding CPU count, got {[str(x.message) for x in w]}"

    @pytest.mark.parametrize("cpu_count", [2, 4, 16])
    def test_limits_n_jobs_to_task_count(self, cpu_count):
        """Workers are capped at task_count whatever the machine's core count.

        CPU count is pinned so the assertion holds on 2-core CI runners (the old
        form fell back to ``validate_n_jobs(cpu_count, 3)``, which is ``cpu_count``
        rather than 3 when cpu_count < 3).
        """
        with patch.object(wf_parallel_utils, "get_cpu_count", return_value=cpu_count):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # n_jobs=10 > cores
                result = validate_n_jobs(10, task_count=3)
        assert result == 3

    def test_minus_1_resolves_to_cpu_count(self):
        """n_jobs=-1 should resolve to CPU count."""
        cpu_count = get_cpu_count()
        result = validate_n_jobs(-1, task_count=100)
        assert result == cpu_count

    def test_no_warning_for_reasonable_values(self):
        """Should not warn for reasonable n_jobs values."""
        cpu_count = get_cpu_count()
        reasonable_jobs = min(2, cpu_count)

        with warnings.catch_warnings():
            warnings.simplefilter("error")  # Turn warnings into errors
            try:
                validate_n_jobs(reasonable_jobs, task_count=10)
            except UserWarning:
                pytest.fail("Unexpected warning for reasonable n_jobs value")

    def test_verbose_output(self, capsys):
        """Should print note when workers limited by task count."""
        # Verbose output only shows when n_jobs > task_count
        cpu_count = get_cpu_count()
        validate_n_jobs(cpu_count, task_count=2, verbose=True)
        captured = capsys.readouterr()
        assert (
            "Note: Using" in captured.out or captured.out == ""
        )  # May or may not print depending on cpu_count


class TestGetJoblibBackend:
    """Test joblib backend selection."""

    def test_returns_loky(self):
        """Should return 'loky' backend for all platforms."""
        backend = get_joblib_backend()
        assert backend == "loky"


class TestCheckWindowsCompatibility:
    """Test Windows compatibility checking."""

    def test_returns_true(self):
        """Should always return True with loky backend."""
        result = check_windows_compatibility()
        assert result is True

    def test_verbose_param_accepted(self):
        """Should accept verbose parameter (no-op for loky backend)."""
        # With loky, Windows compatibility is always True, verbose is a no-op
        result = check_windows_compatibility(verbose=True)
        assert result is True

    def test_no_output_when_not_verbose(self, capsys):
        """Should not print when verbose=False."""
        check_windows_compatibility(verbose=False)
        captured = capsys.readouterr()
        assert captured.out == ""


class TestFormatParallelInfo:
    """Test parallel execution info formatting."""

    def test_sequential_format(self):
        """Should format sequential execution info."""
        info = format_parallel_info(1, 10, "CV folds")
        assert info == "Processing 10 CV folds (sequential)"

    @pytest.mark.parametrize("cpu_count,n_jobs", [(3, 2), (4, 2), (8, 7)])
    def test_parallel_format_fewer_cores_than_available(self, cpu_count, n_jobs):
        """Should format parallel execution with cores used/total."""
        with patch.object(wf_parallel_utils, "get_cpu_count", return_value=cpu_count):
            info = format_parallel_info(n_jobs, 10, "workflows")
        assert "Processing 10 workflows using" in info
        assert f"{n_jobs}/{cpu_count} cores" in info
        assert "(loky)" in info

    def test_parallel_format_all_cores(self):
        """Should format parallel execution when using all cores."""
        cpu_count = get_cpu_count()

        info = format_parallel_info(cpu_count, 10, "grid fits")
        assert "Processing 10 grid fits using" in info
        assert f"{cpu_count} cores" in info
        assert "(loky)" in info

    def test_parallel_format_more_cores_than_available(self):
        """Should format parallel execution even when n_jobs > cpu_count."""
        cpu_count = get_cpu_count()
        excessive_jobs = cpu_count + 2

        info = format_parallel_info(excessive_jobs, 10, "tasks")
        assert "Processing 10 tasks using" in info
        assert f"{excessive_jobs} cores" in info
        assert "(loky)" in info


class TestValidateNJobsIntegration:
    """Integration tests for validate_n_jobs with various scenarios."""

    def test_typical_grid_search_scenario(self):
        """Test typical grid search: 25 configs × 5 folds = 125 tasks."""
        cpu_count = get_cpu_count()
        # User wants to use all cores
        effective = validate_n_jobs(-1, task_count=125)
        assert effective == cpu_count

    def test_small_task_count_scenario(self):
        """Test scenario where task count < n_jobs."""
        # Only 3 CV folds, but user requests 8 cores
        # Implementation limits effective workers to task count
        cpu_count = get_cpu_count()
        if cpu_count >= 8:
            effective = validate_n_jobs(8, task_count=3)
            assert effective == 3  # Limited to task count
        else:
            # On machines with fewer cores, may warn about oversubscription
            effective = validate_n_jobs(4, task_count=3)
            assert effective == 3  # Limited to task count

    def test_sequential_default_scenario(self):
        """Test default sequential behavior."""
        effective = validate_n_jobs(None, task_count=100)
        assert effective == 1

    def test_explicit_sequential_scenario(self):
        """Test explicit sequential request."""
        effective = validate_n_jobs(1, task_count=100)
        assert effective == 1


class TestLargeGroupOOMGuard:
    """Test the OOM guard that caps workers at large group counts (I4)."""

    # ---- cap_workers_for_large_groups (direct) ----

    def test_cap_engages_at_threshold(self):
        """Cap activates when group_count >= OOM_GROUP_THRESHOLD."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = cap_workers_for_large_groups(8, group_count=OOM_GROUP_THRESHOLD)
        assert result == MAX_WORKERS_LARGE_GROUPS

    def test_cap_engages_above_threshold(self):
        """Cap activates above the threshold too (e.g. 150 groups)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = cap_workers_for_large_groups(16, group_count=150)
        assert result == MAX_WORKERS_LARGE_GROUPS

    def test_cap_does_not_engage_below_threshold(self):
        """No cap when group_count < OOM_GROUP_THRESHOLD."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # any warning would fail the test
            result = cap_workers_for_large_groups(8, group_count=OOM_GROUP_THRESHOLD - 1)
        assert result == 8

    def test_cap_reduces_workers_to_max(self):
        """With 8 workers and group_count at threshold, cap to MAX_WORKERS_LARGE_GROUPS."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = cap_workers_for_large_groups(8, group_count=200)
        assert result == MAX_WORKERS_LARGE_GROUPS
        assert result < 8

    def test_warns_when_cap_engages(self):
        """A UserWarning is emitted when the cap reduces the worker count."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            cap_workers_for_large_groups(8, group_count=130)
            matched = [
                x
                for x in w
                if issubclass(x.category, UserWarning)
                and "OOM" in str(x.message)
                and "130 groups" in str(x.message)
            ]
            assert len(matched) >= 1, f"Expected OOM cap warning, got {[str(x.message) for x in w]}"

    def test_cap_respects_explicit_lower_worker_count(self):
        """If caller already resolved 2 workers, cap does not raise it to 4."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # 2 < MAX so no cap, no warning
            result = cap_workers_for_large_groups(2, group_count=200)
        assert result == 2

    def test_cap_with_sequential_unchanged(self):
        """If workers == 1 (sequential), cap never overrides it (stays 1)."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # sequential => no warning
            result = cap_workers_for_large_groups(1, group_count=500)
        assert result == 1

    # ---- validate_n_jobs integration ----

    def test_validate_no_cap_with_none_group_count(self):
        """Backward compatibility: group_count=None leaves behaviour unchanged."""
        cpu_count = get_cpu_count()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = validate_n_jobs(-1, task_count=500, group_count=None)
        # Without group_count the worker count is the full cpu_count (not capped)
        assert result == cpu_count

    def test_validate_cap_engages_for_large_group_count(self):
        """validate_n_jobs caps workers when group_count is large."""
        with patch.object(wf_parallel_utils, "get_cpu_count", return_value=8):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = validate_n_jobs(-1, task_count=150, group_count=150)
        assert result == MAX_WORKERS_LARGE_GROUPS

    def test_validate_no_cap_for_small_group_count(self):
        """No behaviour change for small group counts (acceptance criterion)."""
        with patch.object(wf_parallel_utils, "get_cpu_count", return_value=8):
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # no cap warning allowed
                result = validate_n_jobs(-1, task_count=50, group_count=50)
        assert result == 8  # full cpu_count, uncapped

    def test_validate_cap_warns_for_large_group_count(self):
        """validate_n_jobs emits the OOM warning when capping engages."""
        with patch.object(wf_parallel_utils, "get_cpu_count", return_value=8):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                validate_n_jobs(-1, task_count=140, group_count=140)
                matched = [
                    x for x in w if issubclass(x.category, UserWarning) and "OOM" in str(x.message)
                ]
                assert (
                    len(matched) >= 1
                ), f"Expected OOM cap warning, got {[str(x.message) for x in w]}"

    def test_validate_sequential_unchanged_with_large_group_count(self):
        """n_jobs=1 stays sequential even with a huge group_count."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = validate_n_jobs(1, task_count=500, group_count=500)
        assert result == 1

    def test_validate_respects_explicit_small_n_jobs(self):
        """Explicit n_jobs=2 caps to 2 (below MAX), not raised to 4."""
        with patch.object(wf_parallel_utils, "get_cpu_count", return_value=8):
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # 2 < MAX => no cap warning
                result = validate_n_jobs(2, task_count=200, group_count=200)
        assert result == 2

    def test_constants_have_expected_defaults(self):
        """Document the heuristic defaults so a change is intentional."""
        assert OOM_GROUP_THRESHOLD == 120
        assert MAX_WORKERS_LARGE_GROUPS == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
