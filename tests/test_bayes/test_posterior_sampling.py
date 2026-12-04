"""Tests for posterior_sample_indices utility (unbiased subsampling)."""

import numpy as np
import pytest

from py_bayes.utils import posterior_sample_indices


class TestPosteriorSampleIndices:
    """Tests for the posterior_sample_indices helper."""

    def test_returns_correct_count(self):
        """Returned index array has exactly n_samples elements."""
        idx = posterior_sample_indices(4000, 1000)
        assert len(idx) == 1000

    def test_indices_unique(self):
        """All indices are unique (sampling without replacement)."""
        idx = posterior_sample_indices(4000, 500)
        assert len(set(idx)) == len(idx)

    def test_indices_within_range(self):
        """All indices are valid positions in the source array."""
        total = 2000
        idx = posterior_sample_indices(total, 500)
        assert idx.min() >= 0
        assert idx.max() < total

    def test_indices_sorted(self):
        """Indices are sorted to preserve temporal order."""
        idx = posterior_sample_indices(4000, 1000)
        assert np.all(np.diff(idx) > 0)

    def test_no_subsampling_needed(self):
        """Returns None when n_samples >= total_samples."""
        assert posterior_sample_indices(1000, 1000) is None
        assert posterior_sample_indices(500, 1000) is None

    def test_deterministic_with_same_seed(self):
        """Same seed produces identical indices."""
        idx1 = posterior_sample_indices(4000, 500, seed=42)
        idx2 = posterior_sample_indices(4000, 500, seed=42)
        np.testing.assert_array_equal(idx1, idx2)

    def test_different_seeds_differ(self):
        """Different seeds produce different indices."""
        idx1 = posterior_sample_indices(4000, 500, seed=0)
        idx2 = posterior_sample_indices(4000, 500, seed=99)
        assert not np.array_equal(idx1, idx2)

    def test_coverage_across_chains(self):
        """Verify indices span the full array, not just the first chain.

        With 4 chains x 1000 draws (total=4000), drawing 1000 samples
        should have representation from all quarters (chains) of the
        flattened array. A biased [:1000] slice would only hit Q1.
        """
        idx = posterior_sample_indices(4000, 1000, seed=0)
        q1 = np.sum(idx < 1000)
        q2 = np.sum((idx >= 1000) & (idx < 2000))
        q3 = np.sum((idx >= 2000) & (idx < 3000))
        q4 = np.sum(idx >= 3000)

        # Each quarter should have roughly 250 samples; at minimum > 100
        assert q1 > 100, f"Q1 only has {q1} samples — possible early-chain bias"
        assert q2 > 100, f"Q2 only has {q2} samples"
        assert q3 > 100, f"Q3 only has {q3} samples"
        assert q4 > 100, f"Q4 only has {q4} samples"

    def test_single_sample(self):
        """Edge case: requesting a single sample."""
        idx = posterior_sample_indices(4000, 1)
        assert len(idx) == 1
        assert 0 <= idx[0] < 4000
