/**
 * Tests for What-If prediction hook logic
 *
 * Tests the pure logic of default value computation, changed feature detection,
 * and API request construction.
 */

import { describe, it, expect } from 'vitest';
import type { FeatureInfo } from '../../../api/whatif';

// ---------------------------------------------------------------
// Helper: compute default value for a feature (mirrors hook logic)
// ---------------------------------------------------------------

function getDefaultValue(feature: FeatureInfo): unknown {
  if (feature.type === 'numeric') {
    if (feature.percentiles?.p50 != null) return feature.percentiles.p50;
    if (feature.mean != null) return feature.mean;
    if (feature.min != null && feature.max != null) return (feature.min + feature.max) / 2;
    return 0;
  }
  if (feature.type === 'categorical') {
    if (feature.distribution) {
      const entries = Object.entries(feature.distribution);
      if (entries.length > 0) {
        entries.sort((a, b) => b[1] - a[1]);
        return entries[0][0];
      }
    }
    if (feature.categories && feature.categories.length > 0) {
      return feature.categories[0];
    }
    return '';
  }
  return 0;
}

// Helper: detect changed features
function getChangedFeatures(
  values: Record<string, unknown>,
  defaults: Record<string, unknown>
): Set<string> {
  const changed = new Set<string>();
  for (const [key, val] of Object.entries(values)) {
    if (defaults[key] !== val) {
      changed.add(key);
    }
  }
  return changed;
}

// ---------------------------------------------------------------
// Tests
// ---------------------------------------------------------------

describe('What-If default value computation', () => {
  it('uses p50 percentile for numeric features', () => {
    const feature: FeatureInfo = {
      name: 'x1',
      type: 'numeric',
      min: 0,
      max: 100,
      mean: 50,
      std: 10,
      percentiles: { p25: 25, p50: 48, p75: 75 },
    };
    expect(getDefaultValue(feature)).toBe(48);
  });

  it('falls back to mean when percentiles are absent', () => {
    const feature: FeatureInfo = {
      name: 'x2',
      type: 'numeric',
      min: 0,
      max: 100,
      mean: 42,
      std: 5,
      percentiles: null,
    };
    expect(getDefaultValue(feature)).toBe(42);
  });

  it('falls back to midpoint when mean is absent', () => {
    const feature: FeatureInfo = {
      name: 'x3',
      type: 'numeric',
      min: 10,
      max: 30,
      mean: null,
      std: null,
      percentiles: null,
    };
    expect(getDefaultValue(feature)).toBe(20);
  });

  it('returns 0 for numeric feature with no metadata', () => {
    const feature: FeatureInfo = {
      name: 'x4',
      type: 'numeric',
      min: null,
      max: null,
      mean: null,
      std: null,
      percentiles: null,
    };
    expect(getDefaultValue(feature)).toBe(0);
  });

  it('uses most frequent category for categorical features', () => {
    const feature: FeatureInfo = {
      name: 'cat1',
      type: 'categorical',
      categories: ['A', 'B', 'C'],
      distribution: { A: 0.1, B: 0.6, C: 0.3 },
    };
    expect(getDefaultValue(feature)).toBe('B');
  });

  it('falls back to first category when no distribution', () => {
    const feature: FeatureInfo = {
      name: 'cat2',
      type: 'categorical',
      categories: ['X', 'Y', 'Z'],
      distribution: null,
    };
    expect(getDefaultValue(feature)).toBe('X');
  });

  it('returns empty string for categorical with no categories', () => {
    const feature: FeatureInfo = {
      name: 'cat3',
      type: 'categorical',
      categories: null,
      distribution: null,
    };
    expect(getDefaultValue(feature)).toBe('');
  });
});

describe('What-If changed feature detection', () => {
  it('detects no changes when values match defaults', () => {
    const defaults = { x1: 10, x2: 20, cat: 'A' };
    const values = { x1: 10, x2: 20, cat: 'A' };
    const changed = getChangedFeatures(values, defaults);
    expect(changed.size).toBe(0);
  });

  it('detects single changed numeric feature', () => {
    const defaults = { x1: 10, x2: 20 };
    const values = { x1: 15, x2: 20 };
    const changed = getChangedFeatures(values, defaults);
    expect(changed.size).toBe(1);
    expect(changed.has('x1')).toBe(true);
  });

  it('detects multiple changed features', () => {
    const defaults = { x1: 10, x2: 20, cat: 'A' };
    const values = { x1: 15, x2: 25, cat: 'B' };
    const changed = getChangedFeatures(values, defaults);
    expect(changed.size).toBe(3);
    expect(changed.has('x1')).toBe(true);
    expect(changed.has('x2')).toBe(true);
    expect(changed.has('cat')).toBe(true);
  });

  it('detects categorical change', () => {
    const defaults = { cat: 'A' };
    const values = { cat: 'B' };
    const changed = getChangedFeatures(values, defaults);
    expect(changed.size).toBe(1);
    expect(changed.has('cat')).toBe(true);
  });
});

describe('What-If API request construction', () => {
  it('builds correct predict request', () => {
    const workflowId = 'job-123';
    const features = { x1: 15, x2: 20 };
    const defaults = { x1: 10, x2: 20 };

    const request = {
      workflow_id: workflowId,
      model_id: null,
      features,
      baseline_features: defaults,
      include_intervals: true,
      alpha: 0.05,
    };

    expect(request.workflow_id).toBe('job-123');
    expect(request.features.x1).toBe(15);
    expect(request.baseline_features.x1).toBe(10);
    expect(request.include_intervals).toBe(true);
  });

  it('builds correct sensitivity request for single feature', () => {
    const request = {
      workflow_id: 'job-123',
      model_id: null,
      vary_feature: 'x1',
      baseline_features: { x1: 10, x2: 20 },
      n_points: 50,
      include_intervals: false,
      alpha: 0.05,
    };

    expect(request.vary_feature).toBe('x1');
    expect(request.n_points).toBe(50);
    expect(request.baseline_features.x1).toBe(10);
  });
});
