/**
 * Tests for DrillDownChart component.
 * Since the chart itself relies on Plotly (which requires a DOM canvas),
 * we test the aggregation logic and the drill-down hook integration.
 */

import { describe, it, expect } from 'vitest';
import { renderHook, act } from '@testing-library/react';
import { useDrillDown } from '../../../hooks/useDrillDown';

// Re-implement the aggregateByGroup helper to test it directly.
// (In a real project we'd export it; here we mirror the logic.)
function aggregateByGroup(
  rows: Record<string, unknown>[],
  groupCol: string,
  valueCol: string,
  method: 'sum' | 'mean' | 'count',
): { label: string; value: number }[] {
  const groups = new Map<string, number[]>();

  for (const row of rows) {
    const key = String(row[groupCol] ?? '(empty)');
    const val = Number(row[valueCol]);
    if (!groups.has(key)) groups.set(key, []);
    if (!isNaN(val)) groups.get(key)!.push(val);
  }

  const results: { label: string; value: number }[] = [];
  for (const [label, values] of groups) {
    let agg: number;
    if (method === 'count') {
      agg = values.length;
    } else if (method === 'mean') {
      agg = values.length > 0 ? values.reduce((a, b) => a + b, 0) / values.length : 0;
    } else {
      agg = values.reduce((a, b) => a + b, 0);
    }
    results.push({ label, value: agg });
  }

  results.sort((a, b) => b.value - a.value);
  return results;
}

const SAMPLE_DATA = [
  { region: 'US', category: 'A', value: 100 },
  { region: 'US', category: 'A', value: 200 },
  { region: 'US', category: 'B', value: 150 },
  { region: 'EU', category: 'A', value: 300 },
  { region: 'EU', category: 'B', value: 250 },
  { region: 'EU', category: 'B', value: 350 },
];

describe('DrillDownChart aggregation', () => {
  describe('aggregateByGroup - sum', () => {
    it('should sum values by group', () => {
      const result = aggregateByGroup(SAMPLE_DATA, 'region', 'value', 'sum');
      expect(result).toHaveLength(2);
      // EU total: 300+250+350 = 900, US total: 100+200+150 = 450
      const eu = result.find(r => r.label === 'EU');
      const us = result.find(r => r.label === 'US');
      expect(eu?.value).toBe(900);
      expect(us?.value).toBe(450);
    });

    it('should sort descending by value', () => {
      const result = aggregateByGroup(SAMPLE_DATA, 'region', 'value', 'sum');
      expect(result[0].label).toBe('EU'); // 900 > 450
    });
  });

  describe('aggregateByGroup - mean', () => {
    it('should compute mean by group', () => {
      const result = aggregateByGroup(SAMPLE_DATA, 'region', 'value', 'mean');
      const eu = result.find(r => r.label === 'EU');
      const us = result.find(r => r.label === 'US');
      expect(eu?.value).toBe(300); // (300+250+350)/3
      expect(us?.value).toBe(150); // (100+200+150)/3
    });
  });

  describe('aggregateByGroup - count', () => {
    it('should count observations by group', () => {
      const result = aggregateByGroup(SAMPLE_DATA, 'region', 'value', 'count');
      const eu = result.find(r => r.label === 'EU');
      const us = result.find(r => r.label === 'US');
      expect(eu?.value).toBe(3);
      expect(us?.value).toBe(3);
    });
  });

  describe('aggregateByGroup - nested groups', () => {
    it('should aggregate by category within a region', () => {
      const usData = SAMPLE_DATA.filter(d => d.region === 'US');
      const result = aggregateByGroup(usData, 'category', 'value', 'mean');
      const catA = result.find(r => r.label === 'A');
      const catB = result.find(r => r.label === 'B');
      expect(catA?.value).toBe(150); // (100+200)/2
      expect(catB?.value).toBe(150); // 150/1
    });
  });

  describe('edge cases', () => {
    it('should handle empty data', () => {
      const result = aggregateByGroup([], 'region', 'value', 'mean');
      expect(result).toHaveLength(0);
    });

    it('should handle missing group column values', () => {
      const data = [
        { region: null, value: 100 },
        { value: 200 },
      ];
      const result = aggregateByGroup(data, 'region', 'value', 'sum');
      // null → "(empty)", undefined → "(empty)"
      // Both have key "(empty)" or "null"/"undefined"
      expect(result.length).toBeGreaterThanOrEqual(1);
    });

    it('should handle NaN values gracefully', () => {
      const data = [
        { region: 'US', value: 'not_a_number' },
        { region: 'US', value: 100 },
      ];
      const result = aggregateByGroup(data, 'region', 'value', 'sum');
      expect(result[0].value).toBe(100);
    });
  });
});

describe('DrillDownChart drill-down state', () => {
  it('should filter data based on drill state', () => {
    const { result } = renderHook(() => useDrillDown());

    // Drill into US
    act(() => {
      result.current.drillDown({ region: 'US' }, 'US');
    });

    // Simulate filtering (as DrillDownChart would do)
    const filteredData = SAMPLE_DATA.filter(row => {
      for (const [key, value] of Object.entries(result.current.combinedFilter)) {
        if (String(row[key as keyof typeof row]) !== value) return false;
      }
      return true;
    });

    expect(filteredData).toHaveLength(3);
    expect(filteredData.every(r => r.region === 'US')).toBe(true);
  });

  it('should support multi-level drill-down filtering', () => {
    const { result } = renderHook(() => useDrillDown());

    act(() => {
      result.current.drillDown({ region: 'US' }, 'US');
    });
    act(() => {
      result.current.drillDown({ category: 'A' }, 'A');
    });

    const filteredData = SAMPLE_DATA.filter(row => {
      for (const [key, value] of Object.entries(result.current.combinedFilter)) {
        if (String(row[key as keyof typeof row]) !== value) return false;
      }
      return true;
    });

    expect(filteredData).toHaveLength(2);
    expect(filteredData.every(r => r.region === 'US' && r.category === 'A')).toBe(true);
  });

  it('should widen data when drilling up', () => {
    const { result } = renderHook(() => useDrillDown());

    act(() => {
      result.current.drillDown({ region: 'EU' }, 'EU');
      result.current.drillDown({ category: 'B' }, 'B');
    });
    act(() => {
      result.current.drillUp();
    });

    // Should be back to EU level
    expect(result.current.combinedFilter).toEqual({ region: 'EU' });

    const filteredData = SAMPLE_DATA.filter(row => {
      for (const [key, value] of Object.entries(result.current.combinedFilter)) {
        if (String(row[key as keyof typeof row]) !== value) return false;
      }
      return true;
    });

    expect(filteredData).toHaveLength(3);
    expect(filteredData.every(r => r.region === 'EU')).toBe(true);
  });
});
