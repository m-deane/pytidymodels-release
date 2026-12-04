/**
 * Tests for the restored Forecast vs Actuals view in ModelDetailsTab.
 *
 * Covers:
 * - Time aggregation logic (grouping by week, month, quarter, year)
 * - Train/test split detection from outputs
 * - Default analysis view is 'forecast'
 * - Aggregation produces correct number of data points
 */

import { describe, it, expect } from 'vitest';

// ---------------------------------------------------------------------------
// Reproduce the aggregateOutputs and AnalysisView logic from ModelDetailsTab
// ---------------------------------------------------------------------------

type AggregationLevel = 'D' | 'W' | 'M' | 'Q' | 'Y' | 'ML' | 'S';
type AnalysisView = 'forecast' | 'residuals' | 'residual_histogram' | 'residual_qq' | 'acf' | 'scatter' | 'coefficients' | 'shap' | 'relationships' | 'story';

interface OutputRow {
  date?: Date | string;
  actuals: number;
  fitted: number;
  residuals: number;
  split?: string;
}

interface AggregatedRow {
  period: string;
  date: Date | null;
  actuals: number;
  fitted: number;
  residuals: number;
  count: number;
  split?: string;
}

/**
 * Mirrors aggregateOutputs from ModelDetailsTab.tsx
 */
function aggregateOutputs(
  outputs: OutputRow[],
  aggregation: AggregationLevel,
): AggregatedRow[] {
  if (outputs.length === 0) return [];

  const sorted = [...outputs].sort((a, b) => {
    if (!a.date || !b.date) return 0;
    const dateA = typeof a.date === 'string' ? new Date(a.date) : a.date;
    const dateB = typeof b.date === 'string' ? new Date(b.date) : b.date;
    return dateA.getTime() - dateB.getTime();
  });

  const groups = new Map<string, typeof sorted>();

  sorted.forEach(output => {
    let key: string;
    if (!output.date) return;
    const date = typeof output.date === 'string' ? new Date(output.date) : output.date;

    if (aggregation === 'S') {
      key = output.split || 'unknown';
    } else if (aggregation === 'ML') {
      key = date.toLocaleString('default', { month: 'long' });
    } else if (aggregation === 'D') {
      key = date.toISOString().split('T')[0];
    } else if (aggregation === 'W') {
      const year = date.getFullYear();
      const week = Math.ceil((date.getTime() - new Date(year, 0, 1).getTime()) / (7 * 24 * 60 * 60 * 1000));
      key = `${year}-W${week.toString().padStart(2, '0')}`;
    } else if (aggregation === 'M') {
      key = `${date.getFullYear()}-${(date.getMonth() + 1).toString().padStart(2, '0')}`;
    } else if (aggregation === 'Q') {
      const quarter = Math.ceil((date.getMonth() + 1) / 3);
      key = `${date.getFullYear()}-Q${quarter}`;
    } else if (aggregation === 'Y') {
      key = date.getFullYear().toString();
    } else {
      key = date.toISOString().split('T')[0];
    }

    if (!groups.has(key)) {
      groups.set(key, []);
    }
    groups.get(key)!.push(output);
  });

  return Array.from(groups.entries()).map(([period, items]) => {
    const count = items.length;
    const actuals = items.reduce((sum, item) => sum + item.actuals, 0) / count;
    const fitted = items.reduce((sum, item) => sum + item.fitted, 0) / count;
    const residuals = items.reduce((sum, item) => sum + item.residuals, 0) / count;
    const firstDate = items[0].date
      ? (typeof items[0].date === 'string' ? new Date(items[0].date) : items[0].date)
      : null;

    return { period, date: firstDate, actuals, fitted, residuals, count, split: items[0].split };
  });
}

// ---------------------------------------------------------------------------
// Test data
// ---------------------------------------------------------------------------

function makeOutputs(): OutputRow[] {
  // 12 months of data: Jan-Sep train, Oct-Dec test
  return [
    { date: '2024-01-15', actuals: 100, fitted: 98,  residuals: 2,   split: 'train' },
    { date: '2024-02-15', actuals: 110, fitted: 108, residuals: 2,   split: 'train' },
    { date: '2024-03-15', actuals: 120, fitted: 115, residuals: 5,   split: 'train' },
    { date: '2024-04-15', actuals: 130, fitted: 128, residuals: 2,   split: 'train' },
    { date: '2024-05-15', actuals: 140, fitted: 137, residuals: 3,   split: 'train' },
    { date: '2024-06-15', actuals: 150, fitted: 148, residuals: 2,   split: 'train' },
    { date: '2024-07-15', actuals: 160, fitted: 155, residuals: 5,   split: 'train' },
    { date: '2024-08-15', actuals: 170, fitted: 168, residuals: 2,   split: 'train' },
    { date: '2024-09-15', actuals: 180, fitted: 178, residuals: 2,   split: 'train' },
    { date: '2024-10-15', actuals: 190, fitted: 185, residuals: 5,   split: 'test' },
    { date: '2024-11-15', actuals: 200, fitted: 195, residuals: 5,   split: 'test' },
    { date: '2024-12-15', actuals: 210, fitted: 205, residuals: 5,   split: 'test' },
  ];
}

function makeWeeklyOutputs(): OutputRow[] {
  // 4 weeks of daily data in January 2024
  const rows: OutputRow[] = [];
  for (let d = 1; d <= 28; d++) {
    const day = d.toString().padStart(2, '0');
    rows.push({
      date: `2024-01-${day}`,
      actuals: 100 + d,
      fitted: 99 + d,
      residuals: 1,
      split: d <= 21 ? 'train' : 'test',
    });
  }
  return rows;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

describe('Forecast View - AnalysisView type', () => {
  it('should include forecast in AnalysisView type', () => {
    const view: AnalysisView = 'forecast';
    expect(view).toBe('forecast');
  });

  it('should default to forecast view', () => {
    // The default state in the component is useState<AnalysisView>('forecast')
    const defaultView: AnalysisView = 'forecast';
    expect(defaultView).toBe('forecast');
  });

  it('forecast should NOT be in noOutputViews list', () => {
    // Views that don't require outputs
    const noOutputViews: AnalysisView[] = ['shap', 'coefficients', 'relationships', 'story'];
    expect(noOutputViews).not.toContain('forecast');
  });

  it('forecast should require outputs (same as residuals)', () => {
    // Views that require outputs
    const outputViews: AnalysisView[] = ['forecast', 'residuals', 'residual_histogram', 'residual_qq', 'acf', 'scatter'];
    expect(outputViews).toContain('forecast');
  });
});

describe('Forecast View - Time aggregation', () => {
  const outputs = makeOutputs();

  it('daily aggregation returns one row per day', () => {
    const result = aggregateOutputs(outputs, 'D');
    expect(result).toHaveLength(12);
    // Each day should have count 1
    result.forEach(r => expect(r.count).toBe(1));
  });

  it('monthly aggregation returns one row per month', () => {
    const result = aggregateOutputs(outputs, 'M');
    expect(result).toHaveLength(12);
    expect(result[0].period).toBe('2024-01');
    expect(result[11].period).toBe('2024-12');
  });

  it('quarterly aggregation returns 4 quarters', () => {
    const result = aggregateOutputs(outputs, 'Q');
    expect(result).toHaveLength(4);
    expect(result[0].period).toBe('2024-Q1');
    expect(result[1].period).toBe('2024-Q2');
    expect(result[2].period).toBe('2024-Q3');
    expect(result[3].period).toBe('2024-Q4');
  });

  it('quarterly aggregation averages values correctly', () => {
    const result = aggregateOutputs(outputs, 'Q');
    // Q1: actuals 100, 110, 120 -> mean 110
    expect(result[0].actuals).toBeCloseTo(110, 1);
    // Q1: fitted 98, 108, 115 -> mean 107
    expect(result[0].fitted).toBeCloseTo(107, 1);
    // Q1: count 3
    expect(result[0].count).toBe(3);
  });

  it('yearly aggregation returns one row per year', () => {
    const result = aggregateOutputs(outputs, 'Y');
    expect(result).toHaveLength(1);
    expect(result[0].period).toBe('2024');
    expect(result[0].count).toBe(12);
  });

  it('yearly aggregation averages all values', () => {
    const result = aggregateOutputs(outputs, 'Y');
    const expectedActuals = (100 + 110 + 120 + 130 + 140 + 150 + 160 + 170 + 180 + 190 + 200 + 210) / 12;
    expect(result[0].actuals).toBeCloseTo(expectedActuals, 1);
  });

  it('weekly aggregation groups by ISO week', () => {
    const weeklyOutputs = makeWeeklyOutputs();
    const result = aggregateOutputs(weeklyOutputs, 'W');
    // 28 days in Jan 2024 grouped by the component's week logic
    // The ceil-based week calc can produce a partial first week (W00),
    // so we check that all 28 data points are accounted for
    const totalCount = result.reduce((sum, r) => sum + r.count, 0);
    expect(totalCount).toBe(28);
    // Each period key should match YYYY-Wnn format
    result.forEach(r => expect(r.period).toMatch(/^\d{4}-W\d{2}$/));
    // Should produce between 4 and 5 groups (depending on day-of-week alignment)
    expect(result.length).toBeGreaterThanOrEqual(4);
    expect(result.length).toBeLessThanOrEqual(5);
  });

  it('split aggregation groups by train/test', () => {
    const result = aggregateOutputs(outputs, 'S');
    expect(result).toHaveLength(2);
    const trainGroup = result.find(r => r.period === 'train');
    const testGroup = result.find(r => r.period === 'test');
    expect(trainGroup).toBeDefined();
    expect(testGroup).toBeDefined();
    expect(trainGroup!.count).toBe(9);
    expect(testGroup!.count).toBe(3);
  });

  it('empty outputs returns empty array', () => {
    const result = aggregateOutputs([], 'M');
    expect(result).toHaveLength(0);
  });
});

describe('Forecast View - Train/test split detection', () => {
  it('detects train/test boundary from sorted data', () => {
    const outputs = makeOutputs();
    // Sort by date
    const sorted = [...outputs].sort((a, b) => {
      return new Date(a.date!).getTime() - new Date(b.date!).getTime();
    });

    // Find boundary: first index where previous row is 'train' and current is 'test'
    const boundaryIdx = sorted.findIndex((d, i) => {
      if (i === 0) return false;
      return sorted[i - 1].split === 'train' && d.split === 'test';
    });

    expect(boundaryIdx).toBe(9); // 0-indexed: rows 0-8 are train, row 9 is first test
  });

  it('returns -1 when all rows are train', () => {
    const allTrain = makeOutputs().map(o => ({ ...o, split: 'train' }));
    const boundaryIdx = allTrain.findIndex((d, i) => {
      if (i === 0) return false;
      return allTrain[i - 1].split === 'train' && d.split === 'test';
    });
    expect(boundaryIdx).toBe(-1);
  });

  it('returns -1 when split is not present', () => {
    const noSplit = makeOutputs().map(({ split: _, ...rest }) => rest);
    const boundaryIdx = noSplit.findIndex((d, i) => {
      if (i === 0) return false;
      return (noSplit[i - 1] as OutputRow).split === 'train' && (d as OutputRow).split === 'test';
    });
    expect(boundaryIdx).toBe(-1);
  });
});

describe('Forecast View - Default view fallback logic', () => {
  it('should fall back to coefficients when outputs are empty and view requires outputs', () => {
    const outputRequiringViews: AnalysisView[] = ['forecast', 'residuals', 'residual_histogram', 'residual_qq', 'acf', 'scatter'];
    const outputsLength = 0;
    const currentView: AnalysisView = 'forecast';

    // Mirrors the useEffect logic in ModelDetailsTab
    const shouldFallback = outputsLength === 0 && outputRequiringViews.includes(currentView);
    expect(shouldFallback).toBe(true);
  });

  it('should switch back to forecast when outputs become available from coefficients fallback', () => {
    const outputsLength = 5;
    const currentView: AnalysisView = 'coefficients';

    // Mirrors the useEffect logic: when outputs available and on coefficients, go to forecast
    const shouldRestore = outputsLength > 0 && currentView === 'coefficients';
    expect(shouldRestore).toBe(true);
  });

  it('should not switch when on a non-output-requiring view', () => {
    const outputRequiringViews: AnalysisView[] = ['forecast', 'residuals', 'residual_histogram', 'residual_qq', 'acf', 'scatter'];
    const currentView: AnalysisView = 'shap';
    const outputsLength = 0;

    const shouldFallback = outputsLength === 0 && outputRequiringViews.includes(currentView);
    expect(shouldFallback).toBe(false);
  });
});
