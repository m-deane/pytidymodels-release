/**
 * M2 regression: per-group correlation heatmap (mean-of-per-group aggregation).
 *
 * The pooled correlation can wash out real within-group structure when groups
 * have different means. Example: two groups where x and y correlate strongly
 * within each group, but the group-level offsets make the pooled correlation
 * look weak.
 */
import { describe, it, expect } from 'vitest';
import {
  computeCorrelationMatrix,
  kendallCorr,
  CORR_SCOPE_MEAN,
  CORR_SCOPE_POOLED,
  correlationGroupScope,
  correlationScopeCaption,
  correlationScopeRows,
  correlationScopeValue,
  groupsInRows,
  pooledCorrelationWarning,
  resolveCorrelationScope,
} from '../explorationStats';
import type { ParsedCSV } from '../../../utils/csvParser';

function buildParsed(
  rows: Record<string, number | string>[],
  numericCols: string[],
  groupCol?: string,
): ParsedCSV {
  const columnInfo: { name: string; dtype: string }[] = [
    ...numericCols.map(name => ({ name, dtype: 'float64' })),
  ];
  if (groupCol) columnInfo.push({ name: groupCol, dtype: 'object' });
  return {
    data: rows,
    columnInfo,
    rowCount: rows.length,
  } as unknown as ParsedCSV;
}

describe('M2: computeCorrelationMatrix — mean_per_group aggregation', () => {
  it('pooled path is unchanged (default)', () => {
    const rows = [
      { x: 0, y: 0 },
      { x: 1, y: 1 },
      { x: 2, y: 2 },
      { x: 3, y: 3 },
    ];
    const parsed = buildParsed(rows, ['x', 'y']);
    const out = computeCorrelationMatrix(parsed);
    const xy = out.find(c => c.var1 === 'x' && c.var2 === 'y');
    expect(xy).toBeDefined();
    expect(xy!.correlation).toBeCloseTo(1, 6);
  });

  it('mean_per_group averages within-group correlations when groups share the structure', () => {
    // Two groups, each with perfect within-group correlation. Pooled is also 1
    // here (same slope, same offset), but this test documents the happy path.
    const rows = [
      { x: 0, y: 0, g: 'A' },
      { x: 1, y: 1, g: 'A' },
      { x: 2, y: 2, g: 'A' },
      { x: 0, y: 0, g: 'B' },
      { x: 1, y: 1, g: 'B' },
      { x: 2, y: 2, g: 'B' },
    ];
    const parsed = buildParsed(rows, ['x', 'y'], 'g');
    const out = computeCorrelationMatrix(
      parsed,
      undefined,
      'pearson',
      'mean_per_group',
      'g',
    );
    const xy = out.find(c => c.var1 === 'x' && c.var2 === 'y');
    expect(xy!.correlation).toBeCloseTo(1, 6);
  });

  it('mean_per_group recovers within-group signal that pooling washes out', () => {
    // Within each group x and y are perfectly correlated, but the two groups
    // have opposite slopes when pooled — pooled corr ends up weak/near-zero.
    const rows = [
      // Group A: positive slope, y increases with x
      { x: 0, y: 0, g: 'A' },
      { x: 1, y: 1, g: 'A' },
      { x: 2, y: 2, g: 'A' },
      { x: 3, y: 3, g: 'A' },
      // Group B: positive slope but a completely different y offset
      { x: 0, y: 100, g: 'B' },
      { x: 1, y: 101, g: 'B' },
      { x: 2, y: 102, g: 'B' },
      { x: 3, y: 103, g: 'B' },
    ];
    const parsed = buildParsed(rows, ['x', 'y'], 'g');

    const pooled = computeCorrelationMatrix(parsed);
    const meanPerGroup = computeCorrelationMatrix(
      parsed,
      undefined,
      'pearson',
      'mean_per_group',
      'g',
    );

    const xyPooled = pooled.find(c => c.var1 === 'x' && c.var2 === 'y')!.correlation;
    const xyMean = meanPerGroup.find(c => c.var1 === 'x' && c.var2 === 'y')!.correlation;

    // Pooled will still come out positive here (same slope both groups),
    // but the mean-of-per-group is exactly 1.0 while pooled is strictly lower.
    expect(xyMean).toBeCloseTo(1, 6);
    expect(xyMean).toBeGreaterThan(xyPooled);
  });

  it('mean_per_group skips groups with < 3 paired rows and still averages the rest', () => {
    const rows = [
      { x: 0, y: 0, g: 'A' },        // Group A: only 1 row — excluded
      { x: 0, y: 0, g: 'B' },        // Group B: 3 rows, corr = 1
      { x: 1, y: 1, g: 'B' },
      { x: 2, y: 2, g: 'B' },
    ];
    const parsed = buildParsed(rows, ['x', 'y'], 'g');
    const out = computeCorrelationMatrix(
      parsed,
      undefined,
      'pearson',
      'mean_per_group',
      'g',
    );
    const xy = out.find(c => c.var1 === 'x' && c.var2 === 'y');
    expect(xy!.correlation).toBeCloseTo(1, 6);
  });

  it('falls back to pooled behaviour if groupCol is not supplied', () => {
    const rows = [
      { x: 0, y: 0 },
      { x: 1, y: 1 },
      { x: 2, y: 2 },
    ];
    const parsed = buildParsed(rows, ['x', 'y']);
    const out = computeCorrelationMatrix(
      parsed,
      undefined,
      'pearson',
      'mean_per_group',
      undefined,
    );
    const xy = out.find(c => c.var1 === 'x' && c.var2 === 'y');
    // Pooled fallback still populates with finite value.
    expect(xy!.correlation).toBeCloseTo(1, 6);
  });
});

describe('computeCorrelationMatrix — missing cells', () => {
  it('leaves a null cell out of the pair instead of counting it as 0', () => {
    // y follows x exactly where it is present; a null read as 0 would break that.
    const rows = [
      { x: 1, y: 10 },
      { x: 2, y: 20 },
      { x: 3, y: 30 },
      { x: 4, y: null },
      { x: 5, y: null },
      { x: 6, y: '' },
    ] as unknown as Record<string, number | string>[];
    const parsed = buildParsed(rows, ['x', 'y']);
    for (const method of ['pearson', 'spearman', 'kendall'] as const) {
      const out = computeCorrelationMatrix(parsed, undefined, method);
      const xy = out.find(c => c.var1 === 'x' && c.var2 === 'y');
      const yx = out.find(c => c.var1 === 'y' && c.var2 === 'x');
      expect(xy!.correlation, method).toBeCloseTo(1, 12);
      expect(yx!.correlation, method).toBe(xy!.correlation);
    }
  });

  it('keeps the matrix order: every ordered pair, row by row', () => {
    const parsed = buildParsed([{ a: 1, b: 2, c: 3 }, { a: 2, b: 1, c: 5 }, { a: 3, b: 4, c: 4 }], ['a', 'b', 'c']);
    const out = computeCorrelationMatrix(parsed);
    expect(out.map(c => `${c.var1}:${c.var2}`)).toEqual([
      'a:a', 'a:b', 'a:c', 'b:a', 'b:b', 'b:c', 'c:a', 'c:b', 'c:c',
    ]);
    expect(out.filter(c => c.var1 === c.var2).every(c => c.correlation === 1)).toBe(true);
  });
});

describe('kendallCorr', () => {
  /** The pairwise definition the fast count must reproduce. */
  function pairwise(a: number[], b: number[]): number {
    let concordant = 0;
    let discordant = 0;
    for (let i = 0; i < a.length; i++) {
      for (let j = i + 1; j < a.length; j++) {
        const sign = (a[i] - a[j]) * (b[i] - b[j]);
        if (sign > 0) concordant++;
        else if (sign < 0) discordant++;
      }
    }
    const total = concordant + discordant;
    return total > 0 ? (concordant - discordant) / total : 0;
  }

  /** Deterministic pseudo-random numbers in [0, 1). */
  function sequence(seed: number): () => number {
    let state = seed;
    return () => {
      state = (state * 1664525 + 1013904223) % 4294967296;
      return state / 4294967296;
    };
  }

  it('equals the pairwise count, with and without ties', () => {
    const next = sequence(7);
    for (const [n, levels] of [[3, 0], [50, 0], [257, 0], [300, 5], [400, 2], [64, 1]] as const) {
      const draw = () => (levels > 0 ? Math.floor(next() * levels) : next());
      const a = Array.from({ length: n }, draw);
      const b = a.map((value) => (levels > 0 ? Math.floor(next() * levels) : value * 0.3 + next()));
      expect(kendallCorr(a, b), `n=${n}, levels=${levels}`).toBe(pairwise(a, b));
      expect(kendallCorr(b, a), `n=${n}, levels=${levels} swapped`).toBe(pairwise(a, b));
    }
  });

  it('is 1, -1 and 0 on the obvious cases', () => {
    expect(kendallCorr([1, 2, 3, 4], [10, 20, 30, 40])).toBe(1);
    expect(kendallCorr([1, 2, 3, 4], [40, 30, 20, 10])).toBe(-1);
    expect(kendallCorr([1, 1, 1], [1, 2, 3])).toBe(0);
    expect(kendallCorr([1, 2], [1, 2])).toBe(0);
  });

  it('handles a 135,295-row column pair in well under the old pairwise cost', () => {
    // The pairwise loop needs about 9 billion comparisons at this size.
    const n = 135_295;
    const next = sequence(11);
    const a = Array.from({ length: n }, () => next());
    const b = a.map((value) => value + next());
    const started = performance.now();
    const tau = kendallCorr(a, b);
    const elapsed = performance.now() - started;
    expect(tau).toBeGreaterThan(0.2);
    expect(tau).toBeLessThan(0.5);
    expect(elapsed).toBeLessThan(5_000);
  });
});

describe('correlation scope on a panel', () => {
  // Two groups with a strong within-group relationship and a level shift that
  // cancels it when the rows are pooled.
  const rows: Record<string, number | string>[] = [];
  for (let i = 0; i < 20; i++) {
    rows.push({ g: 'B', x: i, y: i + 100 });
    rows.push({ g: 'A', x: i + 100, y: i });
  }

  it('starts on the first group, not on the pooled stack', () => {
    const groups = groupsInRows(rows, 'g');
    expect(groups).toEqual(['A', 'B']);
    const scope = resolveCorrelationScope(null, groups);
    expect(scope).toEqual({ kind: 'group', group: 'A' });
    expect(correlationScopeValue(scope)).toBe(correlationGroupScope('A'));
    const scoped = correlationScopeRows(rows, 'g', scope);
    expect(scoped).toHaveLength(20);
    const parsed = buildParsed(rows, ['x', 'y'], 'g');
    const within = computeCorrelationMatrix(parsed, scoped).find((c) => c.var1 === 'x' && c.var2 === 'y')!;
    const pooled = computeCorrelationMatrix(parsed, rows).find((c) => c.var1 === 'x' && c.var2 === 'y')!;
    expect(within.correlation).toBeCloseTo(1, 6);
    expect(pooled.correlation).toBeLessThan(0);
  });

  it('keeps a chosen scope and falls back to the first group when the chosen group has gone', () => {
    expect(resolveCorrelationScope(CORR_SCOPE_POOLED, ['A', 'B'])).toEqual({ kind: 'pooled' });
    expect(resolveCorrelationScope(CORR_SCOPE_MEAN, ['A', 'B'])).toEqual({ kind: 'mean_per_group' });
    expect(resolveCorrelationScope(correlationGroupScope('B'), ['A', 'B'])).toEqual({ kind: 'group', group: 'B' });
    expect(resolveCorrelationScope(correlationGroupScope('Z'), ['A', 'B'])).toEqual({ kind: 'group', group: 'A' });
  });

  it('is one pooled matrix with no caption or warning when there is at most one group', () => {
    const scope = resolveCorrelationScope(null, ['A']);
    expect(scope).toEqual({ kind: 'pooled' });
    expect(correlationScopeCaption(scope, 'g', 1)).toBeNull();
    expect(pooledCorrelationWarning(scope, 'g', 1)).toBeNull();
    expect(resolveCorrelationScope(null, groupsInRows(rows, null))).toEqual({ kind: 'pooled' });
  });

  it('warns only when the pooled matrix is chosen on a panel, and always says what is shown', () => {
    const first = resolveCorrelationScope(null, ['A', 'B']);
    expect(pooledCorrelationWarning(first, 'g', 2)).toBeNull();
    expect(correlationScopeCaption(first, 'g', 2)).toBe('Showing g = A (1 of 2 groups).');
    const pooled = resolveCorrelationScope(CORR_SCOPE_POOLED, ['A', 'B']);
    expect(pooledCorrelationWarning(pooled, 'g', 2)).toMatch(/Pooled correlations mix all 2 groups/);
    expect(correlationScopeCaption(pooled, 'g', 2)).toBe('Showing all 2 groups pooled in one matrix.');
    const mean = resolveCorrelationScope(CORR_SCOPE_MEAN, ['A', 'B']);
    expect(pooledCorrelationWarning(mean, 'g', 2)).toBeNull();
    expect(correlationScopeCaption(mean, 'g', 2)).toMatch(/mean of the 2 per-group correlations/);
  });
});
