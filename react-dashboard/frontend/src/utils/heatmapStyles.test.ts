/**
 * Tests for heatmap styling utilities.
 *
 * Verifies color interpolation, metric detection, and edge case handling.
 */

import {
  getHeatmapColor,
  getHeatmapTextColor,
  isHigherBetter,
  getColumnStats,
  getHeatmapCellStyle,
  calculateAllColumnStats,
  getNeutralBackgroundColor,
  getNeutralTextColor,
  getHeatmapTintStyle,
  contrastRatio,
  readableTextOn,
  HEATMAP_TINT_ALPHA,
} from './heatmapStyles';
import { getPercentileColor } from '../features/dashboard/model-comparison/helpers';

/** The colour a wash of `tint` at `alpha` shows over an opaque `surface`. */
function washOver(tint: string, surface: string, alpha: number): string {
  const channels = (c: string) =>
    c.startsWith('#')
      ? [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16))
      : (c.match(/\d+/g) ?? []).slice(0, 3).map(Number);
  const [t, s] = [channels(tint), channels(surface)];
  const mixed = t.map((v, i) => Math.round(v * alpha + s[i] * (1 - alpha)));
  return `rgb(${mixed[0]}, ${mixed[1]}, ${mixed[2]})`;
}

describe('heatmapStyles', () => {
  describe('isHigherBetter', () => {
    it('should identify R² metrics as higher-is-better', () => {
      expect(isHigherBetter('r_squared')).toBe(true);
      expect(isHigherBetter('rsq')).toBe(true);
      expect(isHigherBetter('r2')).toBe(true);
      expect(isHigherBetter('adj_rsq')).toBe(true);
      expect(isHigherBetter('train_rsq')).toBe(true);
    });

    it('should identify accuracy metrics as higher-is-better', () => {
      expect(isHigherBetter('accuracy')).toBe(true);
      expect(isHigherBetter('mda')).toBe(true);
    });

    it('should identify error metrics as lower-is-better', () => {
      expect(isHigherBetter('rmse')).toBe(false);
      expect(isHigherBetter('mae')).toBe(false);
      expect(isHigherBetter('test_smape')).toBe(false);
    });

    it('should be case-insensitive', () => {
      expect(isHigherBetter('R_SQUARED')).toBe(true);
      expect(isHigherBetter('RMSE')).toBe(false);
    });
  });

  describe('getHeatmapColor', () => {
    it('should return emerald for minimum value (0.0 normalized)', () => {
      const color = getHeatmapColor(0, 0, 1, false);
      // Should be close to emerald #10b981 (16, 185, 129)
      expect(color).toBe('rgb(16, 185, 129)');
    });

    it('should return red for maximum value (1.0 normalized)', () => {
      const color = getHeatmapColor(1, 0, 1, false);
      // Should be close to red #ef4444 (239, 68, 68)
      expect(color).toBe('rgb(239, 68, 68)');
    });

    it('should return yellow for mid-low value (0.33 normalized)', () => {
      const color = getHeatmapColor(0.33, 0, 1, false);
      // Should be close to yellow #eab308 (234, 179, 8)
      expect(color).toBe('rgb(234, 179, 8)');
    });

    it('should return amber for mid-high value (0.66 normalized)', () => {
      const color = getHeatmapColor(0.66, 0, 1, false);
      // Should be close to amber #f59e0b (245, 158, 11)
      expect(color).toBe('rgb(245, 158, 11)');
    });

    it('should reverse colors when reverse=true', () => {
      const normalColor = getHeatmapColor(0, 0, 1, false);
      const reversedColor = getHeatmapColor(0, 0, 1, true);

      // Minimum with reverse should be red (not emerald)
      expect(normalColor).toBe('rgb(16, 185, 129)'); // emerald
      expect(reversedColor).toBe('rgb(239, 68, 68)'); // red
    });

    it('should handle values outside range by clamping', () => {
      const belowMin = getHeatmapColor(-1, 0, 1, false);
      const aboveMax = getHeatmapColor(2, 0, 1, false);

      expect(belowMin).toBe('rgb(16, 185, 129)'); // clamped to min (emerald)
      expect(aboveMax).toBe('rgb(239, 68, 68)'); // clamped to max (red)
    });

    it('should return neutral color for NaN values', () => {
      const color = getHeatmapColor(NaN, 0, 1, false);
      expect(color).toBe('#1e293b'); // slate-800
    });

    it('should return neutral color when min equals max', () => {
      const color = getHeatmapColor(5, 5, 5, false);
      expect(color).toBe('#1e293b'); // slate-800
    });

    it('should interpolate correctly in middle ranges', () => {
      // Test a value in the emerald-to-yellow range (0.0-0.33)
      const lowMid = getHeatmapColor(0.15, 0, 1, false);
      expect(lowMid).toContain('rgb('); // Should be a valid RGB color

      // Test a value in the yellow-to-amber range (0.33-0.66)
      const mid = getHeatmapColor(0.5, 0, 1, false);
      expect(mid).toContain('rgb(');

      // Test a value in the amber-to-red range (0.66-1.0)
      const highMid = getHeatmapColor(0.85, 0, 1, false);
      expect(highMid).toContain('rgb(');
    });
  });

  describe('getHeatmapTextColor', () => {
    it('should return white for valid values', () => {
      expect(getHeatmapTextColor(0.5, 0, 1)).toBe('#ffffff');
    });

    it('should return slate-200 for NaN values', () => {
      expect(getHeatmapTextColor(NaN, 0, 1)).toBe('#e2e8f0');
    });

    it('should return slate-200 when min equals max', () => {
      expect(getHeatmapTextColor(5, 5, 5)).toBe('#e2e8f0');
    });

    it('should return slate-200 for undefined values', () => {
      expect(getHeatmapTextColor(undefined, 0, 1)).toBe('#e2e8f0');
    });
  });

  describe('getColumnStats', () => {
    it('should calculate min and max correctly', () => {
      const stats = getColumnStats([1, 2, 3, 4, 5]);
      expect(stats).toEqual({ min: 1, max: 5 });
    });

    it('should filter out NaN values', () => {
      const stats = getColumnStats([1, NaN, 3, NaN, 5]);
      expect(stats).toEqual({ min: 1, max: 5 });
    });

    it('should filter out null and undefined values', () => {
      const stats = getColumnStats([1, null, 3, undefined, 5]);
      expect(stats).toEqual({ min: 1, max: 5 });
    });

    it('should return null for empty or all-invalid arrays', () => {
      expect(getColumnStats([])).toBeNull();
      expect(getColumnStats([NaN, null, undefined])).toBeNull();
    });

    it('should handle single value', () => {
      const stats = getColumnStats([42]);
      expect(stats).toEqual({ min: 42, max: 42 });
    });
  });

  describe('getHeatmapCellStyle', () => {
    it('should return style with backgroundColor and color', () => {
      const stats = { min: 0, max: 1 };
      const style = getHeatmapCellStyle(0.5, 'rmse', stats);

      expect(style).toHaveProperty('backgroundColor');
      expect(style).toHaveProperty('color');
      expect(style.color).toBe('#ffffff');
    });

    it('should reverse colors for R² metrics', () => {
      const stats = { min: 0, max: 1 };

      // For RMSE (lower is better), low value should be green
      const rmseStyle = getHeatmapCellStyle(0, 'rmse', stats);
      expect(rmseStyle.backgroundColor).toBe('rgb(16, 185, 129)'); // emerald

      // For R² (higher is better), low value should be red
      const r2Style = getHeatmapCellStyle(0, 'r_squared', stats);
      expect(r2Style.backgroundColor).toBe('rgb(239, 68, 68)'); // red
    });
  });

  describe('calculateAllColumnStats', () => {
    it('should calculate stats for all numeric columns', () => {
      const data = [
        { model: 'A', rmse: 0.5, r2: 0.8 },
        { model: 'B', rmse: 0.3, r2: 0.9 },
        { model: 'C', rmse: 0.7, r2: 0.6 },
      ];

      const statsMap = calculateAllColumnStats(data, ['rmse', 'r2']);

      expect(statsMap.get('rmse')).toEqual({ min: 0.3, max: 0.7 });
      expect(statsMap.get('r2')).toEqual({ min: 0.6, max: 0.9 });
    });

    it('should handle columns with missing values', () => {
      const data = [
        { model: 'A', rmse: 0.5, r2: NaN },
        { model: 'B', rmse: NaN, r2: 0.9 },
        { model: 'C', rmse: 0.7, r2: 0.6 },
      ];

      const statsMap = calculateAllColumnStats(data, ['rmse', 'r2']);

      expect(statsMap.get('rmse')).toEqual({ min: 0.5, max: 0.7 });
      expect(statsMap.get('r2')).toEqual({ min: 0.6, max: 0.9 });
    });

    it('should skip columns with no valid values', () => {
      const data = [
        { model: 'A', rmse: 0.5, r2: NaN },
        { model: 'B', rmse: 0.3, r2: NaN },
      ];

      const statsMap = calculateAllColumnStats(data, ['rmse', 'r2']);

      expect(statsMap.has('rmse')).toBe(true);
      expect(statsMap.has('r2')).toBe(false);
    });
  });

  describe('neutral colors', () => {
    it('should return correct neutral background color', () => {
      expect(getNeutralBackgroundColor()).toBe('#1e293b');
    });

    it('should return correct neutral text color', () => {
      expect(getNeutralTextColor()).toBe('#e2e8f0');
    });
  });

  describe('real-world scenario', () => {
    it('should correctly style a summary statistics table', () => {
      const data = [
        { model: 'Linear', rmse: 2.5, mae: 1.8, r2: 0.85 },
        { model: 'RF', rmse: 1.2, mae: 0.9, r2: 0.92 },
        { model: 'XGBoost', rmse: 0.8, mae: 0.6, r2: 0.95 },
      ];

      const numericColumns = ['rmse', 'mae', 'r2'];
      const statsMap = calculateAllColumnStats(data, numericColumns);

      // Check RMSE styling (lower is better)
      const rmseStats = statsMap.get('rmse')!;
      expect(rmseStats).toBeDefined();

      // XGBoost has lowest RMSE (0.8) - should be green
      const bestRmseStyle = getHeatmapCellStyle(0.8, 'rmse', rmseStats);
      expect(bestRmseStyle.backgroundColor).toBe('rgb(16, 185, 129)'); // emerald

      // Linear has highest RMSE (2.5) - should be red
      const worstRmseStyle = getHeatmapCellStyle(2.5, 'rmse', rmseStats);
      expect(worstRmseStyle.backgroundColor).toBe('rgb(239, 68, 68)'); // red

      // Check R² styling (higher is better)
      const r2Stats = statsMap.get('r2')!;
      expect(r2Stats).toBeDefined();

      // XGBoost has highest R² (0.95) - should be green
      const bestR2Style = getHeatmapCellStyle(0.95, 'r2', r2Stats);
      expect(bestR2Style.backgroundColor).toBe('rgb(16, 185, 129)'); // emerald

      // Linear has lowest R² (0.85) - should be red
      const worstR2Style = getHeatmapCellStyle(0.85, 'r2', r2Stats);
      expect(worstR2Style.backgroundColor).toBe('rgb(239, 68, 68)'); // red
    });
  });
  describe('getHeatmapTintStyle', () => {
    // Table surfaces a tinted cell can sit on: the panel, the card, a hovered row.
    const SURFACES = {
      dark: ['#0f172a', '#1e293b', '#334155'],
      light: ['#ffffff', '#f8fafc', '#f1f5f9'],
    };
    const gradient = Array.from({ length: 41 }, (_, i) => getHeatmapColor(i / 40, 0, 1, false));

    it.each([
      ['dark', true],
      ['light', false],
    ] as const)('keeps tinted numbers at 4.5:1 or better on a %s theme', (theme, isDark) => {
      for (const color of gradient) {
        const style = getHeatmapTintStyle(color, false, isDark);
        expect(style.backgroundColor).toBe(color.replace('rgb(', 'rgba(').replace(')', `, ${HEATMAP_TINT_ALPHA})`));
        for (const surface of SURFACES[theme]) {
          const wash = washOver(color, surface, HEATMAP_TINT_ALPHA);
          expect(
            contrastRatio(String(style.color), wash),
            `${style.color} on ${wash} (${color} over ${surface})`,
          ).toBeGreaterThanOrEqual(4.5);
        }
      }
    });

    it('lightens the text on a dark theme and darkens it on a light theme', () => {
      const emerald = 'rgb(16, 185, 129)';
      const dark = String(getHeatmapTintStyle(emerald, false, true).color);
      const light = String(getHeatmapTintStyle(emerald, false, false).color);
      expect(contrastRatio(dark, '#ffffff')).toBeLessThan(contrastRatio(emerald, '#ffffff'));
      expect(contrastRatio(light, '#ffffff')).toBeGreaterThan(contrastRatio(emerald, '#ffffff'));
      // Dark is the default, as before the theme argument existed.
      expect(getHeatmapTintStyle(emerald)).toEqual(getHeatmapTintStyle(emerald, false, true));
    });

    it('stays neutral for a missing colour or a column with no spread', () => {
      expect(getHeatmapTintStyle(null, false, false)).toEqual({});
      expect(getHeatmapTintStyle('rgb(16, 185, 129)', true, false)).toEqual({});
      expect(getHeatmapTintStyle('not a colour', false, false)).toEqual({});
    });
  });

  describe('contrastRatio and readableTextOn', () => {
    it('matches the WCAG reference values', () => {
      expect(contrastRatio('#000000', '#ffffff')).toBeCloseTo(21, 5);
      expect(contrastRatio('#ffffff', '#ffffff')).toBeCloseTo(1, 5);
      expect(contrastRatio('#fff', 'rgb(0, 0, 0)')).toBeCloseTo(21, 5);
      // White on the palest and the amber percentile chips: unreadable.
      expect(contrastRatio('#ffffff', '#a7f3d0')).toBeCloseTo(1.28, 2);
      expect(contrastRatio('#ffffff', '#fbbf24')).toBeCloseTo(1.67, 2);
      expect(contrastRatio('nope', '#ffffff')).toBeNaN();
    });

    it('reaches 4.5:1 on every percentile fill of the aggregation chips and the heatmap view', () => {
      const fills = ['#10b981', '#34d399', '#6ee7b7', '#a7f3d0', '#fef08a', '#fde047', '#fbbf24', '#f59e0b', '#f97316', '#ef4444'];
      for (const fill of fills) {
        expect(getPercentileColor(fills.indexOf(fill), 'rmse', [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])).toBe(fill);
        expect(contrastRatio(readableTextOn(fill), fill), fill).toBeGreaterThanOrEqual(4.5);
      }
    });

    it('picks the ink that contrasts more with the fill', () => {
      expect(readableTextOn('#a7f3d0')).toBe('#0f172a');
      expect(readableTextOn('#ef4444')).toBe('#0f172a');
      expect(readableTextOn('#1e293b')).toBe('#ffffff');
      expect(readableTextOn('#7f1d1d')).toBe('#ffffff');
      expect(readableTextOn('not a colour')).toBe('#0f172a');
    });
  });
});
