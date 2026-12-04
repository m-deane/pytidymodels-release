/**
 * Tests for the shared chart layer (roadmap Phase 3): plotTheme, SERIES_PALETTE
 * and the centralized formatMetric. These pin the contract that every chart and
 * table now depends on.
 */
import { describe, it, expect } from 'vitest';
import {
  plotTheme,
  SERIES_PALETTE,
  SERIES_COLORWAY,
  seriesEncoding,
  seriesColor,
  statusColor,
  getPlotThemeColors,
} from '../plotTheme';
import { formatMetric } from '../../../utils/numberFormat';

describe('SERIES_PALETTE (CD-1 colour-blind-safe encoding)', () => {
  it('exposes 8 Okabe-Ito series, each with a distinct colour + dash + marker', () => {
    expect(SERIES_PALETTE).toHaveLength(8);
    const colours = new Set(SERIES_PALETTE.map((s) => s.color));
    const markers = new Set(SERIES_PALETTE.map((s) => s.marker));
    // All 8 colours are distinct; markers vary so series are distinguishable
    // without relying on colour alone.
    expect(colours.size).toBe(8);
    expect(markers.size).toBeGreaterThanOrEqual(7);
  });

  it('wraps the palette for indices beyond its length', () => {
    expect(seriesEncoding(0)).toBe(SERIES_PALETTE[0]);
    expect(seriesEncoding(8)).toBe(SERIES_PALETTE[0]);
    expect(seriesEncoding(9)).toBe(SERIES_PALETTE[1]);
    // Negative indices also wrap to a valid entry.
    expect(seriesEncoding(-1)).toBe(SERIES_PALETTE[7]);
  });

  it('SERIES_COLORWAY mirrors the palette colours in order', () => {
    expect(SERIES_COLORWAY).toEqual(SERIES_PALETTE.map((s) => s.color));
  });

  it('seriesColor returns dark vs light variants', () => {
    // Series 7 (yellow) is darkened for AA on a white background in light mode.
    expect(seriesColor(6, true)).toBe('#f0e442');
    expect(seriesColor(6, false)).toBe('#b8a700');
  });
});

describe('plotTheme(isDark)', () => {
  it('paints paper from the live --surface token and keeps the plot area transparent', () => {
    // #370: paper follows --surface so light and dark do not share one fill;
    // the plot area stays transparent and shows that paper.
    const root = document.documentElement;
    root.style.setProperty('--surface', '#123456');
    try {
      const dark = plotTheme(true);
      const light = plotTheme(false);
      expect(dark.paper_bgcolor).toBe('#123456');
      expect(light.paper_bgcolor).toBe('#123456');
      expect(dark.plot_bgcolor).toBe('transparent');
      expect(light.plot_bgcolor).toBe('transparent');
      expect(dark.colorway).toEqual([...SERIES_COLORWAY]);
    } finally {
      root.style.removeProperty('--surface');
    }
  });

  it('disables Plotly transitions when reducedMotion is set (CD-10)', () => {
    const reduced = plotTheme(true, { reducedMotion: true });
    const animated = plotTheme(true, { reducedMotion: false });
    expect(reduced.transition).toEqual({ duration: 0 });
    expect((animated.transition as { duration: number }).duration).toBeGreaterThan(0);
  });

  it('honours the legend convention', () => {
    const right = plotTheme(true, { legend: 'right-vertical' });
    const none = plotTheme(true, { legend: 'none' });
    expect(right.showlegend).toBe(true);
    expect(none.showlegend).toBe(false);
  });

  it('maps status roles to theme-aware colours', () => {
    const c = getPlotThemeColors(true);
    expect(statusColor('pass', true)).toBe(c.pass);
    expect(statusColor('fail', true)).toBe(c.fail);
    // pass !== primary emerald — re-hued off the accent.
    expect(statusColor('pass', true)).not.toBe('#10b981');
  });
});

describe('formatMetric (CD-7 single formatter)', () => {
  it('returns the fallback for non-finite values', () => {
    expect(formatMetric(undefined)).toBe('-');
    expect(formatMetric(null)).toBe('-');
    expect(formatMetric(Infinity)).toBe('-');
    expect(formatMetric(NaN, { fallback: 'n/a' })).toBe('n/a');
  });

  it('suffixes percentage metrics', () => {
    expect(formatMetric(4.2, { metric: 'test_smape', precision: 1 })).toBe('4.2%');
    expect(formatMetric(3.5, { metric: 'mape', precision: 2 })).toBe('3.50%');
  });

  it('floors p-values and keeps >=3 decimals', () => {
    expect(formatMetric(0.0001, { metric: 'p_value' })).toBe('<0.001');
    expect(formatMetric(0.04, { metric: 'p_value', precision: 2 })).toBe('0.040');
  });

  it('groups thousands and respects precision', () => {
    expect(formatMetric(1234.5, { precision: 1 })).toBe('1,234.5');
    expect(formatMetric(1234.5, { precision: 1, grouping: false })).toBe('1234.5');
  });

  it('uses exponential for tiny non-zero magnitudes', () => {
    const out = formatMetric(0.00001, { precision: 2 });
    expect(out.toLowerCase()).toContain('e');
  });
});
