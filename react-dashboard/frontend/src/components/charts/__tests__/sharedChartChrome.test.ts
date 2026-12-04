import { describe, expect, it, vi } from 'vitest';

import { applySharedChartChrome, getPlotlyThemeLayout } from '../plotlyTheme';

describe('applySharedChartChrome', () => {
  const base = {
    paper_bgcolor: '#ffffff',
    legend: { font: { color: '#111' }, bgcolor: '#ffffff' },
    margin: { l: 60, r: 40, t: 20, b: 30 },
    xaxis: { title: { text: 'Date' } },
  };

  it('puts the legend under the plot and turns automargin on in portrait', () => {
    const layout = applySharedChartChrome(base, { portrait: true, reducedMotion: false });
    expect(layout.legend?.orientation).toBe('h');
    expect(layout.legend?.yanchor).toBe('top');
    expect(layout.legend?.bgcolor).toBe('#ffffff');
    expect(layout.xaxis?.automargin).toBe(true);
    expect(layout.yaxis?.automargin).toBe(true);
    expect(layout.margin?.b).toBeGreaterThanOrEqual(72);
    expect(layout.margin?.r).toBeLessThanOrEqual(16);
    expect(layout.xaxis?.title).toEqual({ text: 'Date' });
  });

  it('places the portrait legend on the paper scale even when the chart docked it to the container', () => {
    const docked = { ...base, legend: { ...base.legend, yref: 'container' as const, y: 0, yanchor: 'bottom' } };
    const layout = applySharedChartChrome(docked, { portrait: true, reducedMotion: false });
    expect(layout.legend?.yref).toBe('paper');
    expect(layout.legend?.y).toBe(-0.22);
    expect(layout.legend?.yanchor).toBe('top');
  });

  it('leaves a side legend alone outside portrait', () => {
    const layout = applySharedChartChrome(base, { portrait: false, reducedMotion: false });
    expect(layout.legend?.orientation).toBeUndefined();
    expect(layout.margin?.r).toBe(40);
  });

  it('zeros the redraw transition under reduced motion', () => {
    const layout = applySharedChartChrome(base, { portrait: false, reducedMotion: true });
    expect(layout.transition).toEqual({ duration: 0, easing: 'linear' });
  });
});

describe('getPlotlyThemeLayout paper and legend', () => {
  it('reads light and dark paper from --surface', () => {
    const spy = vi.spyOn(window, 'getComputedStyle').mockImplementation(() => {
      return {
        getPropertyValue: (name: string) => {
          if (name === '--surface') return '#ffffff';
          if (name === '--on-surface') return '#1e293b';
          if (name === '--border') return '#e2e8f0';
          return '';
        },
      } as CSSStyleDeclaration;
    });

    const light = getPlotlyThemeLayout();
    expect(light.paper_bgcolor).toBe('#ffffff');
    expect(light.legend?.bgcolor).toBe('#ffffff');
    expect(light.plot_bgcolor).toBe('transparent');

    spy.mockImplementation(() => {
      return {
        getPropertyValue: (name: string) => {
          if (name === '--surface') return '#1e293b';
          if (name === '--on-surface') return '#e2e8f0';
          if (name === '--border') return '#334155';
          return '';
        },
      } as CSSStyleDeclaration;
    });

    const dark = getPlotlyThemeLayout();
    expect(dark.paper_bgcolor).toBe('#1e293b');
    expect(dark.legend?.bgcolor).toBe('#1e293b');
    expect(dark.paper_bgcolor).not.toBe(light.paper_bgcolor);
    spy.mockRestore();
  });
});
