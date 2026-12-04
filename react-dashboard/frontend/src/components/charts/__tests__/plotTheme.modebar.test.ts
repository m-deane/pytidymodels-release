/**
 * Chart titles and the modebar: a titled chart puts its title in its own row
 * above the plot area, below the modebar row, and card charts keep the
 * zoom/pan/reset row short enough for a phone-width card.
 */
import { describe, expect, it } from 'vitest';
import {
  MODEBAR_TITLE_MARGIN_TOP,
  cardPlotConfig,
  titleBelowModebar,
  wrapAxisLabel,
} from '../plotTheme';

describe('titleBelowModebar', () => {
  it('anchors the title to the top of the plot area, centred on the figure', () => {
    expect(titleBelowModebar('Residuals vs Fitted', { size: 14 })).toEqual({
      text: 'Residuals vs Fitted',
      font: { size: 14 },
      x: 0.5,
      xref: 'container',
      xanchor: 'center',
      y: 1,
      yref: 'paper',
      yanchor: 'bottom',
      pad: { b: 10 },
    });
  });

  it('reserves a top margin for the modebar row plus the title row', () => {
    expect(MODEBAR_TITLE_MARGIN_TOP).toBeGreaterThanOrEqual(60);
  });
});

describe('cardPlotConfig', () => {
  it('keeps zoom/pan/reset and drops the selection tools', () => {
    const config = cardPlotConfig();
    expect(config.displayModeBar).toBe(true);
    expect(config.modeBarButtonsToRemove).toEqual(['lasso2d', 'select2d']);
  });
});

describe('wrapAxisLabel', () => {
  it('leaves short labels alone', () => {
    expect(wrapAxisLabel('brent')).toBe('brent');
    expect(wrapAxisLabel('country[T.Denmark]', 20)).toBe('country[T.Denmark]');
  });

  it('breaks a long predictor name at underscores', () => {
    expect(wrapAxisLabel('brent_cracking_nw_europe')).toBe('brent_cracking_<br>nw_europe');
  });

  it('breaks a dummy-coded level before its bracket', () => {
    expect(wrapAxisLabel('country[T.Denmark]')).toBe('country<br>[T.Denmark]');
  });

  it('hard-splits a long name with no break points', () => {
    expect(wrapAxisLabel('abcdefghijklmnopqrstuvwxyz', 10)).toBe('abcdefghij<br>klmnopqrst<br>uvwxyz');
  });
});
