/**
 * A nested run on a large panel returns well over 100k output rows. The chart
 * summaries and report tiles must not spread every row into Math.min/Math.max,
 * which overflows the call stack ("Maximum call stack size exceeded").
 */
import { describe, expect, it } from 'vitest';
import type { OutputRow } from '../../../types/modelResults';
import { forecastSummary, seriesSummary } from '../chartSummary';
import {
  actualVsFittedFigure,
  residualHistogramFigure,
  residualsVsFittedFigure,
  timeSeriesFigure,
} from '../../reports/tileFigures';

const N = 300_000;

function rows(): OutputRow[] {
  const out: OutputRow[] = new Array(N);
  for (let i = 0; i < N; i += 1) {
    out[i] = {
      date: '2020-01-01',
      actuals: i,
      fitted: i + 1,
      residuals: -1 - (i % 7),
      split: 'train',
      model_id: 'm',
      group: 'g',
    } as unknown as OutputRow;
  }
  return out;
}

describe('summaries over a large panel', () => {
  const big = rows();

  it('forecastSummary reports the range without overflowing', () => {
    expect(forecastSummary(big)).toContain(`values 0 to ${N - 1}`);
    expect(forecastSummary(big, { showResiduals: true })).toContain('values -7 to -1');
  });

  it('seriesSummary handles a large value array', () => {
    const values = big.map((r) => r.actuals as number);
    expect(seriesSummary(['a'], values)).toContain(`values 0 to ${N - 1}`);
  });

  it('report tiles build over a large panel', () => {
    expect(residualHistogramFigure(big)?.summary).toContain('from -7.00 to -1.00');
    expect(actualVsFittedFigure(big)).not.toBeNull();
    expect(residualsVsFittedFigure(big)).not.toBeNull();
    expect(timeSeriesFigure(big)?.summary).toContain(`${N} rows`);
  });
});
