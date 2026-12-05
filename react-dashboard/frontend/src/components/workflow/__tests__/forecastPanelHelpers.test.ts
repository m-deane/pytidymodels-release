import { describe, expect, it } from 'vitest';
import type { ForecastInputs, ForecastResult } from '../../../types';
import {
  coverageLabel,
  forecastCsv,
  forecastOverlapNote,
  forecastTableRows,
  frequencyLabel,
  futureInputsSentence,
  heldScenarioNote,
  historyLeadsIntoForecast,
  holdLastBlockedReason,
  holdLastRows,
  isMissingPredictorsError,
  recordedThrough,
  templateCsv,
} from '../forecastPanelHelpers';

const RESULT: ForecastResult = {
  dates: ['2022-01-01 00:00:00', '2022-02-01 00:00:00'],
  predictions: [505.25, 0],
  lower: [341.5, -10],
  upper: [666, 12.5],
  model_id: 'formula_1_linear_reg',
  horizon: 2,
  frequency: 'MS',
  coverage: 0.95,
  outcome: 'refinery_kbd',
};

const INPUTS: ForecastInputs = {
  predictors: ['brent', 'dubai', 'wti', 'brent_cracking_nw_europe'],
  date_column: 'date',
  group_column: null,
  group: null,
  steps: 3,
  future_dates: ['2018-10-01', '2018-11-01', '2018-12-01'],
  last_date: '2018-09-01',
  last_values: { brent: 78.86, dubai: 77.02, wti: 70.21, brent_cracking_nw_europe: 4.04 },
};

describe('forecast values table', () => {
  it('has one row per date with the day, the forecast and both bounds', () => {
    expect(forecastTableRows(RESULT)).toEqual([
      { date: '2022-01-01', forecast: 505.25, lower: 341.5, upper: 666 },
      { date: '2022-02-01', forecast: 0, lower: -10, upper: 12.5 },
    ]);
  });

  it('leaves the bounds empty when the forecast has no interval', () => {
    const rows = forecastTableRows({ ...RESULT, lower: undefined, upper: undefined });
    expect(rows[0]).toEqual({ date: '2022-01-01', forecast: 505.25, lower: null, upper: null });
  });

  it('keeps a missing forecast as missing, not 0', () => {
    const rows = forecastTableRows({ ...RESULT, predictions: [Number.NaN, 1] });
    expect(rows[0].forecast).toBeNull();
  });

  it('writes date, forecast, lower, upper as CSV', () => {
    expect(forecastCsv(RESULT)).toBe(
      'date,forecast,lower,upper\n2022-01-01,505.25,341.5,666\n2022-02-01,0,-10,12.5',
    );
  });

  it('leaves the bound columns out of the CSV when there is no interval', () => {
    expect(forecastCsv({ ...RESULT, lower: undefined, upper: undefined })).toBe(
      'date,forecast\n2022-01-01,505.25\n2022-02-01,0',
    );
  });

  it('writes tab-separated text for the clipboard', () => {
    expect(forecastCsv(RESULT, '\t').split('\n')[1]).toBe('2022-01-01\t505.25\t341.5\t666');
  });
});

describe('result chips', () => {
  it('shows coverage as a percentage', () => {
    expect(coverageLabel(0.95)).toBe('95%');
    expect(coverageLabel(0.8)).toBe('80%');
    expect(coverageLabel(0.925)).toBe('92.5%');
  });

  it('names the frequency the server found', () => {
    expect(frequencyLabel('MS')).toBe('Monthly (month start)');
    expect(frequencyLabel('W-SUN')).toBe('Weekly');
    expect(frequencyLabel('D')).toBe('Daily');
    expect(frequencyLabel('QS-OCT')).toBe('Quarterly (quarter start)');
  });

  it('never shows the word auto', () => {
    expect(frequencyLabel('auto')).toBe('Not detected');
  });

  it('shows a code it has no name for as it is', () => {
    expect(frequencyLabel('2W')).toBe('2W');
  });
});

describe('future predictor values', () => {
  it("counts the model's own predictors against the forecast dates", () => {
    expect(futureInputsSentence(INPUTS)).toBe(
      'This model needs future values of 4 predictors (brent, dubai, wti, ' +
        'brent_cracking_nw_europe): one value of each for each of the 3 forecast dates, 12 in all.',
    );
  });

  it('reads correctly for one predictor and one date', () => {
    const one = { ...INPUTS, predictors: ['brent'], steps: 1, future_dates: ['2018-10-01'] };
    expect(futureInputsSentence(one)).toBe(
      'This model needs future values of 1 predictor (brent): one value of it for each of the 1 forecast date, 1 in all.',
    );
  });

  it('builds a template of the date column and the predictors, cells empty', () => {
    expect(templateCsv(INPUTS)).toBe(
      'date,brent,dubai,wti,brent_cracking_nw_europe\n' +
        '2018-10-01,,,,\n2018-11-01,,,,\n2018-12-01,,,,',
    );
  });

  it('adds the group column, filled in, for a grouped fit', () => {
    const nested = { ...INPUTS, predictors: ['brent'], group_column: 'country', group: 'Italy' };
    expect(templateCsv(nested).split('\n').slice(0, 2)).toEqual([
      'date,country,brent',
      '2018-10-01,Italy,',
    ]);
  });

  it('holds each predictor at its last value on every future date', () => {
    const rows = holdLastRows({ ...INPUTS, group_column: 'country', group: 'Italy' });
    expect(rows).toHaveLength(3);
    expect(rows[2]).toEqual({
      date: '2018-12-01',
      country: 'Italy',
      brent: 78.86,
      dubai: 77.02,
      wti: 70.21,
      brent_cracking_nw_europe: 4.04,
    });
  });

  it('refuses to hold values when a last value or the dates are unknown', () => {
    expect(holdLastBlockedReason(INPUTS)).toBeNull();
    expect(
      holdLastBlockedReason({ ...INPUTS, last_values: { ...INPUTS.last_values, wti: null } }),
    ).toContain('wti');
    expect(holdLastBlockedReason({ ...INPUTS, future_dates: [] })).toContain('Upload a file');
  });

  it('labels held values as a scenario, not a forecast of the predictors', () => {
    const note = heldScenarioNote('2018-09-01');
    expect(note).toContain('Scenario');
    expect(note).toContain('2018-09-01');
    expect(note).toContain('not a forecast of the predictors');
  });

  it('recognises the refusal for a model that reads predictors', () => {
    expect(
      isMissingPredictorsError(
        'This model uses exogenous predictors (brent), so it needs a future value of each one.',
      ),
    ).toBe(true);
    expect(isMissingPredictorsError('horizon must be > 0')).toBe(false);
  });
});

describe('history joining line', () => {
  it('is drawn only when history ends before the forecast starts', () => {
    const before = { ...RESULT, historical_dates: ['2021-12-01T00:00:00'], historical_values: [1] };
    const overlapping = { ...RESULT, historical_dates: ['2022-06-01T00:00:00'], historical_values: [1] };
    expect(historyLeadsIntoForecast(before)).toBe(true);
    expect(historyLeadsIntoForecast(overlapping)).toBe(false);
    expect(historyLeadsIntoForecast(RESULT)).toBe(false);
  });
});

describe('exports keep formula-like text as text', () => {
  it('prefixes a stored date that a spreadsheet would read as a formula', () => {
    const csv = forecastCsv({ ...RESULT, dates: ['=HYPERLINK("http://x","y")', '2022-02-01 00:00:00'] });
    const firstCell = csv.split('\n')[1];
    expect(firstCell.startsWith('"\'=HYPERLINK') || firstCell.startsWith("'=HYPERLINK")).toBe(true);
    expect(csv).toContain('2022-02-01');
  });

  it('prefixes a formula-like group in the template and leaves numbers alone', () => {
    const csv = templateCsv({ ...INPUTS, group_column: 'country', group: '@SUM(A1)' });
    expect(csv).toContain("'@SUM(A1)");
    expect(forecastCsv(RESULT)).toContain('-10');
    expect(forecastCsv(RESULT)).not.toContain("'-10");
  });
});

describe('a forecast that starts at the end of the training split', () => {
  const recorded: ForecastInputs = {
    ...INPUTS,
    predictors: ['brent', 'dubai'],
    last_values: { brent: 78.86, dubai: 77.02 },
    observed_end: '2018-11-01',
    recorded_values: {
      '2018-10-01': { brent: 80.5, dubai: 79.1 },
      '2018-11-01': { brent: 65.2, dubai: 64.4 },
    },
  };

  it('says which forecast dates the data already has, and where the fit ended', () => {
    const note = forecastOverlapNote(
      ['1958-08-01T00:00:00', '1958-09-01T00:00:00', '1958-10-01T00:00:00'],
      '1958-07-01',
      '1960-12-01',
    );
    expect(note).toContain('fitted on data ending 1958-07-01');
    expect(note).toContain('from 1958-08-01 to 1958-10-01 already have observed values');
    expect(note).toContain('the data runs to 1960-12-01');
    expect(note).toContain('choose a longer horizon to forecast past 1960-12-01');
  });

  it('names the dates that go beyond the data when the horizon reaches past it', () => {
    const note = forecastOverlapNote(['2018-10-01', '2018-11-01', '2018-12-01'], '2018-09-01', '2018-11-01');
    expect(note).toContain('from 2018-10-01 to 2018-11-01 already have observed values');
    expect(note).toContain('Only the dates after 2018-11-01 go beyond the data.');
  });

  it('says nothing when the forecast starts after the observed data', () => {
    expect(forecastOverlapNote(['2019-01-01'], '2018-12-01', '2018-12-01')).toBeNull();
    expect(forecastOverlapNote(['2019-01-01'], '2018-12-01', null)).toBeNull();
  });

  it('uses the values the file records, then holds the last recorded value', () => {
    expect(holdLastRows(recorded)).toEqual([
      { date: '2018-10-01', brent: 80.5, dubai: 79.1 },
      { date: '2018-11-01', brent: 65.2, dubai: 64.4 },
      { date: '2018-12-01', brent: 65.2, dubai: 64.4 },
    ]);
    expect(recordedThrough(recorded)).toBe('2018-11-01');
    expect(heldScenarioNote(recorded.last_date, recordedThrough(recorded))).toContain(
      'records through 2018-11-01, then is held at its last recorded value',
    );
  });

  it('fills the recorded values into the template and leaves the rest empty', () => {
    expect(templateCsv(recorded)).toBe(
      'date,brent,dubai\n2018-10-01,80.5,79.1\n2018-11-01,65.2,64.4\n2018-12-01,,',
    );
  });

  it('can hold a predictor with no fitted last value once the file records one', () => {
    const late = { ...recorded, last_values: { brent: null, dubai: 77.02 } };
    expect(holdLastBlockedReason(late)).toBeNull();
    const unknown = { ...recorded, recorded_values: {}, last_values: { brent: null, dubai: 1 } };
    expect(holdLastBlockedReason(unknown)).toContain('brent');
  });
});
