import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, waitFor, cleanup, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { StatisticalTestsPanel } from '../StatisticalTestsPanel';
import {
  categoryTileText,
  formatPValue,
  resolveGroupValue,
  stackedGroupsWarning,
} from '../statisticalTestsHelpers';

/**
 * The body the statistical-tests route answers with (StatisticalTestsResponse
 * in backend/api/routes/data.py): each summary row carries pass_count,
 * fail_count and total. The values are those of refinery_margins.csv run with
 * the default categories.
 */
const RESPONSE = {
  results: [
    { category: 'distribution', test: 'Shapiro-Wilk', statistic: 0.9312, p_value: 3.1e-12, result: 'x', interpretation: 'Not normally distributed', color: 'red' },
    { category: 'distribution', test: 'Skewness', statistic: 0.21, p_value: null, result: 'x', interpretation: 'Approximately symmetric', color: 'green' },
    { category: 'distribution', test: 'Kurtosis', statistic: 4.8, p_value: null, result: 'x', interpretation: 'Heavy tails', color: 'red' },
    { category: 'stationarity', test: 'ADF', statistic: -6.6474, p_value: 4.2e-9, result: 'x', interpretation: 'Series is stationary (no unit root)', color: 'green' },
    { category: 'stationarity', test: 'KPSS', statistic: 0.0483, p_value: 0.1, result: 'x', interpretation: 'Series is stationary', color: 'green' },
    { category: 'autocorrelation', test: 'Ljung-Box', statistic: 2910.2352, p_value: 0, result: 'x', interpretation: 'Significant autocorrelation detected at lag 12', color: 'red' },
  ],
  summary: [
    { category: 'distribution', color: 'red', pass_count: 1, fail_count: 2, total: 3 },
    { category: 'stationarity', color: 'green', pass_count: 2, fail_count: 0, total: 2 },
    { category: 'autocorrelation', color: 'red', pass_count: 0, fail_count: 1, total: 1 },
  ],
  vif_all: null,
};

const COLUMNS = [
  { value: 'refinery_kbd', label: 'refinery_kbd' },
  { value: 'brent', label: 'brent' },
];
const GROUPS = ['Algeria', 'Denmark', 'Germany'];

let bodies: Array<Record<string, unknown>> = [];

beforeEach(() => {
  bodies = [];
  vi.stubGlobal(
    'fetch',
    vi.fn((_url: string, init?: RequestInit) => {
      bodies.push(JSON.parse(String(init?.body ?? '{}')));
      return Promise.resolve(new Response(JSON.stringify(RESPONSE), { status: 200 }));
    }),
  );
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function runTests() {
  fireEvent.click(screen.getByRole('button', { name: 'Run Tests' }));
  await waitFor(() => expect(screen.getByTestId('stat-tests-tile-distribution')).toBeInTheDocument());
}

describe('StatisticalTestsPanel summary tiles', () => {
  it('print the pass count and total the route sends', async () => {
    render(<StatisticalTestsPanel fileId="f1" numericColumns={COLUMNS} />);
    await runTests();
    expect(screen.getByTestId('stat-tests-tile-distribution')).toHaveTextContent('1 of 3 pass');
    expect(screen.getByTestId('stat-tests-tile-stationarity')).toHaveTextContent('2 of 2 pass');
    expect(screen.getByTestId('stat-tests-tile-autocorrelation')).toHaveTextContent('0 of 1 pass');
    // No tile is left with a blank count.
    for (const row of RESPONSE.summary) {
      expect(screen.getByTestId(`stat-tests-tile-${row.category}`).textContent).not.toMatch(/(^|[^0-9])\/ ?pass/);
    }
  });

  it('prints a p-value below 0.0001 as "<0.0001", never 0.0000', async () => {
    render(<StatisticalTestsPanel fileId="f1" numericColumns={COLUMNS} />);
    await runTests();
    const adf = screen.getByText('ADF').closest('tr')!;
    expect(within(adf).getByText('<0.0001')).toBeInTheDocument();
    expect(screen.queryByText('0.0000')).not.toBeInTheDocument();
    expect(within(screen.getByText('KPSS').closest('tr')!).getByText('0.1000')).toBeInTheDocument();
  });
});

describe('StatisticalTestsPanel on grouped data', () => {
  const panel = () => (
    <StatisticalTestsPanel fileId="f1" numericColumns={COLUMNS} groupColumn="country" availableGroups={GROUPS} />
  );

  it('starts on the first group and sends it with the run', async () => {
    render(panel());
    const select = screen.getByRole('combobox', { name: 'Group' }) as HTMLSelectElement;
    expect(select.value).toBe('Algeria');
    expect(screen.queryByTestId('stat-tests-stacked-warning')).not.toBeInTheDocument();
    await runTests();
    expect(bodies[0]).toMatchObject({ group_col: 'country', group_val: 'Algeria' });
    expect(screen.queryByTestId('stat-tests-stacked-warning')).not.toBeInTheDocument();
  });

  it('keeps the stacked option and warns while stationarity or autocorrelation is on', async () => {
    render(panel());
    const select = screen.getByRole('combobox', { name: 'Group' });
    fireEvent.change(select, { target: { value: '' } });
    const warning = screen.getByTestId('stat-tests-stacked-warning');
    expect(warning).toHaveTextContent('all 3 groups stacked in one series are not valid');
    await runTests();
    expect(bodies[0]).not.toHaveProperty('group_val');
    expect(screen.getByTestId('stat-tests-stacked-warning')).toBeInTheDocument();
    // The stacked results stay flagged after the select moves to a group.
    fireEvent.change(select, { target: { value: 'Denmark' } });
    expect(screen.getByTestId('stat-tests-stacked-warning')).toBeInTheDocument();
  });

  it('does not warn for the stacked option when only distribution tests are on', () => {
    render(panel());
    fireEvent.change(screen.getByRole('combobox', { name: 'Group' }), { target: { value: '' } });
    fireEvent.click(screen.getByRole('button', { name: 'Stationarity' }));
    fireEvent.click(screen.getByRole('button', { name: 'Autocorrelation' }));
    expect(screen.queryByTestId('stat-tests-stacked-warning')).not.toBeInTheDocument();
  });
});

describe('statistical tests helpers', () => {
  it('formatPValue', () => {
    expect(formatPValue(0)).toBe('<0.0001');
    expect(formatPValue(0.00009)).toBe('<0.0001');
    expect(formatPValue(0.0001)).toBe('0.0001');
    expect(formatPValue(0.0432)).toBe('0.0432');
    expect(formatPValue(null)).toBe('--');
  });

  it('categoryTileText', () => {
    expect(categoryTileText({ pass_count: 1, total: 3 })).toBe('1 of 3 pass');
  });

  it('resolveGroupValue', () => {
    expect(resolveGroupValue(null, 'country', GROUPS)).toBe('Algeria');
    expect(resolveGroupValue('', 'country', GROUPS)).toBe('');
    expect(resolveGroupValue(null, null, GROUPS)).toBe('');
    expect(resolveGroupValue(null, 'country', [])).toBe('');
  });

  it('stackedGroupsWarning', () => {
    const base = { groupColumn: 'country', nGroups: 10, groupVal: '' };
    expect(stackedGroupsWarning({ ...base, categories: ['distribution', 'relationship'] })).toBeNull();
    expect(stackedGroupsWarning({ ...base, categories: ['stationarity'] })).toMatch(/^Stationarity tests on all 10 groups/);
    expect(stackedGroupsWarning({ ...base, groupVal: 'Denmark', categories: ['stationarity'] })).toBeNull();
    expect(stackedGroupsWarning({ ...base, nGroups: 1, categories: ['stationarity'] })).toBeNull();
    expect(stackedGroupsWarning({ ...base, groupColumn: null, categories: ['autocorrelation'] })).toBeNull();
  });
});
