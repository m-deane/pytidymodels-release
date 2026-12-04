/**
 * SignificancePanel: pickers come from the run, the request carries what was
 * picked, and the backend's answer (a result or a refusal) is what is shown.
 *
 * The payloads are the backend's responses for the nested refinery run
 * (Algeria and Denmark, linear_reg and rand_forest) and the options of a
 * standard run with an ARIMA model; the fetch layer is the only thing stubbed.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';

import { SignificancePanel } from '../SignificancePanel';
import { defaultHorizon } from '../significanceHelpers';

const LINEAR = 'formula_1_linear_reg | linear_reg';
const FOREST = 'formula_1_rand_forest | rand_forest';

const NESTED_OPTIONS = {
  models: [
    { model_id: LINEAR, model_type: 'linear_reg', forecast_kind: 'row', n_test: { Algeria: 38, Denmark: 39 } },
    { model_id: FOREST, model_type: 'rand_forest', forecast_kind: 'row', n_test: { Algeria: 38, Denmark: 39 } },
  ],
  groups: ['Algeria', 'Denmark'],
  group_required: true,
};

const STANDARD_OPTIONS = {
  models: [
    { model_id: 'formula_1_linear_reg', model_type: 'linear_reg', forecast_kind: 'row', n_test: { '': 39 } },
    { model_id: 'formula_1_rand_forest', model_type: 'rand_forest', forecast_kind: 'row', n_test: { '': 39 } },
    { model_id: 'formula_1_arima_reg', model_type: 'arima_reg', forecast_kind: 'window', n_test: { '': 39 } },
  ],
  groups: [],
  group_required: false,
};

const DENMARK_H1 = {
  model_a: LINEAR,
  model_b: FOREST,
  group: 'Denmark',
  h: 1,
  default_h: 1,
  forecast_kinds: { [LINEAR]: 'row', [FOREST]: 'row' },
  loss: 'squared',
  hln: true,
  alternative: 'two-sided',
  alpha: 0.05,
  statistic: 1.0103984498887284,
  p_value: 0.3186951544480685,
  n: 39,
  mean_loss_a: 221.81948617173396,
  mean_loss_b: 173.72044272872031,
  mean_loss_diff: 48.099043443013656,
  lower_loss_model: FOREST,
  significant: false,
  paired_on: 'date',
  split: 'test',
  reading:
    'No significant difference at 5% (p = 0.319) on these 39 test predictions. formula_1_rand_forest | rand_forest has the lower mean squared error, but the gap could be chance.',
};

const DENMARK_H6 = {
  ...DENMARK_H1,
  h: 6,
  statistic: 2.119428855656471,
  p_value: 0.04064545564849231,
  significant: true,
  reading:
    'formula_1_rand_forest | rand_forest is significantly more accurate than formula_1_linear_reg | linear_reg at 5% (p = 0.041) on these 39 test predictions.',
};

type Reply = { status: number; body: unknown };

function json({ status, body }: Reply): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

/** Stub fetch: the options route answers `options`; the test route answers via `test`. */
function stubFetch(options: Reply, test: (url: URL) => Reply = () => ({ status: 500, body: {} })) {
  const calls: URL[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input), 'http://localhost');
    calls.push(url);
    return json(url.pathname.endsWith('/diebold-mariano/options') ? options : test(url));
  });
  vi.stubGlobal('fetch', fetchMock);
  return { calls, testCalls: () => calls.filter((u) => u.pathname.endsWith('/diebold-mariano')) };
}

function optionLabels(select: HTMLElement): string[] {
  return within(select)
    .getAllByRole('option')
    .map((o) => o.textContent ?? '');
}

describe('SignificancePanel', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('lists the run\'s models and groups in the pickers', async () => {
    const { calls } = stubFetch({ status: 200, body: NESTED_OPTIONS });
    render(<SignificancePanel jobId="job-1" />);

    const modelA = await screen.findByLabelText('Model A');
    const modelB = screen.getByLabelText('Model B');
    expect(optionLabels(modelA)).toEqual([LINEAR, FOREST]);
    expect(optionLabels(modelB)).toEqual([LINEAR, FOREST]);
    expect(modelA).toHaveValue(LINEAR);
    expect(modelB).toHaveValue(FOREST);
    expect(optionLabels(screen.getByLabelText('Group'))).toEqual(['Algeria', 'Denmark']);
    expect(screen.getByLabelText('Horizon (h)')).toHaveValue(1);
    expect(screen.getByLabelText('Loss')).toHaveValue('squared');
    expect(screen.getByText(/groups are never pooled/)).toBeInTheDocument();
    expect(calls[0].pathname).toBe('/api/results/job-1/diebold-mariano/options');
    // Nothing is tested, and no number is shown, until the user asks.
    expect(screen.queryByTestId('significance-result')).not.toBeInTheDocument();
    expect(calls).toHaveLength(1);
  });

  it('sends the chosen models, group, h and loss, and shows the result', async () => {
    const { testCalls } = stubFetch({ status: 200, body: NESTED_OPTIONS }, (url) => ({
      status: 200,
      body: url.searchParams.get('h') === '6' ? DENMARK_H6 : DENMARK_H1,
    }));
    render(<SignificancePanel jobId="job-1" />);

    fireEvent.change(await screen.findByLabelText('Group'), { target: { value: 'Denmark' } });
    fireEvent.click(screen.getByRole('button', { name: 'Run test' }));

    expect(await screen.findByTestId('significance-reading')).toHaveTextContent(
      'No significant difference at 5% (p = 0.319) on these 39 test predictions.',
    );
    expect(screen.getByTestId('significance-statistic')).toHaveTextContent('1.0104');
    expect(screen.getByTestId('significance-p-value')).toHaveTextContent('0.3187');
    expect(screen.getByTestId('significance-lower-loss')).toHaveTextContent(FOREST);
    expect(screen.getByTestId('significance-n')).toHaveTextContent('39');

    let params = testCalls()[0].searchParams;
    expect(testCalls()[0].pathname).toBe('/api/results/job-1/diebold-mariano');
    expect(Object.fromEntries(params)).toEqual({
      model_a: LINEAR,
      model_b: FOREST,
      group: 'Denmark',
      h: '1',
      loss: 'squared',
    });

    // A changed input clears the shown result; the next run carries the new h.
    fireEvent.change(screen.getByLabelText('Horizon (h)'), { target: { value: '6' } });
    expect(screen.queryByTestId('significance-result')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Run test' }));

    expect(await screen.findByTestId('significance-reading')).toHaveTextContent(
      'is significantly more accurate than',
    );
    expect(screen.getByTestId('significance-statistic')).toHaveTextContent('2.1194');
    expect(screen.getByTestId('significance-p-value')).toHaveTextContent('0.0406');
    params = testCalls()[1].searchParams;
    expect(params.get('h')).toBe('6');
    expect(params.get('group')).toBe('Denmark');
  });

  it('shows the overlap note a window-forecast pair carries', async () => {
    const note = 'formula_1_arima_reg forecasts the whole test window from the end of training, so its errors overlap.';
    stubFetch({ status: 200, body: NESTED_OPTIONS }, () => ({
      status: 200,
      body: { ...DENMARK_H1, overlap_note: note },
    }));
    render(<SignificancePanel jobId="job-1" />);
    fireEvent.change(await screen.findByLabelText('Group'), { target: { value: 'Denmark' } });
    fireEvent.click(screen.getByRole('button', { name: 'Run test' }));
    expect(await screen.findByTestId('significance-overlap-note')).toHaveTextContent(note);
  });

  it('shows no overlap note for row-by-row models', async () => {
    stubFetch({ status: 200, body: NESTED_OPTIONS }, () => ({ status: 200, body: DENMARK_H1 }));
    render(<SignificancePanel jobId="job-1" />);
    fireEvent.change(await screen.findByLabelText('Group'), { target: { value: 'Denmark' } });
    fireEvent.click(screen.getByRole('button', { name: 'Run test' }));
    await screen.findByTestId('significance-reading');
    expect(screen.queryByTestId('significance-overlap-note')).not.toBeInTheDocument();
  });

  it('shows the backend refusal instead of a number', async () => {
    const detail =
      'Not enough test rows for this h: h = 39 needs at least 78 paired test predictions and this pair has 39. Lower h or use a longer test window.';
    const { testCalls } = stubFetch({ status: 200, body: STANDARD_OPTIONS }, () => ({
      status: 422,
      body: { detail },
    }));
    render(<SignificancePanel jobId="job-2" />);

    // No Group picker on a run without groups.
    fireEvent.change(await screen.findByLabelText('Model A'), {
      target: { value: 'formula_1_arima_reg' },
    });
    expect(screen.queryByLabelText('Group')).not.toBeInTheDocument();
    // ARIMA forecasts the whole window: h still defaults to 1, and the hint
    // says a larger h (up to half the 39 pairs) is the more conservative test.
    fireEvent.change(screen.getByLabelText('Horizon (h)'), { target: { value: '39' } });
    expect(screen.getByText(/errors overlap and at h = 1 the p-value may be too small/)).toBeInTheDocument();
    expect(screen.getByText(/up to 19/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Run test' }));
    const refusal = await screen.findByTestId('significance-refusal');
    expect(refusal).toHaveTextContent(detail);
    expect(refusal).toHaveAttribute('role', 'alert');
    expect(screen.queryByTestId('significance-result')).not.toBeInTheDocument();
    expect(screen.queryByTestId('significance-statistic')).not.toBeInTheDocument();
    expect(testCalls()[0].searchParams.get('h')).toBe('39');
    expect(testCalls()[0].searchParams.has('group')).toBe(false);
  });

  it('does not send a request for the same model twice or an invalid h', async () => {
    const { testCalls } = stubFetch({ status: 200, body: NESTED_OPTIONS });
    render(<SignificancePanel jobId="job-1" />);

    fireEvent.change(await screen.findByLabelText('Model B'), { target: { value: LINEAR } });
    const run = screen.getByRole('button', { name: 'Run test' });
    expect(run).toBeDisabled();
    expect(screen.getByText('Choose two different models to compare.')).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Model B'), { target: { value: FOREST } });
    fireEvent.change(screen.getByLabelText('Horizon (h)'), { target: { value: '0' } });
    expect(run).toBeDisabled();
    expect(screen.getByText('h must be a whole number of 1 or more.')).toBeInTheDocument();
    expect(testCalls()).toHaveLength(0);
  });

  it('says what is missing when the run has fewer than two models', async () => {
    stubFetch({
      status: 200,
      body: { models: [NESTED_OPTIONS.models[0]], groups: [], group_required: false },
    });
    render(<SignificancePanel jobId="job-3" />);
    expect(await screen.findByTestId('significance-empty')).toHaveTextContent(
      'this run has one model with test predictions',
    );
    expect(screen.queryByRole('button', { name: 'Run test' })).not.toBeInTheDocument();
  });

  it('shows a loading state, then the error when the options cannot be loaded', async () => {
    stubFetch({ status: 404, body: { detail: 'Results not found for job job-4' } });
    render(<SignificancePanel jobId="job-4" />);
    expect(screen.getByRole('status')).toHaveTextContent('Loading the models of this run');
    await waitFor(() =>
      expect(screen.getByRole('alert')).toHaveTextContent('Results not found for job job-4'),
    );
  });
});

describe('defaultHorizon', () => {
  const [linear, forest, arima] = STANDARD_OPTIONS.models as Parameters<typeof defaultHorizon>[0][];

  it('is 1 when both models predict each test row', () => {
    expect(defaultHorizon(linear, forest, '')).toBe(1);
  });

  it('is 1 when either model forecasts the window (2h pairs are needed)', () => {
    expect(defaultHorizon(arima, linear, '')).toBe(1);
    expect(defaultHorizon(linear, arima, '')).toBe(1);
  });
});
