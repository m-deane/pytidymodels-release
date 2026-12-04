import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import React from 'react';
import { render, screen, fireEvent, within, cleanup, waitFor, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { MethodResult, RunFeatureSelectionResponse } from '../../../api/featureSelection';

vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: () => React.createElement('div', { 'data-testid': 'plotly-chart' }),
}));

import FeatureSelectionPage from '../FeatureSelectionPage';
import { useFeatureSelectionStore } from '../featureSelectionStore';
import { countCancelled, countStatuses, newRunId } from '../helpers';

function mk(partial: Partial<MethodResult> & Pick<MethodResult, 'step' | 'status'>): MethodResult {
  return {
    error: null,
    kept: [],
    dropped: [],
    scores: {},
    score_label: null,
    elapsed_seconds: 1.5,
    warnings: [],
    code: '',
    ...partial,
  };
}

const CANCELLED_RUN: RunFeatureSelectionResponse = {
  file_id: 'f1',
  outcome: 'y',
  n_rows_used: 300,
  candidate_columns: ['x1', 'x2'],
  results: [
    mk({ step: 'step_fast', status: 'ok', kept: ['x1'], dropped: ['x2'] }),
    mk({ step: 'step_slow', status: 'cancelled', error: 'Cancelled before it finished.' }),
  ],
  consensus: [],
  cancelled: true,
  warnings: [],
};

/** The outcome y and two numeric predictors, so the run has candidates. */
const EDA_COLUMNS = ['y', 'x1', 'x2'].map((name) => ({
  name,
  dtype: 'float64',
  role: 'numeric',
  n_missing: 0,
  pct_missing: 0,
  n_unique: 300,
  mean: 0,
  std: 1,
  min: -2,
  max: 2,
  skew: 0,
  histogram: null,
}));

interface Call {
  url: string;
  method: string;
  body: Record<string, unknown> | null;
}

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

/** fetch stand-in: the run request stays open until the test settles it. */
function installFetch(cancelStatus = 200) {
  const calls: Call[] = [];
  let settleRun: (response: Response) => void = () => {};
  const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? 'GET';
    calls.push({ url, method, body: typeof init?.body === 'string' ? JSON.parse(init.body) : null });
    if (url.endsWith('/feature-selection/run')) {
      return new Promise<Response>((resolve) => {
        settleRun = resolve;
      });
    }
    if (url.endsWith('/cancel')) {
      return Promise.resolve(
        cancelStatus === 200
          ? jsonResponse(200, { cancelling: true })
          : jsonResponse(cancelStatus, { detail: 'No feature-selection run in progress with this id.' }),
      );
    }
    if (url.includes('/feature-selection/eda/')) {
      return Promise.resolve(jsonResponse(200, { rows: 300, columns: EDA_COLUMNS, correlation: null, vif: null, warnings: [] }));
    }
    return Promise.resolve(jsonResponse(200, []));
  });
  vi.stubGlobal('fetch', fetchMock);
  return { calls, settleRun: (response: Response) => settleRun(response) };
}

function readyToRun() {
  useFeatureSelectionStore.setState({
    outcome: 'y',
    selectedMethods: [
      { step: 'step_fast', params: {} },
      { step: 'step_slow', params: {} },
    ],
  });
}

async function startRun() {
  render(<FeatureSelectionPage />);
  await act(async () => {
    fireEvent.click(screen.getByTestId('fs-run'));
  });
}

beforeEach(() => {
  useFeatureSelectionStore.getState().resetAll();
  readyToRun();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('Feature Selection cancel control', () => {
  it('shows Cancel only while a run is in flight', async () => {
    const api = installFetch();
    useFeatureSelectionStore.setState({ fileId: null });
    render(<FeatureSelectionPage />);
    expect(screen.queryByTestId('fs-cancel')).toBeNull();
    cleanup();

    useFeatureSelectionStore.setState({ fileId: 'f1', edaLoading: false });
    await startRun();
    const cancel = screen.getByRole('button', { name: 'Cancel the running feature selection' });
    expect(cancel).toBe(screen.getByTestId('fs-cancel'));
    expect(cancel).toHaveClass('shell-hit');
    expect(cancel).not.toBeDisabled();

    await act(async () => {
      api.settleRun(jsonResponse(200, { ...CANCELLED_RUN, cancelled: false, results: [CANCELLED_RUN.results[0]] }));
    });
    await waitFor(() => expect(screen.queryByTestId('fs-cancel')).toBeNull());
  });

  it('calls the cancel route with the id the run was sent with, then renders the cancelled rows', async () => {
    const api = installFetch();
    useFeatureSelectionStore.setState({ fileId: 'f1', edaLoading: false });
    await startRun();

    const runCall = api.calls.find((c) => c.url.endsWith('/feature-selection/run'))!;
    const runId = runCall.body!.run_id as string;
    expect(runId).toMatch(/^[A-Za-z0-9_-]{8,64}$/);
    expect(useFeatureSelectionStore.getState().runId).toBe(runId);

    await act(async () => {
      fireEvent.click(screen.getByTestId('fs-cancel'));
    });
    const cancelCall = api.calls.find((c) => c.url.endsWith('/cancel'))!;
    expect(cancelCall.method).toBe('POST');
    expect(cancelCall.url).toBe(`/api/feature-selection/run/${runId}/cancel`);

    // Pending state: the button is disabled and says so until the run returns.
    const cancel = screen.getByTestId('fs-cancel');
    expect(cancel).toBeDisabled();
    expect(cancel).toHaveTextContent('Cancelling...');
    expect(screen.getAllByText('cancelling')).toHaveLength(2);

    await act(async () => {
      api.settleRun(jsonResponse(200, CANCELLED_RUN));
    });
    await waitFor(() => expect(screen.getByTestId('fs-results-table')).toBeInTheDocument());

    const slowRow = within(screen.getByTestId('fs-results-table')).getByText('step_slow').closest('tr')!;
    expect(within(slowRow).getByText('Cancelled')).toBeInTheDocument();
    expect(within(slowRow).getByText('Cancelled before it finished.')).toBeInTheDocument();
    expect(within(slowRow).getAllByRole('cell')[2]).toHaveTextContent('-');
    const fastRow = within(screen.getByTestId('fs-results-table')).getByText('step_fast').closest('tr')!;
    expect(within(fastRow).getByText('ok')).toBeInTheDocument();
    expect(within(fastRow).getAllByRole('cell')[2]).toHaveTextContent('1');
    expect(screen.getByRole('status')).toHaveTextContent('The run was cancelled.');
    expect(screen.getByText('1 cancelled')).toBeInTheDocument();

    // The page is ready for a new run straight away.
    expect(screen.queryByTestId('fs-cancel')).toBeNull();
    expect(screen.getByTestId('fs-run')).not.toBeDisabled();
    expect(screen.getByTestId('fs-run')).toHaveTextContent('Run 2 methods');
    const s = useFeatureSelectionStore.getState();
    expect(s.running).toBe(false);
    expect(s.cancelling).toBe(false);
    expect(s.runId).toBeNull();
  });

  it('reports a failed cancel request and lets the user try again', async () => {
    installFetch(404);
    useFeatureSelectionStore.setState({ fileId: 'f1', edaLoading: false });
    await startRun();
    await act(async () => {
      fireEvent.click(screen.getByTestId('fs-cancel'));
    });
    await waitFor(() =>
      expect(screen.getByRole('alert')).toHaveTextContent(
        'Could not cancel the run: No feature-selection run in progress with this id.',
      ),
    );
    expect(screen.getByTestId('fs-cancel')).not.toBeDisabled();
  });

  it('shows the server message when both run slots are busy', async () => {
    const api = installFetch();
    useFeatureSelectionStore.setState({ fileId: 'f1', edaLoading: false });
    await startRun();
    const detail =
      'Two feature-selection runs are still in progress on this server. A run can be cancelled from the page that started it.';
    await act(async () => {
      api.settleRun(jsonResponse(429, { detail }));
    });
    await waitFor(() => expect(screen.getByText(`Run failed: ${detail}`)).toBeInTheDocument());
    expect(screen.queryByTestId('fs-cancel')).toBeNull();
  });
});

describe('cancel helpers', () => {
  it('counts cancelled methods apart from ok, error and skipped', () => {
    expect(countStatuses(CANCELLED_RUN.results)).toEqual({ ok: 1, error: 0, skipped: 0 });
    expect(countCancelled(CANCELLED_RUN.results)).toBe(1);
  });

  it('makes a distinct id the server accepts for every run', () => {
    const a = newRunId();
    const b = newRunId();
    expect(a).toMatch(/^[0-9a-f]{32}$/);
    expect(a).not.toBe(b);
  });
});
