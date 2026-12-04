/**
 * RC-A (redesign deferral 2) — ReconcileTab conditional surface / empty-state.
 *
 * Reconciliation only applies to a *hierarchical / grouped* forecast: the
 * result must be server-backed (it round-trips by job_id) AND carry ≥2 distinct
 * groups (a hierarchy of series that rolls up to a total). This suite pins the
 * gate so a flat or imported run renders an explanatory empty-state instead of
 * the interactive panel, while a grouped/nested run surfaces the panel.
 *
 * The detection is shape-only — these fixtures pass the REAL `WorkflowResult`
 * fields the detector reads (jobId / groupColumns / filterOptions.groups /
 * outputs[].group); no data is fabricated by the component.
 */
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { render, screen, cleanup } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { WorkflowResult } from '../../../types/modelResults';

// Stub the panel so we can assert *whether* it is surfaced without mounting its
// API-driven internals. A stable testid stands in for the real panel.
vi.mock('../../../components/dashboard/reconcile/ReconcilePanel', () => ({
  ReconcilePanel: () => <div data-testid="reconcile-panel">panel</div>,
}));

// Controllable store mock supporting the selector form the component uses:
//   useResultsStore((s) => s.results)
//   useResultsStore((s) => s.getActiveResult())
let storeResults: WorkflowResult[] = [];
let activeResultId: string | null = null;

vi.mock('../../../store/resultsStore', () => ({
  useResultsStore: <T,>(selector: (s: unknown) => T): T =>
    selector({
      results: storeResults,
      activeResultId,
      getActiveResult: () => storeResults.find((r) => r.id === activeResultId),
    }),
}));

import { ReconcileTab } from '../ReconcileTab';

function makeResult(over: Partial<WorkflowResult>): WorkflowResult {
  return {
    id: 'r1',
    name: 'Run 1',
    timestamp: new Date(),
    outputs: [],
    coefficients: [],
    stats: [],
    modelStats: [],
    config: { cvFolds: 0, tuningMethod: 'none', metrics: [] },
    filterOptions: {
      workflows: [],
      groups: [],
      models: [],
      modelTypes: [],
      modelGroups: [],
      splits: [],
    },
    ...over,
  } as WorkflowResult;
}

describe('RC-A: ReconcileTab conditional surface', () => {
  beforeEach(() => {
    storeResults = [];
    activeResultId = null;
  });
  afterEach(() => cleanup());

  it('shows the empty-state when there are no results at all', () => {
    render(<ReconcileTab />);
    expect(screen.queryByTestId('reconcile-panel')).toBeNull();
    expect(screen.getByRole('heading', { name: 'No run loaded' })).toBeInTheDocument();
    expect(screen.getByText(/reconciles the forecasts of a run fitted per group/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Go to Build & Execute' })).toBeInTheDocument();
  });

  it('shows the empty-state for a server-backed but FLAT (single-series) run', () => {
    const flat = makeResult({
      id: 'flat',
      jobId: 'job-flat',
      // no groupColumns, no filterOptions.groups, outputs carry no group
      outputs: [{ actuals: 1, fitted: 1, residuals: 0, model_id: 'm', model: 'm', wflow_id: 'w', split: 'test' }],
    });
    storeResults = [flat];
    activeResultId = 'flat';

    render(<ReconcileTab />);
    expect(screen.queryByTestId('reconcile-panel')).toBeNull();
    expect(screen.getByText(/single-series \(flat\) forecasts/i)).toBeInTheDocument();
  });

  it('shows the import-specific empty-state when results are imported (no jobId) even if grouped', () => {
    const imported = makeResult({
      id: 'imp',
      isImported: true,
      // grouped shape but NOT server-backed → cannot reconcile
      groupColumns: ['region'],
      filterOptions: {
        workflows: [], groups: ['north', 'south'], models: [], modelTypes: [],
        modelGroups: [], splits: [],
      },
    });
    storeResults = [imported];
    activeResultId = 'imp';

    render(<ReconcileTab />);
    expect(screen.queryByTestId('reconcile-panel')).toBeNull();
    expect(screen.getByText(/imported from a file/i)).toBeInTheDocument();
  });

  it('surfaces the panel for a server-backed hierarchical run (groups via filterOptions)', () => {
    const nested = makeResult({
      id: 'nested',
      jobId: 'job-nested',
      filterOptions: {
        workflows: [], groups: ['north', 'south'], models: [], modelTypes: [],
        modelGroups: [], splits: [],
      },
    });
    storeResults = [nested];
    activeResultId = 'nested';

    render(<ReconcileTab />);
    expect(screen.getByTestId('reconcile-panel')).toBeInTheDocument();
  });

  it('surfaces the panel when groups come from distinct output rows', () => {
    const nested = makeResult({
      id: 'nested2',
      jobId: 'job-nested2',
      outputs: [
        { actuals: 1, fitted: 1, residuals: 0, model_id: 'm', model: 'm', wflow_id: 'w', split: 'test', group: 'A' },
        { actuals: 2, fitted: 2, residuals: 0, model_id: 'm', model: 'm', wflow_id: 'w', split: 'test', group: 'B' },
      ],
    });
    storeResults = [nested];
    activeResultId = 'nested2';

    render(<ReconcileTab />);
    expect(screen.getByTestId('reconcile-panel')).toBeInTheDocument();
  });

  it('surfaces the panel when the active result is flat but another server-backed run is hierarchical', () => {
    const flat = makeResult({ id: 'flat', jobId: 'job-flat' });
    const nested = makeResult({
      id: 'nested',
      jobId: 'job-nested',
      groupColumns: ['region', 'store'],
    });
    storeResults = [flat, nested];
    activeResultId = 'flat'; // active is flat, but the picker has a valid candidate

    render(<ReconcileTab />);
    expect(screen.getByTestId('reconcile-panel')).toBeInTheDocument();
  });
});
