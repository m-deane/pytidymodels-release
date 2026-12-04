/**
 * The run a result came from and the builder: a run is submitted with the
 * builder's state, and the hub pipeline says "Builder draft" once the builder
 * no longer holds what the open run was submitted with.
 *
 * The stores and the pipeline are real. Only the network is replaced.
 */

import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, cleanup, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';

import { WorkflowPipeline } from '../../../preview-orbital/pipeline/WorkflowPipeline';
import { executeWorkflow, type GenerationConfig } from '../../../services/workflowExecutionService';
import { useResultsStore, type WorkflowResult } from '../../../store/resultsStore';
import { resetRunIdentities, useRunIdentityStore } from '../../../store/runIdentityStore';
import { useWorkflowStore } from '../../../store/workflowStore';
import { builderStateOf } from '../builderState';

let requests: string[] = [];
let bodies: Record<string, unknown> = {};
let storedBuilderState: unknown = null;

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

function openRun(jobId: string): void {
  const result = {
    id: jobId,
    jobId,
    name: 'Run',
    timestamp: new Date('2026-11-15T14:43:24Z'),
    outputs: [],
    coefficients: [],
    stats: [],
    modelStats: [],
    config: { metrics: ['rmse'] },
  } as unknown as WorkflowResult;
  useResultsStore.setState({ results: [result], activeResultId: jobId, hydrated: true });
}

beforeEach(() => {
  cleanup();
  requests = [];
  bodies = {};
  storedBuilderState = null;
  resetRunIdentities();
  useResultsStore.setState({ results: [], activeResultId: null, hydrated: true });
  useWorkflowStore.getState().resetWorkflowForNewData(true);
  useWorkflowStore.setState({ files: [] });
  useWorkflowStore.getState().setDataConfig({ selectedFileId: 'file-1' });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://localhost');
      const path = url.pathname.replace(/^\/api/, '');
      requests.push(path);
      if (init?.body) bodies[path] = JSON.parse(String(init.body));
      if (path === '/health') return json(200, { status: 'ok' });
      if (path === '/workflow/validate') return json(200, { valid: true, errors: [], warnings: [] });
      if (path === '/workflow/run') return json(422, { detail: 'The run was refused.' });
      if (path === '/experiments/runs/job-1/config') {
        return json(200, {
          job_id: 'job-1',
          data_file_id: 'file-1',
          data_file_name: 'margins.csv',
          data_file_available: true,
          config: null,
          builder_state: storedBuilderState,
        });
      }
      return json(404, { detail: 'Not found.' });
    }),
  );
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('submitting a run', () => {
  it('sends the builder state with the run', async () => {
    const state = useWorkflowStore.getState();
    const config = {
      dataConfig: { ...state.dataConfig, outcomeColumn: 'y', dateColumn: 'date' },
      recipes: [{ id: 'r1', name: 'Base', formula: 'y ~ x1', steps: [] }],
      models: [{ id: 'm1', name: 'Linear', type: 'linear_reg', engine: 'sklearn', params: [], enabled: true }],
      workflowSetConfig: state.workflowSetConfig,
      cvConfig: state.cvConfig,
      timeSeriesSplitConfig: state.timeSeriesSplitConfig,
      parsedData: null,
      fileId: 'file-1',
    } as unknown as GenerationConfig;

    await executeWorkflow(config).catch(() => undefined);
    expect(requests).toContain('/workflow/run');
    const sent = bodies['/workflow/run'] as { builder_state?: Record<string, unknown>; data_file_id?: string };
    expect(sent.data_file_id).toBe('file-1');
    expect(sent.builder_state).toEqual(builderStateOf(config as unknown as Record<string, unknown>));
    expect(sent.builder_state).not.toHaveProperty('parsedData');
  });
});

describe('hub pipeline against the open run', () => {
  it('says nothing with no open run or while the builder still holds the run', async () => {
    const { unmount } = render(<WorkflowPipeline />);
    expect(screen.queryByTestId('pipeline-builder-draft')).not.toBeInTheDocument();
    unmount();

    storedBuilderState = builderStateOf(useWorkflowStore.getState() as unknown as Record<string, unknown>);
    openRun('job-1');
    render(<WorkflowPipeline />);
    await waitFor(() => expect(useRunIdentityStore.getState().settings['job-1']).toBeDefined());
    expect(screen.queryByTestId('pipeline-builder-draft')).not.toBeInTheDocument();
  });

  it('labels the pipeline "Builder draft" once the builder differs from the open run', async () => {
    storedBuilderState = builderStateOf(useWorkflowStore.getState() as unknown as Record<string, unknown>);
    openRun('job-1');
    render(<WorkflowPipeline />);
    await waitFor(() => expect(useRunIdentityStore.getState().settings['job-1']).toBeDefined());
    expect(screen.queryByTestId('pipeline-builder-draft')).not.toBeInTheDocument();

    act(() => {
      const recipes = useWorkflowStore.getState().recipes;
      useWorkflowStore.getState().setRecipes([
        ...recipes,
        { id: 'extra', name: 'Extra', formula: 'y ~ x2', steps: [] } as never,
      ]);
    });
    const tag = await screen.findByTestId('pipeline-builder-draft');
    expect(tag).toHaveTextContent(/^Builder draft/);
    expect(tag).toHaveTextContent('these stages describe the builder, not the results on screen');
    // The settings were asked for once.
    expect(requests.filter((r) => r === '/experiments/runs/job-1/config')).toHaveLength(1);
  });

  it('labels the pipeline when the builder is on another dataset than an older run', async () => {
    storedBuilderState = null;
    openRun('job-1');
    render(<WorkflowPipeline />);
    await waitFor(() => expect(useRunIdentityStore.getState().settings['job-1']).toBeDefined());
    expect(screen.queryByTestId('pipeline-builder-draft')).not.toBeInTheDocument();
    act(() => useWorkflowStore.getState().setDataConfig({ selectedFileId: 'file-2' }));
    expect(await screen.findByTestId('pipeline-builder-draft')).toBeInTheDocument();
  });
});
