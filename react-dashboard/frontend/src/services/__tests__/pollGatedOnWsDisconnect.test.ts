/**
 * QW-11 + C9(b) regression: executeWorkflow's status-poll fallback is gated on
 * the WebSocket connection state, and a cancellation (WS or polled) rejects the
 * run with the shared WORKFLOW_CANCELLED_MESSAGE sentinel.
 *
 *   - WS connected    → the poll loop idles at the slow safety backstop; it does
 *                       NOT fast-poll getJobStatus.
 *   - WS disconnected → getJobStatus is polled at the normal cadence and the run
 *                       resolves on `completed`.
 *   - onCancelled (WS)      → the run rejects with WORKFLOW_CANCELLED_MESSAGE.
 *   - polled status cancelled → the run rejects with WORKFLOW_CANCELLED_MESSAGE.
 *
 * A fresh equivalent of the main-checkout reference test; only the external
 * apiClient I/O is mocked. The real executeWorkflow orchestration runs.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

type MonitorCallbacks = {
  onProgress?: (progress: number, message: string) => void;
  onWorkflowStart?: (workflow: string, index: number, total: number) => void;
  onWorkflowComplete?: (workflow: string, index: number, total: number) => void;
  onComplete?: (summary: Record<string, unknown>) => void;
  onError?: (error: string) => void;
  onCancelled?: () => void;
  onHeartbeat?: () => void;
  onConnectionChange?: (connected: boolean) => void;
};

let capturedCallbacks: MonitorCallbacks | null = null;
const getJobStatusMock = vi.fn();
const wsCleanupMock = vi.fn();

vi.mock('../apiClient', () => {
  const apiClient = {
    resetAvailabilityCache: vi.fn(),
    isBackendAvailable: vi.fn().mockResolvedValue(true),
    validateWorkflow: vi.fn().mockResolvedValue({ valid: true, errors: [], warnings: [] }),
    runWorkflow: vi.fn().mockResolvedValue({ job_id: 'job-123' }),
    getJobStatus: (...args: unknown[]) => getJobStatusMock(...args),
    monitorWorkflowProgress: (_jobId: string, callbacks: MonitorCallbacks) => {
      capturedCallbacks = callbacks;
      return wsCleanupMock;
    },
    getOutputs: vi.fn().mockResolvedValue({ file_id: 'job-123', rows: 0, data: [], columns: [] }),
    getCoefficients: vi.fn().mockResolvedValue([]),
    getStats: vi.fn().mockResolvedValue([]),
    getWorkflowErrors: vi.fn().mockResolvedValue([]),
    getSelectedFeatures: vi.fn().mockResolvedValue({ selected_features: {} }),
  };
  return { apiClient, APIClient: class {} };
});

import { executeWorkflow, WORKFLOW_CANCELLED_MESSAGE } from '../workflowExecutionService';
import type { ParsedCSV } from '../../utils/csvParser';

function makeConfig() {
  const parsedData: ParsedCSV = {
    headers: ['y'],
    rows: [{ y: 1 }],
    columns: { y: [1] },
  } as unknown as ParsedCSV;

  return {
    dataConfig: {
      outcomeColumn: 'y',
      dateColumn: '',
      groupColumn: '',
      selectedFileId: 'file-1',
      trainTestSplit: 0.8,
      columnRoles: [],
      excludedGroups: [],
      nanHandling: { enabled: false, strategy: 'drop' },
    },
    recipes: [],
    models: [],
    workflowSetConfig: { name: 'test', mode: 'cross', fitMode: 'standard' },
    parsedData,
    fileId: 'file-1',
  } as unknown as Parameters<typeof executeWorkflow>[0];
}

async function flushMicrotasks() {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
}

describe('QW-11 / C9(b): poll gate + cancellation sentinel', () => {
  beforeEach(() => {
    capturedCallbacks = null;
    getJobStatusMock.mockReset();
    wsCleanupMock.mockReset();
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('does NOT fast-poll getJobStatus while the WebSocket is connected', async () => {
    getJobStatusMock.mockResolvedValue({ status: 'running', progress: 0 });

    const promise = executeWorkflow(makeConfig());
    await flushMicrotasks();
    expect(capturedCallbacks).not.toBeNull();

    capturedCallbacks!.onConnectionChange?.(true);

    for (let i = 0; i < 12; i++) {
      await vi.advanceTimersByTimeAsync(1000);
      await flushMicrotasks();
    }
    expect(getJobStatusMock).not.toHaveBeenCalled();

    // Resolve via the WS channel and drain the timer-free result pipeline.
    capturedCallbacks!.onComplete?.({});
    for (let i = 0; i < 10; i++) {
      await flushMicrotasks();
    }
    await expect(promise).resolves.toBeDefined();
    expect(getJobStatusMock).not.toHaveBeenCalled();
  });

  it('polls getJobStatus when the WebSocket is disconnected and resolves on completed', async () => {
    let calls = 0;
    getJobStatusMock.mockImplementation(async () => {
      calls += 1;
      if (calls >= 3) return { status: 'completed', progress: 100 };
      return { status: 'running', progress: 10 };
    });

    const promise = executeWorkflow(makeConfig());
    await flushMicrotasks();
    expect(capturedCallbacks).not.toBeNull();

    capturedCallbacks!.onConnectionChange?.(false);

    await vi.runAllTimersAsync();
    await flushMicrotasks();

    await expect(promise).resolves.toBeDefined();
    expect(getJobStatusMock).toHaveBeenCalled();
    expect(calls).toBeGreaterThanOrEqual(3);
  });

  it('rejects with the cancelled sentinel when the WS reports cancellation', async () => {
    getJobStatusMock.mockResolvedValue({ status: 'running', progress: 0 });

    const promise = executeWorkflow(makeConfig());
    await flushMicrotasks();
    expect(capturedCallbacks).not.toBeNull();

    capturedCallbacks!.onConnectionChange?.(true);
    // Attach the rejection handler BEFORE triggering the reject so there is no
    // window where the rejection is momentarily unhandled.
    const rejection = expect(promise).rejects.toThrow(WORKFLOW_CANCELLED_MESSAGE);
    // The backend emitted `cancelled` over the socket.
    capturedCallbacks!.onCancelled?.();

    await rejection;
    // The socket is torn down so the poll fallback stops.
    expect(wsCleanupMock).toHaveBeenCalled();
  });

  it('rejects with the cancelled sentinel when a poll observes status=cancelled', async () => {
    getJobStatusMock.mockResolvedValue({ status: 'cancelled', progress: 30 });

    const promise = executeWorkflow(makeConfig());
    await flushMicrotasks();
    expect(capturedCallbacks).not.toBeNull();

    // WS never opens → the disconnect-gated poll takes over and sees cancelled.
    capturedCallbacks!.onConnectionChange?.(false);

    // Attach the rejection handler before draining timers triggers the reject.
    const rejection = expect(promise).rejects.toThrow(WORKFLOW_CANCELLED_MESSAGE);
    await vi.runAllTimersAsync();
    await flushMicrotasks();

    await rejection;
  });
});
