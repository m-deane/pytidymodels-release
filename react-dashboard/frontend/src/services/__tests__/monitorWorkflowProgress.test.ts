/**
 * C9 regression: apiClient.monitorWorkflowProgress WebSocket contract.
 *
 * Pins the four sub-fixes of the message-shape drift:
 *   (a) workflow_start delivers {workflow,index,total} verbatim — never NaN.
 *   (c) workflow_complete now mirrors the workflow_start shape
 *       ({workflow,index,total}); the old {workflow,metric} read is gone.
 *   (b) a `cancelled` message (and a reconnect `status` snapshot whose status is
 *       'cancelled') fires onCancelled, and marks the socket complete so the
 *       onclose reconnect does NOT fire.
 *   (d) onConnectionChange fires true on open and false on close/error — the
 *       signal the poll-fallback gate depends on.
 *
 * Only the WebSocket transport is mocked (via a controllable fake global); the
 * real apiClient.monitorWorkflowProgress switch/dispatch runs.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { apiClient } from '../apiClient';

type MsgHandler = (ev: { data: string }) => void;

class FakeWebSocket {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;
  static instances: FakeWebSocket[] = [];

  url: string;
  readyState = FakeWebSocket.CONNECTING;
  onopen: (() => void) | null = null;
  onmessage: MsgHandler | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;
  close = vi.fn(() => {
    this.readyState = FakeWebSocket.CLOSED;
  });

  constructor(url: string) {
    this.url = url;
    FakeWebSocket.instances.push(this);
  }

  // --- test drivers -----------------------------------------------------
  emitOpen() {
    this.readyState = FakeWebSocket.OPEN;
    this.onopen?.();
  }
  emitMessage(obj: unknown) {
    this.onmessage?.({ data: JSON.stringify(obj) });
  }
  emitClose() {
    this.readyState = FakeWebSocket.CLOSED;
    this.onclose?.();
  }
  emitError() {
    this.onerror?.();
  }
}

function makeCallbacks() {
  return {
    onProgress: vi.fn(),
    onWorkflowStart: vi.fn(),
    onWorkflowComplete: vi.fn(),
    onComplete: vi.fn(),
    onError: vi.fn(),
    onCancelled: vi.fn(),
    onHeartbeat: vi.fn(),
    onConnectionChange: vi.fn(),
  };
}

describe('apiClient.monitorWorkflowProgress WS contract (C9)', () => {
  beforeEach(() => {
    FakeWebSocket.instances = [];
    vi.stubGlobal('WebSocket', FakeWebSocket);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('(d) fires onConnectionChange(true) on open and (false) on close', () => {
    const cb = makeCallbacks();
    const stop = apiClient.monitorWorkflowProgress('job-1', cb);
    const ws = FakeWebSocket.instances[0];

    ws.emitOpen();
    expect(cb.onConnectionChange).toHaveBeenCalledWith(true);

    ws.emitClose();
    expect(cb.onConnectionChange).toHaveBeenLastCalledWith(false);
    stop();
  });

  it('(d) fires onConnectionChange(false) on socket error', () => {
    const cb = makeCallbacks();
    const stop = apiClient.monitorWorkflowProgress('job-1', cb);
    const ws = FakeWebSocket.instances[0];

    ws.emitOpen();
    ws.emitError();
    expect(cb.onConnectionChange).toHaveBeenLastCalledWith(false);
    stop();
  });

  it('(a) workflow_start delivers {workflow,index,total} with no NaN', () => {
    const cb = makeCallbacks();
    const stop = apiClient.monitorWorkflowProgress('job-1', cb);
    const ws = FakeWebSocket.instances[0];
    ws.emitOpen();

    ws.emitMessage({ type: 'workflow_start', workflow: 'recipe_1_linear_reg', index: 0, total: 4 });

    expect(cb.onWorkflowStart).toHaveBeenCalledWith('recipe_1_linear_reg', 0, 4);
    const [, index, total] = cb.onWorkflowStart.mock.calls[0];
    expect(Number.isNaN(index)).toBe(false);
    expect(Number.isNaN(total)).toBe(false);
    stop();
  });

  it('(c) workflow_complete mirrors the workflow_start shape {workflow,index,total}', () => {
    const cb = makeCallbacks();
    const stop = apiClient.monitorWorkflowProgress('job-1', cb);
    const ws = FakeWebSocket.instances[0];
    ws.emitOpen();

    ws.emitMessage({ type: 'workflow_complete', workflow: 'recipe_1_linear_reg', index: 4, total: 4 });

    expect(cb.onWorkflowComplete).toHaveBeenCalledWith('recipe_1_linear_reg', 4, 4);
    stop();
  });

  it('(b) a `cancelled` message fires onCancelled (not onError)', () => {
    const cb = makeCallbacks();
    const stop = apiClient.monitorWorkflowProgress('job-1', cb);
    const ws = FakeWebSocket.instances[0];
    ws.emitOpen();

    ws.emitMessage({ type: 'cancelled' });

    expect(cb.onCancelled).toHaveBeenCalledTimes(1);
    expect(cb.onError).not.toHaveBeenCalled();
    stop();
  });

  it('(b) a reconnect `status` snapshot with status=cancelled fires onCancelled', () => {
    const cb = makeCallbacks();
    const stop = apiClient.monitorWorkflowProgress('job-1', cb);
    const ws = FakeWebSocket.instances[0];
    ws.emitOpen();

    ws.emitMessage({ type: 'status', status: 'cancelled', progress: 40 });

    expect(cb.onCancelled).toHaveBeenCalledTimes(1);
    stop();
  });

  it('(b) after cancellation the socket does NOT reconnect on close', () => {
    vi.useFakeTimers();
    const cb = makeCallbacks();
    const stop = apiClient.monitorWorkflowProgress('job-1', cb);
    const ws = FakeWebSocket.instances[0];
    ws.emitOpen();

    ws.emitMessage({ type: 'cancelled' });
    ws.emitClose();

    // The reconnect is a setTimeout(connect, 2000); a cancelled run marks the
    // socket completed so that timer must never create a second WebSocket.
    vi.advanceTimersByTime(5000);
    expect(FakeWebSocket.instances).toHaveLength(1);
    stop();
  });
});
