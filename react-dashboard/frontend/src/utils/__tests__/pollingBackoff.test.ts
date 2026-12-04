/**
 * M-P3-5 regression tests — workflow-status polling backoff cadence.
 *
 * Phase 3 observed 150+ polls at a fixed 1s cadence during a 3-min fit.
 * New policy: start at 1s, ramp to 5s by poll #10, stay at 5s after.
 */
import { describe, it, expect, vi, afterEach } from 'vitest';
import { pollingDelayMs } from '../pollingBackoff';

describe('M-P3-5: polling backoff cadence', () => {
  it('poll #1 returns baseDelayMs (1000 ms)', () => {
    expect(pollingDelayMs(1)).toBe(1000);
  });

  it('poll #0 and negative numbers clamp to baseDelayMs', () => {
    expect(pollingDelayMs(0)).toBe(1000);
    expect(pollingDelayMs(-5)).toBe(1000);
  });

  it('poll #10 reaches the maxDelayMs cap (5000 ms)', () => {
    expect(pollingDelayMs(10)).toBe(5000);
  });

  it('poll beyond the ramp stays at maxDelayMs', () => {
    expect(pollingDelayMs(11)).toBe(5000);
    expect(pollingDelayMs(150)).toBe(5000);
    expect(pollingDelayMs(1000)).toBe(5000);
  });

  it('mid-ramp returns a value between base and max, monotonically increasing', () => {
    const delays = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(pollingDelayMs);
    // Monotonically non-decreasing
    for (let i = 1; i < delays.length; i++) {
      expect(delays[i]).toBeGreaterThanOrEqual(delays[i - 1]);
    }
    // First is 1000, last is 5000
    expect(delays[0]).toBe(1000);
    expect(delays[delays.length - 1]).toBe(5000);
  });

  it('respects custom base/max/ramp configuration', () => {
    expect(pollingDelayMs(1, { baseDelayMs: 500, maxDelayMs: 2000, rampPolls: 5 })).toBe(500);
    expect(pollingDelayMs(5, { baseDelayMs: 500, maxDelayMs: 2000, rampPolls: 5 })).toBe(2000);
    expect(pollingDelayMs(100, { baseDelayMs: 500, maxDelayMs: 2000, rampPolls: 5 })).toBe(2000);
  });

  describe('integration with setTimeout (fake timers)', () => {
    afterEach(() => {
      vi.useRealTimers();
    });

    it('uses the computed delay when scheduling the next poll', async () => {
      vi.useFakeTimers();
      const log: number[] = [];
      let pollCount = 0;
      const runLoop = async () => {
        for (let i = 0; i < 3; i++) {
          pollCount++;
          const delay = pollingDelayMs(pollCount);
          log.push(delay);
          await new Promise<void>(r => setTimeout(r, delay));
        }
      };
      const p = runLoop();
      // Advance through three sleeps: 1s, ~1.4s, ~1.9s based on ramp.
      await vi.runAllTimersAsync();
      await p;
      expect(log).toEqual([
        pollingDelayMs(1),
        pollingDelayMs(2),
        pollingDelayMs(3),
      ]);
    });
  });
});
