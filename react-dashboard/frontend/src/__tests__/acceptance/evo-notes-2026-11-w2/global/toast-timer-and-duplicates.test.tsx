/**
 * G5: popup messages stay up too long and pile up.
 *
 * Before:
 *  - A toast's dismiss timer was restarted every time the component that
 *    renders the ToastContainer rendered again. The app shell renders again on
 *    scroll and on run progress, so a five second message could stay on screen
 *    for as long as the page kept updating.
 *  - Raising the same message several times stacked one card per call.
 *
 * The dismiss timer lives on the rendered toast, so these read the store's
 * list (the same approach as components/ui/__tests__/Toast.a11y.test.tsx).
 */
import { useEffect, useState } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';

import { ToastContainer } from '../../../../components/ui/Toast';
import { toast, useToastStore } from '../../../../components/ui/toastStore';

const liveCount = () => useToastStore.getState().toasts.length;

/** A parent that renders again once a second, like the app shell during a run. */
function BusyShell() {
  const [tick, setTick] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setTick((t) => t + 1), 1000);
    return () => clearInterval(id);
  }, []);
  return (
    <div data-tick={tick}>
      <ToastContainer />
    </div>
  );
}

describe('toast lifetime and stacking', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    act(() => useToastStore.getState().clearToasts());
  });

  afterEach(() => {
    act(() => useToastStore.getState().clearToasts());
    vi.useRealTimers();
  });

  it('a five second toast leaves on time while its parent keeps rendering', () => {
    render(<BusyShell />);
    act(() => toast.success('Sample loaded', 'preem.csv is ready (57 rows)'));
    expect(liveCount()).toBe(1);
    // Six seconds pass in half second steps; the parent renders again each second.
    for (let i = 0; i < 12; i += 1) {
      act(() => {
        vi.advanceTimersByTime(500);
      });
    }
    expect(liveCount()).toBe(0);
  });

  it('the same message raised three times is shown once', () => {
    render(<ToastContainer />);
    act(() => {
      for (let i = 0; i < 3; i += 1) {
        toast.error('Invalid file type', 'README.md is not a CSV or Parquet file');
      }
    });
    expect(screen.getAllByRole('alert')).toHaveLength(1);
  });

  it('two different messages are both shown', () => {
    render(<ToastContainer />);
    act(() => {
      toast.error('Invalid file type', 'README.md is not a CSV or Parquet file');
      toast.error('Invalid file type', 'DEPLOYMENT.md is not a CSV or Parquet file');
    });
    expect(screen.getAllByRole('alert')).toHaveLength(2);
  });
});
