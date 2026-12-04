/**
 * Toast stacking: at most three cards at once, repeated messages are counted on
 * one card, and a repeat restarts that card's time.
 *
 * Store membership is asserted through the store (the source of truth), as in
 * Toast.a11y.test.tsx: DOM removal would race the exit animation, which never
 * completes under fake timers.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ToastContainer } from '../Toast';
import { toast, useToastStore } from '../toastStore';

const liveCount = () => useToastStore.getState().toasts.length;

describe('Toast stack', () => {
  beforeEach(() => {
    act(() => useToastStore.getState().clearToasts());
  });

  afterEach(() => {
    act(() => useToastStore.getState().clearToasts());
    vi.useRealTimers();
  });

  it('shows the newest three of five messages and keeps the rest behind a count', () => {
    render(<ToastContainer />);
    act(() => {
      for (let i = 1; i <= 5; i += 1) toast.error('Upload failed', `file-${i}.txt was refused`);
    });

    expect(screen.getAllByRole('alert')).toHaveLength(3);
    expect(screen.queryByText('file-1.txt was refused')).not.toBeInTheDocument();
    expect(screen.queryByText('file-2.txt was refused')).not.toBeInTheDocument();
    expect(screen.getByText('file-5.txt was refused')).toBeInTheDocument();
    expect(screen.getByTestId('toast-overflow')).toHaveTextContent('2 more');
    // Nothing was dropped.
    expect(liveCount()).toBe(5);
  });

  it('a waiting message is shown once a visible one is dismissed', () => {
    render(<ToastContainer />);
    act(() => {
      for (let i = 1; i <= 4; i += 1) toast.error('Upload failed', `file-${i}.txt was refused`);
    });
    expect(screen.getByTestId('toast-overflow')).toHaveTextContent('1 more');

    fireEvent.click(screen.getAllByRole('button', { name: 'Dismiss notification' })[0]);

    expect(liveCount()).toBe(3);
    expect(screen.getByText('file-1.txt was refused')).toBeInTheDocument();
    expect(screen.queryByTestId('toast-overflow')).not.toBeInTheDocument();
  });

  it('Dismiss all empties the store', () => {
    render(<ToastContainer />);
    act(() => {
      for (let i = 1; i <= 5; i += 1) toast.error('Upload failed', `file-${i}.txt was refused`);
    });
    fireEvent.click(screen.getByRole('button', { name: 'Dismiss all' }));
    expect(liveCount()).toBe(0);
  });

  it('messages that carry an action are never merged', () => {
    const undoFirst = vi.fn();
    const undoSecond = vi.fn();
    render(<ToastContainer />);
    act(() => {
      const { addToast } = useToastStore.getState();
      addToast({ type: 'info', title: 'Step removed', action: { label: 'Undo', onClick: undoFirst } });
      addToast({ type: 'info', title: 'Step removed', action: { label: 'Undo', onClick: undoSecond } });
    });

    expect(liveCount()).toBe(2);
    const undoButtons = screen.getAllByRole('button', { name: 'Undo' });
    expect(undoButtons).toHaveLength(2);
    fireEvent.click(undoButtons[1]);
    expect(undoSecond).toHaveBeenCalledTimes(1);
    expect(undoFirst).not.toHaveBeenCalled();
  });

  it('a message without an action is not merged into one that has an action', () => {
    render(<ToastContainer />);
    act(() => {
      const { addToast } = useToastStore.getState();
      addToast({ type: 'info', title: 'Step removed', action: { label: 'Undo', onClick: vi.fn() } });
      addToast({ type: 'info', title: 'Step removed' });
    });
    expect(liveCount()).toBe(2);
  });

  it('a repeated message is counted on one card and its time starts over', () => {
    vi.useFakeTimers();
    render(<ToastContainer />);
    act(() => toast.success('Saved', 'preem.csv'));
    act(() => {
      vi.advanceTimersByTime(4000);
    });
    act(() => toast.success('Saved', 'preem.csv'));

    expect(liveCount()).toBe(1);
    expect(screen.getByTestId('toast-count')).toHaveTextContent('x2');

    // 8 s after the first, 4 s after the repeat: still there.
    act(() => {
      vi.advanceTimersByTime(4000);
    });
    expect(liveCount()).toBe(1);

    // 9.1 s after the first, 5.1 s after the repeat: gone.
    act(() => {
      vi.advanceTimersByTime(1100);
    });
    expect(liveCount()).toBe(0);
  });
});
