/**
 * Toast accessibility (UI redesign Phase 4 #8 / doc 04 §4.1).
 *
 * Container is a Notifications region with aria-live; per-toast timers pause on
 * hover/focus (WCAG 2.2.1); error toasts are sticky and announced assertively.
 *
 * The dismiss timer lives on the rendered ToastItem (so it can pause), so these
 * assert against the store's toast list (the source of truth) — checking DOM
 * removal would race the framer-motion exit animation, which never completes
 * under fake timers.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render, screen, act, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ToastContainer } from '../Toast';
import { toast, useToastStore } from '../toastStore';

const liveCount = () => useToastStore.getState().toasts.length;

describe('Toast accessibility', () => {
  beforeEach(() => {
    act(() => useToastStore.getState().clearToasts());
  });

  it('container is a Notifications region with aria-live', () => {
    render(<ToastContainer />);
    const region = screen.getByRole('region', { name: 'Notifications' });
    expect(region).toHaveAttribute('aria-live', 'polite');
    expect(region.className).toContain('z-[var(--z-toast)]');
  });

  it('success toast auto-dismisses after its duration', () => {
    vi.useFakeTimers();
    render(<ToastContainer />);
    act(() => toast.success('Saved'));
    expect(liveCount()).toBe(1);
    act(() => {
      vi.advanceTimersByTime(5100);
    });
    expect(liveCount()).toBe(0);
    vi.useRealTimers();
  });

  it('error toast is sticky (does not auto-dismiss) and uses role=alert', () => {
    vi.useFakeTimers();
    render(<ToastContainer />);
    act(() => toast.error('Boom'));
    const alert = screen.getByRole('alert');
    expect(alert).toHaveAttribute('aria-live', 'assertive');
    act(() => {
      vi.advanceTimersByTime(60000);
    });
    expect(liveCount()).toBe(1);
    vi.useRealTimers();
  });

  it('pauses the dismiss timer while hovered, resumes on leave', () => {
    vi.useFakeTimers();
    render(<ToastContainer />);
    act(() => toast.success('Hover me'));
    const item = screen.getByRole('status');
    act(() => {
      vi.advanceTimersByTime(3000);
    });
    fireEvent.mouseEnter(item);
    // While paused, advancing well past the original lifetime keeps it alive.
    act(() => {
      vi.advanceTimersByTime(10000);
    });
    expect(liveCount()).toBe(1);
    // Resuming lets the remaining ~2s elapse.
    fireEvent.mouseLeave(item);
    act(() => {
      vi.advanceTimersByTime(2100);
    });
    expect(liveCount()).toBe(0);
    vi.useRealTimers();
  });
});
