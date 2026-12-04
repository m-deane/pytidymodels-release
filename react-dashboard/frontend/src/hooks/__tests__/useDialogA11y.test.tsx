/**
 * useDialogA11y (UI redesign Phase 4 #6 / doc 04 §1.3, §1.7).
 *
 * The shared accessible-dialog hook routes the 4 hand-rolled overlays
 * (wizard / config / shortcuts / filter drawer) through one focus-trap +
 * focus-restore + Escape-to-close implementation.
 */
import { describe, it, expect, vi } from 'vitest';
import { useState } from 'react';
import { render, screen, fireEvent, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import { useDialogA11y } from '../useDialogA11y';

function Dialog({ onClose }: { onClose: () => void }) {
  const { dialogRef } = useDialogA11y<HTMLDivElement>({ isOpen: true, onClose });
  return (
    <div ref={dialogRef} role="dialog" aria-modal="true" aria-label="Test" tabIndex={-1}>
      <button>first</button>
      <button>middle</button>
      <button>last</button>
    </div>
  );
}

function Harness() {
  const [open, setOpen] = useState(false);
  return (
    <div>
      <button onClick={() => setOpen(true)}>open</button>
      {open && <Dialog onClose={() => setOpen(false)} />}
    </div>
  );
}

describe('useDialogA11y', () => {
  it('auto-focuses the first focusable element on open', () => {
    vi.useFakeTimers();
    render(<Dialog onClose={() => {}} />);
    act(() => {
      vi.advanceTimersByTime(60);
    });
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'first' }));
    vi.useRealTimers();
  });

  it('closes on Escape', () => {
    const onClose = vi.fn();
    render(<Dialog onClose={onClose} />);
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('traps Tab from last back to first', () => {
    vi.useFakeTimers();
    render(<Dialog onClose={() => {}} />);
    act(() => {
      vi.advanceTimersByTime(60);
    });
    const last = screen.getByRole('button', { name: 'last' });
    last.focus();
    fireEvent.keyDown(document, { key: 'Tab' });
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'first' }));
    vi.useRealTimers();
  });

  it('traps Shift+Tab from first back to last', () => {
    vi.useFakeTimers();
    render(<Dialog onClose={() => {}} />);
    act(() => {
      vi.advanceTimersByTime(60);
    });
    const first = screen.getByRole('button', { name: 'first' });
    first.focus();
    fireEvent.keyDown(document, { key: 'Tab', shiftKey: true });
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'last' }));
    vi.useRealTimers();
  });

  it('restores focus to the trigger element on close', () => {
    vi.useFakeTimers();
    render(<Harness />);
    const opener = screen.getByRole('button', { name: 'open' });
    opener.focus();
    fireEvent.click(opener);
    act(() => {
      vi.advanceTimersByTime(60);
    });
    // Focus moved into the dialog.
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'first' }));
    // Escape closes; focus returns to the opener.
    fireEvent.keyDown(document, { key: 'Escape' });
    act(() => {
      vi.advanceTimersByTime(10);
    });
    expect(document.activeElement).toBe(opener);
    vi.useRealTimers();
  });
});
