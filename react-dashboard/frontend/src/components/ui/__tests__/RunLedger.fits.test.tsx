/** The run ledger says "1 fit" for one fit and carries the per-group note. */
import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { RunLedger } from '../RunLedger';

describe('RunLedger fit count', () => {
  it('uses the singular for one fit', () => {
    render(<RunLedger fits={1} timeLabel="~5s" level="ok" />);
    const ledger = screen.getByRole('status');
    expect(ledger).toHaveTextContent('≈ 1 fit');
    expect(ledger).not.toHaveTextContent('1 fits');
    expect(ledger).toHaveAccessibleName('Estimated 1 fit · ~5s · low cost');
  });

  it('shows the per-group note beside the count in both variants', () => {
    const { rerender } = render(
      <RunLedger fits={10} timeLabel="~8s" level="ok" note="1 per group" />,
    );
    expect(screen.getByRole('status')).toHaveTextContent('≈ 10 fits (1 per group)');
    rerender(<RunLedger fits={10} timeLabel="~8s" level="ok" note="1 per group" variant="full" />);
    expect(screen.getByRole('status')).toHaveTextContent('≈ 10 fits (1 per group)');
  });

  it('shows the plain count without a note', () => {
    render(<RunLedger fits={250} timeLabel="~2 min" level="warn" />);
    expect(screen.getByRole('status')).toHaveTextContent('≈ 250 fits');
    expect(screen.getByRole('status')).not.toHaveTextContent('(');
  });
});
