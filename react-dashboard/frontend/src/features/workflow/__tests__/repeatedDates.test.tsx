/**
 * The repeated-dates notice: shown when the validate route reports it, with
 * actions only for the controls that are still unset.
 */
import { describe, it, expect, vi } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, fireEvent } from '@testing-library/react';
import { RepeatedDatesWarning } from '../DataInsightsPanel';
import {
  repeatedDatesNotice,
  withoutRepeatedDates,
  type ValidationWarningRow,
} from '../repeatedDates';

const REPEATED: ValidationWarningRow = {
  category: 'repeated_dates',
  severity: 'warning',
  column: 'date',
  message: '2 observation dates appear on more than one row (4 rows)',
  detail: 'Set a group column for several series, or a vintage column for revisions.',
};
const OUTLIERS: ValidationWarningRow = {
  category: 'outliers',
  severity: 'warning',
  column: 'price',
  message: '8.0% outliers (4 rows)',
  detail: null,
};

describe('repeatedDatesNotice', () => {
  it('is null when the route did not report repeated dates', () => {
    expect(repeatedDatesNotice([OUTLIERS], { groupColumn: null, vintageColumn: null })).toBeNull();
    expect(repeatedDatesNotice([], { groupColumn: null, vintageColumn: null })).toBeNull();
  });

  it('offers both actions when neither column is set', () => {
    const notice = repeatedDatesNotice([OUTLIERS, REPEATED], { groupColumn: null, vintageColumn: null });
    expect(notice?.message).toBe(REPEATED.message);
    expect(notice?.actions).toEqual(['group', 'vintage']);
  });

  it('offers only the control that is still unset', () => {
    expect(
      repeatedDatesNotice([REPEATED], { groupColumn: 'region', vintageColumn: null })?.actions,
    ).toEqual(['vintage']);
    expect(
      repeatedDatesNotice([REPEATED], { groupColumn: null, vintageColumn: 'as_of_date' })?.actions,
    ).toEqual(['group']);
    expect(
      repeatedDatesNotice([REPEATED], { groupColumn: 'region', vintageColumn: 'as_of_date' })?.actions,
    ).toEqual([]);
  });

  it('is left out of the general warning list', () => {
    expect(withoutRepeatedDates([OUTLIERS, REPEATED])).toEqual([OUTLIERS]);
  });
});

describe('RepeatedDatesWarning', () => {
  it('shows the message and sends each action to the caller', () => {
    const onAction = vi.fn();
    const notice = repeatedDatesNotice([REPEATED], { groupColumn: null, vintageColumn: null });
    render(<RepeatedDatesWarning notice={notice!} onAction={onAction} />);

    expect(screen.getByRole('alert')).toHaveTextContent(
      '2 observation dates appear on more than one row (4 rows)',
    );
    fireEvent.click(screen.getByRole('button', { name: 'Set a vintage column' }));
    fireEvent.click(screen.getByRole('button', { name: 'Set a group column' }));
    expect(onAction.mock.calls.map((call) => call[0])).toEqual(['vintage', 'group']);
  });

  it('shows no action for a control that is already set', () => {
    const notice = repeatedDatesNotice([REPEATED], { groupColumn: 'region', vintageColumn: null });
    render(<RepeatedDatesWarning notice={notice!} onAction={() => {}} />);
    expect(screen.queryByRole('button', { name: 'Set a group column' })).toBeNull();
    expect(screen.getByRole('button', { name: 'Set a vintage column' })).toBeInTheDocument();
  });
});
