/**
 * R9: the header badge shows the one as-of date on every tab that mounts Header.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { act, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { Header } from '../Header';
import { useWorkflowStore } from '../../../store/workflowStore';

describe('Header as-of badge', () => {
  beforeEach(() => {
    Object.defineProperty(window, 'matchMedia', {
      writable: true,
      value: (query: string) => ({
        matches: false,
        media: query,
        onchange: null,
        addListener: () => undefined,
        removeListener: () => undefined,
        addEventListener: () => undefined,
        removeEventListener: () => undefined,
        dispatchEvent: () => false,
      }),
    });
    useWorkflowStore.setState({
      dataConfig: {
        ...useWorkflowStore.getState().dataConfig,
        asOf: { vintageColumn: null, asOfDate: null, selection: 'latest' },
      },
    });
  });

  it('stays hidden until both a vintage column and a date are set', () => {
    render(<Header />);
    expect(screen.queryByTestId('as-of-badge')).toBeNull();

    act(() => {
      useWorkflowStore.setState({
        dataConfig: {
          ...useWorkflowStore.getState().dataConfig,
          asOf: { vintageColumn: 'as_of_date', asOfDate: '2024-06-30', selection: 'latest' },
        },
      });
    });
    expect(screen.getByTestId('as-of-badge')).toHaveTextContent('As of 2024-06-30');
  });
});
