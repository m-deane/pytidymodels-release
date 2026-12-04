/**
 * R3: the date-window card shows server-reported rows and groups
 * before and after the modeling cut.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { DateWindowCard } from '../DateWindowCard';
import { useWorkflowStore } from '../../../store/workflowStore';

vi.mock('../../../api/client', async (orig) => ({
  ...(await orig<typeof import('../../../api/client')>()),
  API_BASE_URL: '/api',
}));

describe('DateWindowCard', () => {
  beforeEach(() => {
    useWorkflowStore.setState({
      dataConfig: {
        ...useWorkflowStore.getState().dataConfig,
        selectedFileId: 'file-1',
        dateColumn: 'date',
        groupColumn: 'region',
        outcomeColumn: 'sales',
        dateWindow: { trimToCommonStart: false, startDate: null, endDate: null },
      },
    });
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        json: async () => ({
          date_window: {
            applied: true,
            rows_before: 19,
            rows_after: 14,
            groups_before: 2,
            groups_after: 2,
            common_start: '2020-06-01',
          },
        }),
      })),
    );
  });

  it('asks the preview route and shows rows and groups before and after', async () => {
    render(<DateWindowCard fileId="file-1" />);
    fireEvent.click(screen.getByRole('checkbox', { name: 'Trim all groups to latest common start' }));

    await waitFor(() => {
      expect(screen.getByTestId('date-window-summary')).toHaveTextContent('Rows 19 → 14');
    });
    expect(screen.getByTestId('date-window-summary')).toHaveTextContent('Groups 2 → 2');
    expect(screen.getByTestId('date-window-summary')).toHaveTextContent('Common start 2020-06-01');

    const url = String((fetch as unknown as { mock: { calls: string[][] } }).mock.calls[0][0]);
    expect(url).toContain('/api/data/preview/file-1');
    expect(url).toContain('trim_to_common_start=true');
    expect(url).toContain('date_column=date');
    expect(url).toContain('group_column=region');
    expect(useWorkflowStore.getState().dataConfig.dateWindow?.trimToCommonStart).toBe(true);
  });
});
