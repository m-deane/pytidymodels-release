/**
 * W10: "Setup with AI" tells the backend which column is the date.
 *
 * POST /api/wizard/generate accepts `date_column` and `group_column`, and the
 * prompt it builds prefers time-series models only when a date column is
 * named. Today the form sends description, target, columns and max_workflows
 * and nothing else, so a dataset whose date role is set is described to the
 * model as plain tabular data.
 *
 * No backend runs under jsdom: the request is captured at `fetch` and refused,
 * so nothing is sent anywhere and no response is made up.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import '@testing-library/jest-dom';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { AIDescriptionStep } from '../../../../components/workflow/AIDescriptionStep';
import { useWorkflowStore } from '../../../../store/workflowStore';
import { PREEM_DATE, PREEM_OUTCOME, seedPreemStore } from './preemStore';

const fetchSpy = vi.fn();

beforeEach(() => {
  fetchSpy.mockReset();
  fetchSpy.mockRejectedValue(new TypeError('no backend in this test'));
  vi.stubGlobal('fetch', fetchSpy);
  seedPreemStore();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function submitDescription(): Promise<Record<string, unknown>> {
  const columns = useWorkflowStore.getState().getAvailableColumns().map((c) => c.name);
  render(
    <AIDescriptionStep
      availableColumns={columns}
      targetColumn={PREEM_OUTCOME}
      onSubmit={() => {}}
      onLoadingChange={() => {}}
    />,
  );
  fireEvent.change(screen.getByLabelText(/describe your goal/i), {
    target: { value: 'Forecast the monthly target from the crack spreads with a linear baseline.' },
  });
  fireEvent.click(screen.getByRole('button', { name: /suggest setups/i }));
  await waitFor(() => expect(fetchSpy).toHaveBeenCalled());
  const [url, init] = fetchSpy.mock.calls[0] as [string, RequestInit];
  expect(url).toMatch(/\/wizard\/generate$/);
  return JSON.parse(String(init.body)) as Record<string, unknown>;
}

describe('Setup with AI request', () => {
  it('names the date column of the loaded dataset', async () => {
    const body = await submitDescription();
    expect(body.target).toBe(PREEM_OUTCOME);
    expect(body.date_column).toBe(PREEM_DATE);
  });

  it('names the group column when one is assigned', async () => {
    // `totaltar` is a low-cardinality column of preem.csv; give it the group role.
    useWorkflowStore.getState().setColumnRole('totaltar', 'group');
    const body = await submitDescription();
    expect(body.group_column).toBe('totaltar');
  });
});
