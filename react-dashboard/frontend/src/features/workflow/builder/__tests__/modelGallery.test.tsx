import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';

const fetchApi = vi.fn();
vi.mock('../../../../api/client', async (orig) => {
  const actual = await orig<typeof import('../../../../api/client')>();
  return { ...actual, fetchApi: (...args: unknown[]) => fetchApi(...args) };
});

import { ModelManager } from '../ModelManager';
import { useWorkflowStore } from '../../../../store/workflowStore';

function resetStore(tuningMethod: 'none' | 'grid' = 'none') {
  useWorkflowStore.setState({
    models: [],
    workflowSetConfig: { ...useWorkflowStore.getState().workflowSetConfig, tuningMethod },
    dataConfig: { ...useWorkflowStore.getState().dataConfig, dateColumn: 'date' },
  });
}

// The inline gallery opens from the panel's own "Add Model" button.
function openGallery() {
  const view = render(<ModelManager />);
  fireEvent.click(screen.getByRole('button', { name: /open model gallery to add models/i }));
  return view;
}

describe('model gallery', () => {
  beforeEach(() => {
    fetchApi.mockReset();
    fetchApi.mockResolvedValue({});
    resetStore();
  });

  it('a search term finds a model outside the Recommended filter', () => {
    openGallery();
    // With a date column Recommended is the forecast set: Random Forest is hidden.
    expect(screen.queryByRole('button', { name: /^Add Random Forest/ })).toBeNull();
    fireEvent.change(screen.getByLabelText('Search models'), { target: { value: 'random forest' } });
    expect(screen.getByRole('button', { name: /^Add Random Forest/ })).toBeInTheDocument();
  });

  it('keeps a filter the user changed when the sheet reopens', async () => {
    const { rerender } = render(<ModelManager sheetRequest={0} />);
    rerender(<ModelManager sheetRequest={1} />);
    const select = () => screen.getByLabelText('Filter models by category') as HTMLSelectElement;
    expect(select().value).toBe('__recommended__');
    fireEvent.change(select(), { target: { value: '' } });
    fireEvent.click(screen.getByRole('button', { name: /close dialog/i }));
    await waitFor(() => expect(screen.queryByLabelText('Filter models by category')).toBeNull());
    rerender(<ModelManager sheetRequest={2} />);
    expect(select().value).toBe('');
  });

  it('expands a newly added model so tuning presets are one tap away', () => {
    openGallery();
    fireEvent.change(screen.getByLabelText('Search models'), { target: { value: 'random forest' } });
    fireEvent.click(screen.getByRole('button', { name: /^Add Random Forest/ }));
    expect(screen.getByRole('button', { name: /Quick tuning for Random Forest/ })).toBeInTheDocument();
  });

  it('a tuning preset turns tuning on when it was off', () => {
    openGallery();
    fireEvent.change(screen.getByLabelText('Search models'), { target: { value: 'random forest' } });
    fireEvent.click(screen.getByRole('button', { name: /^Add Random Forest/ }));
    expect(useWorkflowStore.getState().workflowSetConfig.tuningMethod).toBe('none');
    fireEvent.click(screen.getByRole('button', { name: /Quick tuning for Random Forest/ }));
    expect(useWorkflowStore.getState().workflowSetConfig.tuningMethod).toBe('bayes');
    expect(useWorkflowStore.getState().models[0].params.some((p) => p.tune)).toBe(true);
  });

  it('a tuning preset leaves an already chosen tuning method alone', () => {
    resetStore('grid');
    openGallery();
    fireEvent.change(screen.getByLabelText('Search models'), { target: { value: 'random forest' } });
    fireEvent.click(screen.getByRole('button', { name: /^Add Random Forest/ }));
    fireEvent.click(screen.getByRole('button', { name: /Full tuning for Random Forest/ }));
    expect(useWorkflowStore.getState().workflowSetConfig.tuningMethod).toBe('grid');
  });

  it('shows what a model needs when its engine package is not installed, and keeps it selectable', async () => {
    fetchApi.mockResolvedValue({
      prophet_reg: { available: false, missing_packages: ['prophet'], engines: {} },
      naive_reg: { available: true, missing_packages: [], engines: {} },
    });
    openGallery();
    const note = await screen.findByText('needs prophet');
    expect(fetchApi).toHaveBeenCalledWith('/models/availability');
    const card = note.closest('div.relative') as HTMLElement;
    const add = within(card).getByRole('button', { name: /^Add Prophet/ });
    expect(add).not.toBeDisabled();
    expect(screen.queryByText(/needs naive/)).toBeNull();
    await waitFor(() => fireEvent.click(add));
    expect(useWorkflowStore.getState().models.some((m) => m.type === 'prophet_reg')).toBe(true);
  });

  it('still lists models when the availability request fails', async () => {
    fetchApi.mockRejectedValue(new Error('offline'));
    openGallery();
    expect(await screen.findByRole('button', { name: /^Add Prophet/ })).toBeInTheDocument();
    expect(screen.queryByText(/^needs /)).toBeNull();
  });
});
