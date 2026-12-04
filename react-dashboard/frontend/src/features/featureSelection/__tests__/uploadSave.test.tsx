/**
 * Feature Selection uploads are session-only unless "Also save to my datasets"
 * is ticked. An unsaved active upload offers "Save to my datasets".
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, cleanup, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { useWorkflowStore } from '../../../store/workflowStore';
import { DatasetPicker } from '../DatasetPicker';
import { useFeatureSelectionStore } from '../featureSelectionStore';

interface Call {
  url: string;
  method: string;
  body?: unknown;
}

function installFetch(saved: { value: boolean }) {
  const calls: Call[] = [];
  const json = (body: unknown) =>
    Promise.resolve(
      new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } }),
    );
  vi.stubGlobal(
    'fetch',
    vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined;
      calls.push({ url, method: init?.method ?? 'GET', body });
      if (url.endsWith('/data/datasets')) {
        return json(
          saved.value
            ? [
                {
                  file_id: 'up-1',
                  name: 'mine.csv',
                  original_filename: 'mine.csv',
                  saved_at: '2026-11-30T00:00:00Z',
                  rows: 12,
                  columns: 2,
                  column_names: ['y', 'x'],
                  file_size_bytes: 10,
                },
              ]
            : [],
        );
      }
      if (url.endsWith('/data/sample-datasets')) return json([]);
      if (url.includes('/data/upload?save=')) {
        const isSave = url.endsWith('save=true');
        return json({ file_id: 'up-1', filename: 'mine.csv', rows: 12, columns: [], preview: [], saved: isSave });
      }
      if (url.endsWith('/data/datasets/save')) {
        saved.value = true;
        return json({
          file_id: 'up-1',
          name: 'mine.csv',
          original_filename: 'mine.csv',
          saved_at: '2026-11-30T00:00:00Z',
          rows: 12,
          columns: 2,
          column_names: ['y', 'x'],
          file_size_bytes: 10,
        });
      }
      return Promise.resolve(new Response('{}', { status: 404 }));
    }),
  );
  return calls;
}

const uploadInput = () => screen.getByLabelText(/upload csv or parquet/i) as HTMLInputElement;
const csv = () => new File(['y,x\n1,2\n'], 'mine.csv', { type: 'text/csv' });

describe('Feature Selection upload saving', () => {
  let calls: Call[];
  let saved: { value: boolean };
  beforeEach(() => {
    useFeatureSelectionStore.getState().resetAll();
    useFeatureSelectionStore.setState({ pageUploads: [], defaultSourceTried: true });
    useWorkflowStore.setState((s) => ({ files: [], dataConfig: { ...s.dataConfig, selectedFileId: null } }));
    saved = { value: false };
    calls = installFetch(saved);
  });
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it('uploads session-only by default and offers to save afterwards', async () => {
    render(<DatasetPicker />);
    const box = screen.getByTestId('fs-upload-save') as HTMLInputElement;
    expect(box.checked).toBe(false);
    expect(screen.getByTestId('fs-upload-save-note')).toHaveTextContent(/this session only/i);

    fireEvent.change(uploadInput(), { target: { files: [csv()] } });
    await waitFor(() => expect(useFeatureSelectionStore.getState().fileId).toBe('up-1'));
    expect(calls.some((c) => c.url.endsWith('/data/upload?save=false') && c.method === 'POST')).toBe(true);
    expect(useFeatureSelectionStore.getState().pageUploads).toEqual([
      { id: 'up-1', name: 'mine.csv', rows: 12, saved: false },
    ]);

    fireEvent.click(await screen.findByTestId('fs-save-upload'));
    await waitFor(() => expect(screen.queryByTestId('fs-unsaved-upload')).not.toBeInTheDocument());
    const saveCall = calls.find((c) => c.url.endsWith('/data/datasets/save'));
    expect(saveCall?.body).toEqual({ file_id: 'up-1', name: 'mine.csv' });
    expect(useFeatureSelectionStore.getState().pageUploads[0].saved).toBe(true);
  });

  it('saves the upload when the box is ticked, with no save prompt after', async () => {
    render(<DatasetPicker />);
    fireEvent.click(screen.getByTestId('fs-upload-save'));
    expect(screen.getByTestId('fs-upload-save-note')).toHaveTextContent(/added to saved datasets/i);

    fireEvent.change(uploadInput(), { target: { files: [csv()] } });
    await waitFor(() => expect(useFeatureSelectionStore.getState().fileId).toBe('up-1'));
    expect(calls.some((c) => c.url.endsWith('/data/upload?save=true'))).toBe(true);
    expect(useFeatureSelectionStore.getState().pageUploads[0].saved).toBe(true);
    expect(screen.queryByTestId('fs-unsaved-upload')).not.toBeInTheDocument();
  });

  it('shows the server error when saving later fails', async () => {
    render(<DatasetPicker />);
    fireEvent.change(uploadInput(), { target: { files: [csv()] } });
    await waitFor(() => expect(useFeatureSelectionStore.getState().fileId).toBe('up-1'));
    vi.stubGlobal(
      'fetch',
      vi.fn(() =>
        Promise.resolve(
          new Response(JSON.stringify({ detail: 'Data file not found for id: up-1' }), {
            status: 404,
            headers: { 'Content-Type': 'application/json' },
          }),
        ),
      ),
    );
    fireEvent.click(await screen.findByTestId('fs-save-upload'));
    expect(await screen.findByText(/data file not found/i)).toBeInTheDocument();
    expect(screen.getByTestId('fs-unsaved-upload')).toBeInTheDocument();
  });
});
