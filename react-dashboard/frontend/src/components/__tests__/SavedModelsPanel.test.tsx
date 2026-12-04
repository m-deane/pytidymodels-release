/**
 * Tests for SavedModelsPanel component.
 *
 * Verifies:
 * - Empty state when no saved models
 * - Model cards rendering with correct metadata
 * - Delete confirmation dialog flow
 * - Load button interaction
 * - Error state handling
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { SavedModelsPanel, type SavedModelMetadata } from '../dashboard/SavedModelsPanel';

// ---------------------------------------------------------------
// Mock modules
// ---------------------------------------------------------------

vi.mock('../../api/client', () => ({
  fetchApi: vi.fn(),
}));

vi.mock('../../store/resultsStore', () => ({
  useResultsStore: (selector: (s: { importResultFromJSON: () => boolean }) => unknown) =>
    selector({ importResultFromJSON: vi.fn().mockReturnValue(true) }),
}));

vi.mock('../ui/toastStore', () => ({
  toast: {
    success: vi.fn(),
    error: vi.fn(),
    warning: vi.fn(),
  },
}));

// ---------------------------------------------------------------
// Mock data
// ---------------------------------------------------------------

const mockModels: SavedModelMetadata[] = [
  {
    id: 'model-001',
    name: 'Sales Forecast Model',
    model_type: 'linear_reg',
    engine: 'sklearn',
    formula: 'sales ~ lag_1 + month',
    training_date: '2024-01-15T10:30:00Z',
    metrics: { rmse: 0.452, rsq: 0.873, mae: 0.321 },
    config: { cv_folds: 5 },
    file_size_bytes: 45678,
  },
  {
    id: 'model-002',
    name: 'Demand Model',
    model_type: 'boost_tree',
    engine: 'xgboost',
    formula: 'demand ~ .',
    training_date: '2024-01-20T14:00:00Z',
    metrics: { rmse: 0.312 },
    config: {},
    file_size_bytes: 1200000,
  },
];

// ---------------------------------------------------------------
// Tests
// ---------------------------------------------------------------

describe('SavedModelsPanel', () => {
  let fetchApi: ReturnType<typeof vi.fn>;

  beforeEach(async () => {
    const clientModule = await import('../../api/client');
    fetchApi = clientModule.fetchApi as ReturnType<typeof vi.fn>;
    fetchApi.mockReset();
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  describe('empty state', () => {
    it('renders empty state when no saved models', async () => {
      fetchApi.mockResolvedValueOnce([]);

      render(<SavedModelsPanel />);

      await waitFor(() => {
        expect(screen.getByText('No saved models yet')).toBeTruthy();
      });
    });

    it('renders informational text in empty state', async () => {
      fetchApi.mockResolvedValueOnce([]);

      render(<SavedModelsPanel />);

      await waitFor(() => {
        expect(screen.getByText(/Save a model from the Model Details view/)).toBeTruthy();
      });
    });
  });

  describe('model cards', () => {
    it('renders model cards with correct names', async () => {
      fetchApi.mockResolvedValueOnce(mockModels);

      render(<SavedModelsPanel />);

      await waitFor(() => {
        expect(screen.getByText('Sales Forecast Model')).toBeTruthy();
        expect(screen.getByText('Demand Model')).toBeTruthy();
      });
    });

    it('renders model type badges', async () => {
      fetchApi.mockResolvedValueOnce(mockModels);

      render(<SavedModelsPanel />);

      await waitFor(() => {
        expect(screen.getByText('linear_reg')).toBeTruthy();
        expect(screen.getByText('boost_tree')).toBeTruthy();
      });
    });

    it('renders engine names', async () => {
      fetchApi.mockResolvedValueOnce(mockModels);

      render(<SavedModelsPanel />);

      await waitFor(() => {
        expect(screen.getByText('sklearn')).toBeTruthy();
        expect(screen.getByText('xgboost')).toBeTruthy();
      });
    });

    it('renders metrics up to 4 entries per model', async () => {
      fetchApi.mockResolvedValueOnce(mockModels);

      render(<SavedModelsPanel />);

      await waitFor(() => {
        // First model has rmse, rsq, mae metrics
        expect(screen.getAllByText('rmse:').length).toBeGreaterThan(0);
        expect(screen.getAllByText('rsq:').length).toBeGreaterThan(0);
      });
    });

    it('formats file sizes correctly', async () => {
      fetchApi.mockResolvedValueOnce(mockModels);

      render(<SavedModelsPanel />);

      await waitFor(() => {
        // 45678 bytes → ~44.6 KB
        expect(screen.getByText(/44.6 KB/)).toBeTruthy();
        // 1200000 bytes → ~1.1 MB
        expect(screen.getByText(/1.1 MB/)).toBeTruthy();
      });
    });

    it('shows count badge with number of saved models', async () => {
      fetchApi.mockResolvedValueOnce(mockModels);

      render(<SavedModelsPanel />);

      await waitFor(() => {
        expect(screen.getByText('2')).toBeTruthy();
      });
    });
  });

  describe('loading state', () => {
    it('shows spinner while fetching', () => {
      // Never resolves during this test
      fetchApi.mockReturnValueOnce(new Promise(() => {}));

      render(<SavedModelsPanel />);

      expect(screen.getByText('Loading saved models...')).toBeTruthy();
    });
  });

  describe('error state', () => {
    it('shows error message on API failure', async () => {
      fetchApi.mockRejectedValueOnce(new Error('Network error'));

      render(<SavedModelsPanel />);

      await waitFor(() => {
        expect(screen.getByText('Network error')).toBeTruthy();
      });
    });
  });

  describe('delete confirmation', () => {
    it('shows Yes/No confirmation when delete button clicked', async () => {
      fetchApi.mockResolvedValueOnce(mockModels);

      render(<SavedModelsPanel />);

      await waitFor(() => screen.getByText('Sales Forecast Model'));

      // Click the trash icon for the first model (title="Delete saved model")
      const deleteButtons = screen.getAllByTitle('Delete saved model');
      fireEvent.click(deleteButtons[0]);

      expect(screen.getByTitle('Confirm delete')).toBeTruthy();
      expect(screen.getByTitle('Cancel')).toBeTruthy();
    });

    it('cancels delete when No is clicked', async () => {
      fetchApi.mockResolvedValueOnce(mockModels);

      render(<SavedModelsPanel />);

      await waitFor(() => screen.getByText('Sales Forecast Model'));

      const deleteButtons = screen.getAllByTitle('Delete saved model');
      fireEvent.click(deleteButtons[0]);

      // Click cancel (No button)
      fireEvent.click(screen.getByTitle('Cancel'));

      // Confirmation should be gone, delete button should be back
      expect(screen.queryByTitle('Confirm delete')).toBeNull();
    });

    it('calls DELETE API when Yes is clicked', async () => {
      fetchApi.mockResolvedValueOnce(mockModels);
      fetchApi.mockResolvedValueOnce({}); // DELETE response

      render(<SavedModelsPanel />);

      await waitFor(() => screen.getByText('Sales Forecast Model'));

      const deleteButtons = screen.getAllByTitle('Delete saved model');
      fireEvent.click(deleteButtons[0]);

      fireEvent.click(screen.getByTitle('Confirm delete'));

      await waitFor(() => {
        expect(fetchApi).toHaveBeenCalledWith(
          expect.stringContaining('model-001'),
          expect.objectContaining({ method: 'DELETE' })
        );
      });
    });

    it('removes model from list after confirmed delete', async () => {
      fetchApi.mockResolvedValueOnce(mockModels);
      fetchApi.mockResolvedValueOnce({}); // DELETE response

      render(<SavedModelsPanel />);

      await waitFor(() => screen.getByText('Sales Forecast Model'));

      const deleteButtons = screen.getAllByTitle('Delete saved model');
      fireEvent.click(deleteButtons[0]);
      fireEvent.click(screen.getByTitle('Confirm delete'));

      await waitFor(() => {
        expect(screen.queryByText('Sales Forecast Model')).toBeNull();
      });
    });
  });

  describe('load button', () => {
    it('calls load API when load button clicked', async () => {
      fetchApi.mockResolvedValueOnce(mockModels);
      fetchApi.mockResolvedValueOnce({ status: 'ok', results: null });

      render(<SavedModelsPanel />);

      await waitFor(() => screen.getByText('Sales Forecast Model'));

      const loadButtons = screen.getAllByTitle('Load this model into results');
      fireEvent.click(loadButtons[0]);

      await waitFor(() => {
        expect(fetchApi).toHaveBeenCalledWith(
          '/models/load',
          expect.objectContaining({ method: 'POST' })
        );
      });
    });
  });

  describe('refresh button', () => {
    it('re-fetches models when refresh is clicked', async () => {
      fetchApi.mockResolvedValue(mockModels);

      render(<SavedModelsPanel />);

      await waitFor(() => screen.getByText('Sales Forecast Model'));

      // The refresh button is the first button in the panel header (RefreshCw icon)
      const buttons = screen.getAllByRole('button');
      // Find the refresh button - it's the only button not associated with a model
      // (model buttons are Load/Delete for each model card)
      // The refresh button is at the top of the list
      fireEvent.click(buttons[0]);

      await waitFor(() => {
        // fetchApi should have been called at least twice (initial + refresh)
        expect(fetchApi.mock.calls.length).toBeGreaterThanOrEqual(2);
      });
    });
  });
});
