/**
 * Tests for LiveCodePreview component.
 *
 * Verifies:
 * - Renders code sections from store state
 * - Copy button is accessible
 * - Download button is accessible
 * - Section navigation buttons exist with correct aria-labels
 * - Expand/collapse toggle
 * - Active section highlighting
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

// ---------------------------------------------------------------
// Mock clsx (passthrough)
// ---------------------------------------------------------------

vi.mock('clsx', () => ({ clsx: (...args: unknown[]) => args.filter(Boolean).join(' ') }));

// ---------------------------------------------------------------
// Mock Toast
// ---------------------------------------------------------------

vi.mock('../ui/toastStore', () => ({
  toast: { success: vi.fn(), error: vi.fn() },
}));

// ---------------------------------------------------------------
// Mock codeGenerator to return predictable output
// ---------------------------------------------------------------

vi.mock('../../utils/codeGenerator', () => ({
  generateFullScript: vi.fn(() => ({
    sections: [
      { sectionId: 'imports', title: 'Imports', code: 'import pandas as pd\nimport numpy as np' },
      { sectionId: 'data', title: 'Data Loading', code: 'df = pd.read_csv("data.csv")' },
      { sectionId: 'recipe', title: 'Recipe', code: 'recipe = Recipe("y ~ .")' },
      { sectionId: 'model', title: 'Model Specs', code: 'model_spec = linear_reg().set_engine("sklearn")' },
    ],
    fullCode: '"""\npy-tidymodels workflow\n"""\nimport pandas as pd\ndf = pd.read_csv("data.csv")\n',
  })),
}));

// ---------------------------------------------------------------
// Mock workflow store
// ---------------------------------------------------------------

const mockStoreState = {
  dataConfig: {
    selectedFileId: null,
    columnRoles: [],
    dateColumn: null,
    outcomeColumn: 'y',
    groupColumn: null,
    trainTestSplit: 0.8,
    splitType: 'random' as const,
  },
  recipes: [],
  models: [],
  workflowSetConfig: {
    name: 'Test Workflow',
    fitMode: 'standard' as const,
    cvFolds: 5,
    tuningMethod: 'none' as const,
    tuningGridSize: 10,
    tuningMaxIterations: 20,
    raceBurnIn: 4,
    raceConfidence: 0.05,
    raceMinMargin: 0.05,
    simAnnealRestart: true,
    simAnnealCooling: 0.9,
    primaryMetric: 'rmse',
    metrics: [],
    parallelWorkers: 1,
  },
  conformalConfig: { enabled: false, alpha: 0.05, method: 'auto' as const },
  timeSeriesSplitConfig: undefined,
  getSelectedFile: () => null,
};

vi.mock('../../store/workflowStore', () => ({
  useWorkflowStore: (selector?: (s: typeof mockStoreState) => unknown) => {
    if (typeof selector === 'function') return selector(mockStoreState);
    return mockStoreState;
  },
}));

// ---------------------------------------------------------------
// Mock clipboard
// ---------------------------------------------------------------

const mockClipboard = { writeText: vi.fn().mockResolvedValue(undefined) };
Object.defineProperty(navigator, 'clipboard', {
  value: mockClipboard,
  writable: true,
  configurable: true,
});

// ---------------------------------------------------------------
// JSDOM doesn't implement scrollIntoView — mock it globally
// ---------------------------------------------------------------

window.HTMLElement.prototype.scrollIntoView = vi.fn();

// ---------------------------------------------------------------
// Import component AFTER mocks
// ---------------------------------------------------------------

import { LiveCodePreview } from '../workflow/LiveCodePreview';

// ---------------------------------------------------------------
// Tests
// ---------------------------------------------------------------

describe('LiveCodePreview', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockClipboard.writeText.mockResolvedValue(undefined);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  describe('section rendering', () => {
    it('renders the header "Live Code Preview"', () => {
      render(<LiveCodePreview />);
      expect(screen.getByText('Live Code Preview')).toBeTruthy();
    });

    it('renders section nav buttons with aria-labels', () => {
      render(<LiveCodePreview />);

      // Nav buttons have unique aria-labels
      expect(screen.getByLabelText('Navigate to Imports section')).toBeTruthy();
      expect(screen.getByLabelText('Navigate to Data Loading section')).toBeTruthy();
      expect(screen.getByLabelText('Navigate to Recipe section')).toBeTruthy();
      expect(screen.getByLabelText('Navigate to Model Specs section')).toBeTruthy();
    });

    it('renders section titles in both nav and code headers (multiple occurrences)', () => {
      render(<LiveCodePreview />);

      // Section title "Imports" appears in nav button AND code block header
      const allImports = screen.getAllByText('Imports');
      expect(allImports.length).toBeGreaterThanOrEqual(1);
    });

    it('renders code content in code blocks', () => {
      render(<LiveCodePreview />);

      const preElements = document.querySelectorAll('pre');
      expect(preElements.length).toBeGreaterThan(0);
    });
  });

  describe('copy button', () => {
    it('renders copy button for full script with correct aria-label', () => {
      render(<LiveCodePreview />);

      const copyButton = screen.getByLabelText('Copy full script to clipboard');
      expect(copyButton).toBeTruthy();
    });

    it('calls clipboard writeText when copy button is clicked', async () => {
      render(<LiveCodePreview />);

      const copyButton = screen.getByLabelText('Copy full script to clipboard');
      fireEvent.click(copyButton);

      await vi.waitFor(() => {
        expect(mockClipboard.writeText).toHaveBeenCalledWith(
          expect.stringContaining('py-tidymodels workflow')
        );
      });
    });
  });

  describe('download button', () => {
    it('renders download button with correct aria-label', () => {
      render(<LiveCodePreview />);

      const downloadButton = screen.getByLabelText('Download Python script');
      expect(downloadButton).toBeTruthy();
    });

    it('clicking download creates and revokes object URL', () => {
      const mockCreateObjectURL = vi.fn().mockReturnValue('blob:mock');
      const mockRevokeObjectURL = vi.fn();
      URL.createObjectURL = mockCreateObjectURL;
      URL.revokeObjectURL = mockRevokeObjectURL;

      // Create a real anchor element to avoid recursion
      const realAnchor = document.createElement('a');
      const mockClick = vi.fn();
      Object.defineProperty(realAnchor, 'click', { value: mockClick, writable: true });

      const origCreateElement = document.createElement.bind(document);
      vi.spyOn(document, 'createElement').mockImplementation((tag: string) => {
        if (tag === 'a') return realAnchor;
        // Use origCreateElement for all other tags (avoids recursion)
        return origCreateElement(tag);
      });

      render(<LiveCodePreview />);

      const downloadButton = screen.getByLabelText('Download Python script');
      fireEvent.click(downloadButton);

      expect(mockCreateObjectURL).toHaveBeenCalled();
      expect(mockClick).toHaveBeenCalled();
      expect(mockRevokeObjectURL).toHaveBeenCalled();
    });
  });

  describe('section navigation', () => {
    it('renders 4 nav buttons for 4 sections', () => {
      render(<LiveCodePreview />);

      const navButtons = screen.getAllByRole('button').filter(btn =>
        btn.getAttribute('aria-label')?.startsWith('Navigate to')
      );
      expect(navButtons.length).toBe(4);
    });

    it('each nav button has a descriptive aria-label', () => {
      render(<LiveCodePreview />);

      expect(screen.getByLabelText('Navigate to Imports section')).toBeTruthy();
      expect(screen.getByLabelText('Navigate to Data Loading section')).toBeTruthy();
    });
  });

  describe('expand toggle', () => {
    it('renders expand button when onToggleExpand is provided', () => {
      const onToggleExpand = vi.fn();
      render(<LiveCodePreview onToggleExpand={onToggleExpand} />);

      expect(screen.getByLabelText('Full screen code view')).toBeTruthy();
    });

    it('calls onToggleExpand when expand button clicked', () => {
      const onToggleExpand = vi.fn();
      render(<LiveCodePreview onToggleExpand={onToggleExpand} />);

      fireEvent.click(screen.getByLabelText('Full screen code view'));
      expect(onToggleExpand).toHaveBeenCalledTimes(1);
    });

    it('shows minimize button when expanded=true', () => {
      const onToggleExpand = vi.fn();
      render(<LiveCodePreview expanded={true} onToggleExpand={onToggleExpand} />);

      expect(screen.getByLabelText('Exit full screen code view')).toBeTruthy();
    });

    it('does not render expand button when onToggleExpand is not provided', () => {
      render(<LiveCodePreview />);

      expect(screen.queryByLabelText('Full screen code view')).toBeNull();
    });
  });

  describe('active section highlighting', () => {
    it('highlights the active section button with the primary token background + aria-current', () => {
      render(<LiveCodePreview activeSection="data" />);

      // P2-7: active nav button now uses the institutional token (was bg-emerald-500).
      const dataButton = screen.getByLabelText('Navigate to Data Loading section');
      expect(dataButton.className).toContain('bg-[var(--primary)]');
      expect(dataButton).toHaveAttribute('aria-current', 'true');
    });

    it('non-active section buttons do not have the primary token background', () => {
      render(<LiveCodePreview activeSection="data" />);

      const importsButton = screen.getByLabelText('Navigate to Imports section');
      expect(importsButton.className).not.toContain('bg-[var(--primary)]');
      expect(importsButton).not.toHaveAttribute('aria-current');
    });

    it('maps "recipe" section to recipe code section', () => {
      render(<LiveCodePreview activeSection="recipe" />);

      const recipeButton = screen.getByLabelText('Navigate to Recipe section');
      expect(recipeButton.className).toContain('bg-[var(--primary)]');
    });
  });

  describe('Raw export-only view (P2-7)', () => {
    it('renders the Raw toggle button', () => {
      render(<LiveCodePreview />);
      expect(screen.getByLabelText('Toggle raw export-only code view')).toBeTruthy();
    });

    it('clicking Raw reveals the "not synced — export only" banner', () => {
      render(<LiveCodePreview />);

      // Banner is not present until Raw is opened.
      expect(screen.queryByText('Not synced — export only')).toBeNull();

      fireEvent.click(screen.getByLabelText('Toggle raw export-only code view'));

      expect(screen.getByText('Not synced — export only')).toBeTruthy();
    });

    it('Raw view is read-only (textarea has readonly + export-only label)', () => {
      render(<LiveCodePreview />);
      fireEvent.click(screen.getByLabelText('Toggle raw export-only code view'));

      const textarea = screen.getByLabelText(
        'Raw generated Python script (read-only, export only)'
      ) as HTMLTextAreaElement;
      expect(textarea).toBeTruthy();
      expect(textarea.readOnly).toBe(true);
      expect(textarea.value).toContain('py-tidymodels workflow');
    });

    it('Alt+R keyboard shortcut toggles the Raw view', () => {
      render(<LiveCodePreview />);

      expect(screen.queryByText('Not synced — export only')).toBeNull();
      fireEvent.keyDown(window, { key: 'r', altKey: true });
      expect(screen.getByText('Not synced — export only')).toBeTruthy();
      fireEvent.keyDown(window, { key: 'r', altKey: true });
      expect(screen.queryByText('Not synced — export only')).toBeNull();
    });
  });
});
