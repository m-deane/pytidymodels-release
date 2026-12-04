/**
 * <UnifiedWorkflowBuilder> composition smoke.
 *
 * The builder has one layout: every section is a sentence + a headline row
 * behind ONE "Customise →" button; the header is a single band with no level
 * control; the run trigger lives in one persistent run rail; the headline
 * "+ Add step" / "Recommend steps" / "+ Add model" buttons open what they
 * name; and the Execute section shows its Budget & safeguards block without
 * anything being opened.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, fireEvent, within, cleanup, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { useWorkflowStore, type UploadedFile } from '../../../store/workflowStore';

vi.mock('../../../services/apiClient', () => ({
  apiClient: {
    cancelJob: vi.fn(),
    resetAvailabilityCache: vi.fn(),
    isBackendAvailable: vi.fn().mockResolvedValue(true),
  },
  APIClient: class {},
}));
vi.mock('../../../services/workflowExecutionService', () => ({
  WORKFLOW_CANCELLED_MESSAGE: 'Workflow was cancelled',
  executeWorkflow: vi.fn(() => new Promise(() => {})),
}));

import { UnifiedWorkflowBuilder } from '../UnifiedWorkflowBuilder';

function seed() {
  const file: UploadedFile = {
    id: 'file-1',
    name: 'sales.csv',
    size: 100,
    rows: 3,
    columns: 3,
    status: 'ready',
    uploadedAt: new Date(),
    parsedData: {
      columns: ['sales', 'x1', 'x2'],
      data: [
        { sales: 1, x1: 2, x2: 3 },
        { sales: 3, x1: 4, x2: 5 },
        { sales: 5, x1: 6, x2: 7 },
      ],
      dtypes: { sales: 'float64', x1: 'float64', x2: 'float64' },
      columnInfo: [
        { name: 'sales', dtype: 'float64', nullCount: 0, uniqueCount: 3, sample: [1, 3, 5] },
        { name: 'x1', dtype: 'float64', nullCount: 0, uniqueCount: 3, sample: [2, 4, 6] },
        { name: 'x2', dtype: 'float64', nullCount: 0, uniqueCount: 3, sample: [3, 5, 7] },
      ],
      rowCount: 3,
      parseErrors: [],
    },
  };
  const store = useWorkflowStore.getState();
  store.resetWorkflow();
  store.addFile(file);
  store.setDataConfig({ selectedFileId: 'file-1', outcomeColumn: 'sales' });
  store.setTimeSeriesSplitConfig({ cvEnabled: false, splitType: 'random' });
  store.updateRecipe(store.recipes[0].id, {
    formula: 'sales ~ .',
    steps: [{ id: 's1', type: 'step_normalize', name: 'Normalize', params: {}, enabled: true }],
  });
}

function renderBuilder() {
  return render(
    <MemoryRouter initialEntries={['/workflow/build']}>
      <UnifiedWorkflowBuilder />
    </MemoryRouter>,
  );
}

/** True when `el` is inside an open (non-inert) PanelTier reveal. */
function isRevealed(el: HTMLElement): boolean {
  let node: HTMLElement | null = el;
  while (node) {
    if (node.hasAttribute('aria-hidden')) return node.getAttribute('aria-hidden') !== 'true';
    node = node.parentElement;
  }
  return true;
}

describe('UnifiedWorkflowBuilder — Ledger layout', () => {
  beforeEach(() => {
    seed();
    vi.stubGlobal('fetch', vi.fn(() => Promise.reject(new Error('offline'))));
  });
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it('renders ONE header band with the spine and tools, and no level control', () => {
    renderBuilder();
    const header = screen.getByTestId('builder-header');
    expect(within(header).getByRole('tablist', { name: /section navigation/i })).toBeInTheDocument();
    expect(within(header).queryByRole('radiogroup')).toBeNull();
    expect(screen.queryByTestId('depth-picker')).toBeNull();
    expect(within(header).getByRole('button', { name: /setup workflow with ai wizard/i })).toBeInTheDocument();
    expect(within(header).getByRole('button', { name: /more workflow actions/i })).toBeInTheDocument();
    // The old separate utility-row "Save Workflow as Template" button is gone.
    expect(screen.queryByRole('button', { name: /^save workflow as template$/i })).not.toBeInTheDocument();
  });

  it('every section shows a sentence + headline row and ONE Customise button', () => {
    renderBuilder();
    for (const id of ['recipe', 'model', 'split', 'tuning', 'execute'] as const) {
      const section = screen.getByTestId(`section-${id}-card`);
      expect(within(section).getByTestId(`${id}-headline`)).toBeInTheDocument();
      const hatches = within(section).getAllByRole('button', { name: /customise/i });
      expect(hatches).toHaveLength(1);
      expect(hatches[0]).toHaveAttribute('aria-expanded', 'false');
    }
    // The full studio is mounted but inert (still reachable).
    expect(isRevealed(screen.getByTestId('recipe-studio-rail'))).toBe(false);
  });

  it('the run trigger lives in ONE persistent run rail', () => {
    renderBuilder();
    const starts = screen.getAllByTestId('start-workflow');
    expect(starts).toHaveLength(1);
    expect(starts[0].closest('.run-bar')).not.toBeNull();
    expect(screen.getByRole('region', { name: /run workflow/i })).toBeInTheDocument();
  });

  it('"+ Add step" opens the Recipe section AND the Step Library', () => {
    renderBuilder();
    fireEvent.click(screen.getByTestId('headline-add-step'));
    expect(isRevealed(screen.getByTestId('recipe-studio-rail'))).toBe(true);
    expect(screen.getByRole('dialog', { name: /step library/i })).toBeInTheDocument();
    // "Add step" does not ask for recommendations.
    expect(screen.getByTestId('recommend-steps')).toHaveAttribute('aria-expanded', 'false');
    // The headline row collapses away once the full studio is in view.
    expect(screen.queryByTestId('recipe-headline')).not.toBeInTheDocument();
  });

  it('one press of "Recommend steps" opens the Step Library with recommendations requested', async () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('offline')));
    vi.stubGlobal('fetch', fetchMock);
    renderBuilder();
    fireEvent.click(screen.getByTestId('headline-recommend-steps'));

    expect(isRevealed(screen.getByTestId('recipe-studio-rail'))).toBe(true);
    expect(screen.getByRole('dialog', { name: /step library/i })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByTestId('recommend-steps')).toHaveAttribute('aria-expanded', 'true'));
    // The request went out (it is refused here: no backend runs under jsdom).
    await waitFor(() => {
      const urls = (fetchMock.mock.calls as unknown as Array<[string]>).map(([url]) => String(url));
      expect(urls.filter((u) => u.includes('/recipes/recommend'))).toHaveLength(1);
    });
  });

  // H-P1-25: "+ Add model" opens the gallery as a sheet on the Recommended
  // subset; the Model panel stays closed so the headline chips remain.
  it('"+ Add model" opens the gallery as a sheet and leaves the Model panel closed', () => {
    renderBuilder();
    fireEvent.click(screen.getByTestId('headline-add-model'));
    const dialog = screen.getByRole('dialog', { name: /add a model/i });
    expect(within(dialog).getByRole('combobox', { name: /filter models by category/i })).toHaveValue('__recommended__');
    const section = screen.getByTestId('section-model-card');
    expect(within(section).queryByRole('button', { name: /close model gallery/i })).not.toBeInTheDocument();
    expect(screen.getByTestId('model-headline')).toBeInTheDocument();
  });

  it('the Model panel, once opened, offers the inline gallery from its own button', () => {
    renderBuilder();
    const section = screen.getByTestId('section-model-card');
    fireEvent.click(within(section).getByRole('button', { name: /customise/i }));
    expect(screen.queryByTestId('headline-add-model')).not.toBeInTheDocument();
    fireEvent.click(within(section).getByRole('button', { name: /open model gallery to add models/i }));
    expect(within(section).getByRole('button', { name: /close model gallery/i })).toBeInTheDocument();
  });

  it('the Execute section shows Budget & safeguards without opening anything', () => {
    renderBuilder();
    const section = screen.getByTestId('section-execute-card');
    const budget = within(section).getByTestId('budget-safeguards');
    expect(isRevealed(budget)).toBe(true);
    expect(within(budget).getByText('Budget & safeguards')).toBeInTheDocument();
    expect(within(budget).getByRole('spinbutton', { name: /maximum total model fits/i })).toHaveValue(100);
    expect(within(budget).getByRole('spinbutton', { name: /^maximum grid size$/i })).toHaveValue(50);
    // Still there once the panel is open.
    fireEvent.click(within(section).getByRole('button', { name: /customise/i }));
    expect(within(section).getAllByTestId('budget-safeguards')).toHaveLength(1);
    // And it is not in the Tuning section.
    expect(within(screen.getByTestId('section-tuning-card')).queryByTestId('budget-safeguards')).toBeNull();
  });

  it('a level left in storage by an earlier version changes nothing', () => {
    renderBuilder();
    const names = () =>
      screen
        .getAllByRole('button')
        .map((b) => b.getAttribute('aria-label') || b.textContent?.trim());
    const fresh = names();
    cleanup();

    localStorage.setItem(
      'workflow-storage',
      JSON.stringify({ state: { builderDepth: 3 }, version: 0 }),
    );
    useWorkflowStore.persist.rehydrate();
    seed();
    renderBuilder();
    expect(names()).toEqual(fresh);
  });

  it('the ⋯ menu opens the Save-as-template form and Clear all asks for confirmation', () => {
    renderBuilder();
    fireEvent.click(screen.getByRole('button', { name: /more workflow actions/i }));
    fireEvent.click(screen.getByRole('menuitem', { name: /save entire workflow configuration/i }));
    expect(screen.getByRole('group', { name: /save workflow as template/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /more workflow actions/i }));
    fireEvent.click(screen.getByRole('menuitem', { name: /clear all workflow configuration/i }));
    expect(screen.getByText('Clear all configuration?')).toBeInTheDocument();
  });
});
