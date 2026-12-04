/**
 * The Step Library as a docked panel of the Recipe Studio.
 *
 * The library used to behave like a popover: any press outside it closed it,
 * so the first click on a pipeline control was swallowed. It is now part of
 * the studio's layout. These tests run the real studio against the real
 * `_md/__data/preem.csv` columns and pin:
 *
 *  1. A press on the pipeline leaves the library open and acts on the control:
 *     one click on a step's Remove removes it.
 *  2. A recommended step is added with the engine's suggested params and
 *     columns, not the catalogue defaults.
 *  3. `recommendRequest` opens the library with the Recommend panel open and
 *     one request sent.
 *  4. A step added from the library is revealed: scrolled into view with
 *     margins that clear the sticky header and run bar, and ringed.
 *  5. The library is docked beside the pipeline on a wide studio and stacked
 *     with a bounded height on a narrow one; it never carries a z-index.
 *  6. While docked, a step's settings open in the library's column (inline,
 *     not a sheet), and closing them brings the library back as it was.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import '@testing-library/jest-dom';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import type { ReactElement } from 'react';

import { RecipeStudio } from '../RecipeStudio';
import { StepLibraryPalette } from '../StepLibraryPalette';
import { RecipeStateProvider } from '../RecipeStateContext';
import { parseCSV } from '../../../../utils/csvParser';
import { useWorkflowStore } from '../../../../store/workflowStore';
import { ApiError } from '../../../../api/client';
import * as recipesApi from '../../../../api/recipes';
import type { RecipeRecommendationsResponse } from '../../../../api/recipes';

vi.mock('../../../../api/recipes', async () => {
  const actual = await vi.importActual<typeof import('../../../../api/recipes')>('../../../../api/recipes');
  return { ...actual, recommendRecipeSteps: vi.fn() };
});
const recommendMock = vi.mocked(recipesApi.recommendRecipeSteps);

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PREEM_CSV = path.resolve(HERE, '../../../../../../../_md/__data/preem.csv');

/**
 * The recommendation engine's own output for preem.csv (outcome `target`,
 * model linear_reg, intent prediction), recorded by calling
 * py_mcp.recommend_engine.build_recommendations on the file: its first
 * "essential" entry. Nothing here is invented.
 */
const PREEM_LAG_RECOMMENDATION: RecipeRecommendationsResponse = {
  essential: [
    {
      step: 'step_lag',
      reason: 'Time series data benefits from lagged features',
      params: { lags: [1, 7, 14] },
      columns:
        'mean_med_diesel_crack_input1_trade_month_lag2, mean_nwe_hsfo_crack_trade_month_lag1, mean_nwe_lsfo_crack_trade_month',
    },
  ],
  recommended: [],
  optional: [],
};

function seedPreem(): void {
  const raw = readFileSync(PREEM_CSV, 'utf8');
  const text = raw.charCodeAt(0) === 0xfeff ? raw.slice(1) : raw;
  const parsed = parseCSV(text, 1000);
  const store = useWorkflowStore.getState();
  store.resetWorkflow();
  store.addFile({
    id: 'preem-file',
    name: 'preem.csv',
    size: text.length,
    rows: parsed.rowCount,
    columns: parsed.columns.length,
    status: 'ready',
    parsedData: parsed,
    uploadedAt: new Date(),
  });
  store.setDataConfig({ selectedFileId: 'preem-file' });
  store.setColumnRole('date', 'date');
  store.setColumnRole('target', 'outcome');
}

function renderStudio(ui: ReactElement = <RecipeStudio />) {
  return render(<MemoryRouter>{ui}</MemoryRouter>);
}

function openLibrary(): HTMLElement {
  fireEvent.click(screen.getByTestId('toolbar-add-step'));
  return screen.getByRole('dialog', { name: 'Step library' });
}

const steps = () => useWorkflowStore.getState().recipes[0].steps;
const scrollIntoView = vi.fn();

beforeEach(() => {
  recommendMock.mockReset();
  scrollIntoView.mockReset();
  // The studio asks the backend for curated templates on mount; none runs here.
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, json: async () => [] }));
  Element.prototype.scrollIntoView = scrollIntoView;
  seedPreem();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('a press outside the library acts on what was pressed', () => {
  it('a pointer-down on the pipeline leaves the library open', () => {
    renderStudio();
    openLibrary();
    fireEvent.pointerDown(screen.getByTestId('recipe-studio-canvas'));
    fireEvent.mouseDown(screen.getByTestId('recipe-studio-canvas'));
    expect(screen.getByRole('dialog', { name: 'Step library' })).toBeInTheDocument();
  });

  it('one click on Remove removes a step while the library is open', () => {
    renderStudio();
    const library = openLibrary();
    fireEvent.click(within(library).getAllByRole('button', { name: /^Add Mean Imputation step/i })[0]);
    fireEvent.click(within(library).getAllByRole('button', { name: /^Add Median Imputation step/i })[0]);
    expect(steps().map((s) => s.name)).toEqual(['Mean Imputation', 'Median Imputation']);

    // A real click starts with a pointer-down; neither closes the library.
    const remove = screen.getByRole('button', { name: 'Remove Mean Imputation step' });
    fireEvent.pointerDown(remove);
    fireEvent.click(remove);

    expect(steps().map((s) => s.name)).toEqual(['Median Imputation']);
    expect(screen.getByRole('dialog', { name: 'Step library' })).toBeInTheDocument();
    expect(screen.getAllByTestId('recipe-step-card')).toHaveLength(1);
  });

  it('closes with ✕, with Escape, and with the Add step toggle', () => {
    renderStudio();
    openLibrary();
    fireEvent.click(screen.getByLabelText('Close step library'));
    expect(screen.queryByRole('dialog', { name: 'Step library' })).toBeNull();
    openLibrary();
    fireEvent.keyDown(document.body, { key: 'Escape' });
    expect(screen.queryByRole('dialog', { name: 'Step library' })).toBeNull();
    openLibrary();
    fireEvent.click(screen.getByTestId('toolbar-add-step'));
    expect(screen.queryByRole('dialog', { name: 'Step library' })).toBeNull();
  });
});

describe('a recommended step keeps the engine\'s suggestion', () => {
  it('is added with the suggested params and columns', async () => {
    recommendMock.mockResolvedValue(PREEM_LAG_RECOMMENDATION);
    renderStudio();
    const library = openLibrary();
    fireEvent.click(within(library).getByTestId('recommend-steps'));
    const add = await within(library).findByRole('button', {
      name: 'Add Lag Features step: Time series data benefits from lagged features',
    });
    fireEvent.click(add);

    expect(steps()).toHaveLength(1);
    const lag = steps()[0];
    expect(lag.type).toBe('step_lag');
    // The engine's lags, in the catalogue's comma-joined form, and its
    // explicit columns in place of the catalogue's default selector.
    expect(lag.params.lags).toBe('1,7,14');
    expect(lag.columns).toEqual([
      'mean_med_diesel_crack_input1_trade_month_lag2',
      'mean_nwe_hsfo_crack_trade_month_lag1',
      'mean_nwe_lsfo_crack_trade_month',
    ]);
  });

  it('a plain catalogue add still uses the catalogue defaults', () => {
    renderStudio();
    const library = openLibrary();
    fireEvent.change(within(library).getByRole('textbox', { name: /search preprocessing steps/i }), {
      target: { value: 'step_lag' },
    });
    fireEvent.click(within(library).getAllByRole('button', { name: /^Add Lag Features step/i })[0]);
    expect(steps()).toHaveLength(1);
    // The catalogue default is a selector, never the engine's explicit columns.
    expect(Array.isArray(steps()[0].columns)).toBe(false);
  });

  it('the palette hands overrides to its onInsert unchanged', async () => {
    recommendMock.mockResolvedValue(PREEM_LAG_RECOMMENDATION);
    const onInsert = vi.fn();
    render(
      <RecipeStateProvider>
        <StepLibraryPalette open onClose={() => {}} onInsert={onInsert} triggerRef={{ current: null }} />
      </RecipeStateProvider>,
    );
    fireEvent.click(screen.getByTestId('recommend-steps'));
    fireEvent.click(await screen.findByRole('button', { name: /^Add Lag Features step: Time series/ }));
    expect(onInsert).toHaveBeenCalledTimes(1);
    const [stepType, overrides] = onInsert.mock.calls[0];
    expect(stepType).toBe('step_lag');
    expect(overrides.params).toEqual({ lags: '1,7,14' });
    expect(overrides.columns).toHaveLength(3);
  });
});

describe('recommendRequest', () => {
  it('opens the library with the Recommend panel open and one request sent', async () => {
    // Refused: no backend runs under jsdom, and no response is made up.
    recommendMock.mockRejectedValue(new ApiError(503, 'no backend in this test'));
    const view = renderStudio(<RecipeStudio recommendRequest={0} />);
    expect(screen.queryByRole('dialog', { name: 'Step library' })).toBeNull();

    view.rerender(
      <MemoryRouter>
        <RecipeStudio recommendRequest={1} />
      </MemoryRouter>,
    );
    const library = screen.getByRole('dialog', { name: 'Step library' });
    await waitFor(() =>
      expect(within(library).getByTestId('recommend-steps')).toHaveAttribute('aria-expanded', 'true'),
    );
    await waitFor(() => expect(recommendMock).toHaveBeenCalledTimes(1));
    expect(recommendMock).toHaveBeenCalledWith(
      expect.objectContaining({ datasetId: 'preem-file', outcome: 'target', modelType: 'linear_reg' }),
    );
  });

  it('is cleared when the library closes: reopening with Add step shows the plain catalogue', async () => {
    recommendMock.mockRejectedValue(new ApiError(503, 'no backend in this test'));
    renderStudio(<RecipeStudio recommendRequest={1} />);
    await waitFor(() => expect(recommendMock).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByLabelText('Close step library'));

    const library = openLibrary();
    expect(within(library).getByTestId('recommend-steps')).toHaveAttribute('aria-expanded', 'false');
    expect(recommendMock).toHaveBeenCalledTimes(1);
  });
});

describe('a step added from the library is revealed', () => {
  it('scrolls the new card into view, clear of the sticky header and run bar, and rings it', () => {
    renderStudio();
    const library = openLibrary();
    scrollIntoView.mockClear();
    fireEvent.click(within(library).getAllByRole('button', { name: /^Add Mean Imputation step/i })[0]);

    const card = screen.getByTestId('recipe-step-card');
    const revealCall = scrollIntoView.mock.contexts.findIndex((el) => el === card);
    expect(revealCall).toBeGreaterThanOrEqual(0);
    expect(scrollIntoView.mock.calls[revealCall][0]).toEqual({ block: 'nearest', behavior: 'auto' });
    // Margins are set before the scroll so "nearest" cannot park the card
    // under the header band or the run bar.
    expect(card.style.scrollMarginTop).toMatch(/^\d+px$/);
    expect(card.style.scrollMarginBottom).toMatch(/^\d+px$/);
    expect(parseInt(card.style.scrollMarginTop, 10)).toBeGreaterThanOrEqual(12);
    expect(parseInt(card.style.scrollMarginBottom, 10)).toBeGreaterThanOrEqual(12);
    expect(card).toHaveAttribute('data-just-added', 'true');
  });

  it('measures the run bar and the header band for those margins', () => {
    const bar = document.createElement('div');
    bar.className = 'run-bar';
    bar.getBoundingClientRect = () => ({ height: 140 }) as DOMRect;
    const band = document.createElement('div');
    band.setAttribute('data-testid', 'builder-header');
    band.getBoundingClientRect = () => ({ height: 48, bottom: 99, top: 51 }) as DOMRect;
    document.body.append(bar, band);
    try {
      renderStudio();
      const library = openLibrary();
      fireEvent.click(within(library).getAllByRole('button', { name: /^Add Mean Imputation step/i })[0]);
      const card = screen.getByTestId('recipe-step-card');
      expect(card.style.scrollMarginBottom).toBe('152px');
      expect(parseInt(card.style.scrollMarginTop, 10)).toBeGreaterThanOrEqual(60);
    } finally {
      bar.remove();
      band.remove();
    }
  });

  it('rings only the card that was just added', () => {
    renderStudio();
    const library = openLibrary();
    fireEvent.click(within(library).getAllByRole('button', { name: /^Add Mean Imputation step/i })[0]);
    fireEvent.click(within(library).getAllByRole('button', { name: /^Add Median Imputation step/i })[0]);
    const cards = screen.getAllByTestId('recipe-step-card');
    expect(cards).toHaveLength(2);
    expect(cards[0]).not.toHaveAttribute('data-just-added');
    expect(cards[1]).toHaveAttribute('data-just-added', 'true');
  });
});

describe('library placement', () => {
  /** Give the studio a measured width (jsdom lays nothing out). */
  function withStudioWidth(px: number, run: () => void): void {
    const original = HTMLElement.prototype.getBoundingClientRect;
    HTMLElement.prototype.getBoundingClientRect = function (this: HTMLElement) {
      const base = original.call(this);
      return this.getAttribute('data-testid') === 'recipe-studio' ? ({ ...base, width: px } as DOMRect) : base;
    };
    try {
      run();
    } finally {
      HTMLElement.prototype.getBoundingClientRect = original;
    }
  }

  it('docks beside the pipeline on a wide studio, with the compact category strip', () => {
    withStudioWidth(1154, () => {
      renderStudio();
      const library = openLibrary();
      expect(screen.getByTestId('recipe-studio-body')).toHaveAttribute('data-library', 'docked');
      expect(screen.getByTestId('recipe-studio-body').className).toContain('grid-cols-');
      expect(library).toHaveAttribute('data-layout', 'docked');
      // The side column (library, or a step's settings) sticks under the header.
      expect(screen.getByTestId('recipe-studio-side').className).toContain('sticky');
      // Compact: chips at every width, no side rail.
      expect(within(library).getByTestId('library-category-chips').className).not.toContain('md:hidden');
      expect(within(library).getByTestId('library-category-rail').className).not.toContain('md:flex');
      // The docked column is height-critical, so the library's own title bar
      // is dropped (the panel is already labelled).
      expect(within(library).queryByText('Step Library')).toBeNull();
    });
  });

  it('stacks above the pipeline on a narrow studio', () => {
    withStudioWidth(900, () => {
      renderStudio();
      const library = openLibrary();
      expect(screen.getByTestId('recipe-studio-body')).toHaveAttribute('data-library', 'stacked');
      expect(screen.getByTestId('recipe-studio-body').className).not.toContain('grid-cols-');
      expect(library).toHaveAttribute('data-layout', 'stacked');
      expect(screen.getByTestId('recipe-studio-side').className).not.toContain('sticky');
      expect(within(library).getByText('Step Library')).toBeInTheDocument();
      // Stacked first in the flow: the library precedes the pipeline.
      const rail = screen.getByTestId('recipe-studio-rail');
      expect(library.compareDocumentPosition(rail) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    });
  });

  it('never carries a z-index, docked or stacked, so it cannot paint over the run bar', () => {
    for (const width of [1154, 900]) {
      withStudioWidth(width, () => {
        renderStudio();
        const library = openLibrary();
        expect(library.className).not.toMatch(/(^|\s)z-/);
        expect(library.style.zIndex).toBe('');
        const side = screen.getByTestId('recipe-studio-side');
        expect(side.className).not.toMatch(/(^|\s)z-/);
        expect(side.style.zIndex).toBe('');
      });
      cleanup();
    }
  });

  it('bounds its height from the builder scroller, stacked and docked', () => {
    // A scroller 800px tall, the 52px shell header, a 48px builder band stuck
    // under it (bottom edge at 100px) and a 140px run bar.
    const scroller = document.createElement('main');
    scroller.id = 'main-content';
    Object.defineProperty(scroller, 'clientHeight', { value: 800, configurable: true });
    scroller.getBoundingClientRect = () => ({ top: 0, height: 800 }) as DOMRect;
    const band = document.createElement('div');
    band.setAttribute('data-testid', 'builder-header');
    // Not stuck yet (the page is at the top): the band is further down the
    // page than where it will sit, which must not change the result.
    band.getBoundingClientRect = () => ({ height: 48, bottom: 182, top: 134 }) as DOMRect;
    const bar = document.createElement('div');
    bar.className = 'run-bar';
    bar.getBoundingClientRect = () => ({ height: 140 }) as DOMRect;
    document.body.append(scroller, band, bar);
    try {
      withStudioWidth(900, () => {
        renderStudio();
        const library = openLibrary();
        // The gap between band and run bar is 800 - 112 - 140 - 12 = 536. A
        // stacked library wants 60% of the visible area (480) or, on a screen
        // this short, room for a 260px list (300 + 260 = 560), and never more
        // than the gap: 536. The list gets what is left after the rest of the
        // panel (300px until measured, plus the 2px border).
        expect(library.style.maxHeight).toBe('536px');
        expect(library.style.getPropertyValue('--step-library-list-max-h')).toBe('234px');
      });
      cleanup();
      withStudioWidth(1154, () => {
        renderStudio();
        const library = openLibrary();
        // Docked: the whole gap between header and run bar, pinned under the band.
        expect(library.style.maxHeight).toBe('536px');
        // 12px under where the band sits once stuck (52 + 48), whatever the
        // scroll position was when the library opened.
        expect(screen.getByTestId('recipe-studio-side').style.top).toBe('112px');
        expect(library.style.getPropertyValue('--step-library-list-max-h')).toBe('234px');
        // The row keeps the side column's full height while a step's settings
        // (shorter than the library) are shown in it.
        expect(screen.getByTestId('recipe-studio-body').style.minHeight).toBe('536px');
      });
    } finally {
      scroller.remove();
      band.remove();
      bar.remove();
    }
  });
});

describe('step settings while the library is docked', () => {
  function withStudioWidth(px: number, run: () => void): void {
    const original = HTMLElement.prototype.getBoundingClientRect;
    HTMLElement.prototype.getBoundingClientRect = function (this: HTMLElement) {
      const base = original.call(this);
      return this.getAttribute('data-testid') === 'recipe-studio' ? ({ ...base, width: px } as DOMRect) : base;
    };
    try {
      run();
    } finally {
      HTMLElement.prototype.getBoundingClientRect = original;
    }
  }

  it('open in the library\'s column, inline, and the library returns when they close', () => {
    withStudioWidth(1154, () => {
      renderStudio();
      const library = openLibrary();
      fireEvent.change(within(library).getByRole('textbox', { name: /search preprocessing steps/i }), {
        target: { value: 'imputation' },
      });
      fireEvent.click(within(library).getAllByRole('button', { name: /^Add Mean Imputation step/i })[0]);

      // Open the step's settings from its card.
      fireEvent.click(screen.getByRole('button', { name: 'Open settings for Mean Imputation' }));
      const side = screen.getByTestId('recipe-studio-side');
      const drawer = within(side).getByTestId('recipe-inspector-drawer');
      expect(drawer).toBeInTheDocument();
      // Inline: no "Step settings" sheet, and the pipeline keeps its column.
      expect(screen.queryByRole('dialog', { name: /step settings/i })).toBeNull();
      expect(screen.getByTestId('recipe-studio-body').className).toContain('grid-cols-');
      // The library is still mounted (state kept) but out of sight.
      const hiddenLibrary = within(side).getByTestId('step-library-palette');
      expect(hiddenLibrary).toHaveAttribute('hidden');
      expect(screen.queryByRole('dialog', { name: 'Step library' })).toBeNull();

      // Escape does not close a library the user cannot see.
      fireEvent.keyDown(document.body, { key: 'Escape' });
      expect(within(side).getByTestId('step-library-palette')).toBeInTheDocument();

      // Closing the settings brings the library back with its search text.
      fireEvent.click(within(drawer).getByRole('button', { name: 'Close inspector' }));
      const back = screen.getByRole('dialog', { name: 'Step library' });
      expect(back).not.toHaveAttribute('hidden');
      expect(within(back).getByRole('textbox', { name: /search preprocessing steps/i })).toHaveValue('imputation');
      expect(screen.queryByTestId('recipe-inspector-drawer')).toBeNull();
    });
  });

  it('a quick-add from the toolbar opens that step\'s settings in the side column too', () => {
    withStudioWidth(1154, () => {
      renderStudio();
      openLibrary();
      fireEvent.click(screen.getByTestId('toolbar-quick-add-step_lag'));
      const side = screen.getByTestId('recipe-studio-side');
      expect(within(side).getByTestId('recipe-inspector-drawer')).toBeInTheDocument();
      expect(screen.queryByRole('dialog', { name: /step settings/i })).toBeNull();
    });
  });

  it('on a narrow studio the stacked library stays put and the settings open as a sheet', () => {
    withStudioWidth(700, () => {
      renderStudio();
      const library = openLibrary();
      fireEvent.click(within(library).getAllByRole('button', { name: /^Add Mean Imputation step/i })[0]);
      fireEvent.click(screen.getByRole('button', { name: 'Open settings for Mean Imputation' }));
      expect(screen.getByRole('dialog', { name: /step settings/i })).toBeInTheDocument();
      expect(screen.getByTestId('step-library-palette')).not.toHaveAttribute('hidden');
    });
  });
});
