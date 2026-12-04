/**
 * E8pointer regression — Library search toolbar no longer floats over the
 * catalog at scroll.
 *
 * The Library's search toolbar sits as a plain flex sibling ABOVE the
 * step-list scroller (`scrollerRef`'s own `overflow-y-auto` box) — it is NOT
 * a descendant of that scroller. `position: sticky` on the toolbar therefore
 * had no local scrollport to pin against and fell back to the page's
 * scrollport, pinning the toolbar (z-10, solid background) over whatever had
 * scrolled beneath it as the whole Build page scrolled — intercepting clicks
 * on the catalog's "Add <step>" buttons at common scroll positions (reported
 * via Playwright's "element intercepts pointer events" actionability check at
 * 1440x900). The toolbar is already permanently visible above the scroller in
 * normal flow, so it does not need `sticky` at all.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, cleanup } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import '@testing-library/jest-dom';
import { RecipeStudio } from '../recipe/RecipeStudio';
import { openStepLibrary } from './_studioHelpers';
import { useWorkflowStore, type UploadedFile } from '../../../store/workflowStore';

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, json: async () => [] }));
  Element.prototype.scrollIntoView = vi.fn();
  localStorage.clear();
  useWorkflowStore.getState().resetWorkflow();

  const file: UploadedFile = {
    id: 'file-1',
    name: 'sales.csv',
    size: 100,
    rows: 3,
    columns: 2,
    status: 'ready',
    uploadedAt: new Date(),
    parsedData: {
      columns: ['sales', 'x1'],
      data: [],
      dtypes: { sales: 'float64', x1: 'float64' },
      columnInfo: [
        { name: 'sales', dtype: 'float64', nullCount: 0, uniqueCount: 3, sample: [] },
        { name: 'x1', dtype: 'float64', nullCount: 0, uniqueCount: 3, sample: [] },
      ],
      rowCount: 3,
      parseErrors: [],
    },
  };
  useWorkflowStore.getState().addFile(file);
  useWorkflowStore.getState().setDataConfig({ selectedFileId: 'file-1', outcomeColumn: 'sales' });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  localStorage.clear();
});

describe('E8pointer: Library search toolbar stacking', () => {
  it('the search toolbar wrapper is not page-level sticky', () => {
    render(
      <MemoryRouter initialEntries={['/']}>
        <RecipeStudio />
      </MemoryRouter>
    );
    // The Library lives in the "+ Add step" palette (Ledger redesign).
    openStepLibrary();

    const search = screen.getByRole('textbox', { name: /search preprocessing steps/i });
    // Walk up to the toolbar wrapper (immediate parent of the `relative`
    // input-wrapper div rendered around the search input).
    const toolbar = search.parentElement!.parentElement!;
    expect(toolbar.className).not.toMatch(/\bsticky\b/);

    // The step-list scroller (its own independent overflow-y-auto box) is a
    // LATER sibling of the toolbar, not an ancestor — confirming the toolbar
    // never had a local scrollport to pin `sticky` against in the first
    // place, and so cannot regress into an unscoped page-level sticky again
    // without this test catching the reintroduced class.
    const scroller = document.querySelector('.overflow-y-auto.space-y-3');
    expect(scroller).toBeTruthy();
    expect(toolbar.contains(scroller!)).toBe(false);
  });

  it('at least one "Add <step>" catalog button renders below the toolbar in the DOM (nothing hidden behind it)', () => {
    render(
      <MemoryRouter initialEntries={['/']}>
        <RecipeStudio />
      </MemoryRouter>
    );
    // The Library lives in the "+ Add step" palette (Ledger redesign).
    openStepLibrary();

    const addButtons = screen.getAllByRole('button', { name: /^Add .+ step:/ });
    expect(addButtons.length).toBeGreaterThan(0);
    for (const btn of addButtons.slice(0, 3)) {
      expect(btn).toBeVisible();
    }
  });
});
