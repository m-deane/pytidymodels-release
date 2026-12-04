/**
 * Recipe Studio — Library step search.
 *
 * Pins the behaviour of the Library's search/filter input (the left-rail step
 * picker's primary find affordance):
 *
 *  1. NAME / TYPE / DESCRIPTION matching (the original substring search).
 *  2. KEYWORD (synonym/alias) matching — a user can type a synonym that does
 *     NOT appear in the step's name/type/description (e.g. "standardize" or
 *     "zscore" → step_normalize, "one-hot" → step_dummy) and still find it.
 *     The synonyms come from STEP_KEYWORDS, stamped onto each step's `keywords`.
 *  3. CATEGORY matching — searching a category name ("imputation") keeps every
 *     step in that category, with its sticky category header preserved.
 *  4. EMPTY STATE — a no-match query shows the "No steps found" state.
 *  5. CLEAR BUTTON — appears only while there is a query, and resets the filter.
 *  6. CASE INSENSITIVITY — upper/mixed-case queries match the same steps.
 *
 * Like the sibling studio tests this renders RecipeStudio (the sole recipe
 * builder) so the search is exercised through the real wired shell.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import '@testing-library/jest-dom';
import type { ReactElement } from 'react';
import { RecipeStudio } from '../recipe/RecipeStudio';
import { openStepLibrary } from './_studioHelpers';
import {
  useWorkflowStore,
  type RecipeConfig,
  type StepConfig,
  type UploadedFile,
} from '../../../store/workflowStore';
import { ALL_STEPS, getStepDefinition } from '../../../data/recipeSteps';

// The Library is a palette behind "+ Add step" (Ledger redesign) — every test
// here exercises the search box, so open the palette right after render.
function renderStudio(ui: ReactElement = <RecipeStudio />) {
  const result = render(<MemoryRouter initialEntries={['/']}>{ui}</MemoryRouter>);
  openStepLibrary();
  return result;
}

function getSearch(): HTMLInputElement {
  return screen.getByRole('textbox', {
    name: /search preprocessing steps/i,
  }) as HTMLInputElement;
}

/** Escape a literal string for use inside a RegExp (step names contain `()`). */
function escapeRe(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/**
 * Assert the Library renders an "Add <step> step" card for the given step type
 * (the card aria-label is `Add ${name} step: ${description}`). Derives the name
 * from the real catalog so the matcher never drifts from the data.
 */
function expectStepCardPresent(type: string): void {
  const def = getStepDefinition(type);
  expect(def, `${type} should exist in the catalog`).toBeDefined();
  const re = new RegExp(`add ${escapeRe(def!.name)} step`, 'i');
  expect(screen.getAllByRole('button', { name: re }).length).toBeGreaterThan(0);
}

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, json: async () => [] }));
  // scroll-spy / scrollIntoView are touched on mount; jsdom lacks the impl.
  Element.prototype.scrollIntoView = vi.fn();
  localStorage.clear();
  useWorkflowStore.getState().resetWorkflow();
  seedDataAndRecipe();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  localStorage.clear();
});

function seedDataAndRecipe() {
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
      data: [],
      dtypes: { sales: 'float64', x1: 'float64', x2: 'float64' },
      columnInfo: [
        { name: 'sales', dtype: 'float64', nullCount: 0, uniqueCount: 3, sample: [] },
        { name: 'x1', dtype: 'float64', nullCount: 0, uniqueCount: 3, sample: [] },
        { name: 'x2', dtype: 'float64', nullCount: 0, uniqueCount: 3, sample: [] },
      ],
      rowCount: 3,
      parseErrors: [],
    },
  };
  useWorkflowStore.getState().addFile(file);
  useWorkflowStore.getState().setDataConfig({
    selectedFileId: 'file-1',
    outcomeColumn: 'sales',
  });
  const steps: StepConfig[] = [
    {
      id: 'step-1',
      type: 'step_normalize',
      name: 'Normalize',
      category: 'Normalization',
      columns: 'all_numeric_predictors',
      params: {},
      enabled: true,
    },
  ];
  const recipe: RecipeConfig = {
    id: 'recipe-1',
    name: 'My Recipe',
    formula: 'sales ~ .',
    steps,
  };
  useWorkflowStore.getState().setRecipes([recipe]);
}

// ---------------------------------------------------------------------------
// Pure-data assertions: the catalog enrichment that powers the search.
// ---------------------------------------------------------------------------

describe('recipeSteps — search keyword enrichment (STEP_KEYWORDS → keywords)', () => {
  it('stamps curated synonyms onto high-value steps', () => {
    const normalize = getStepDefinition('step_normalize');
    expect(normalize?.keywords).toBeDefined();
    expect(normalize!.keywords).toEqual(
      expect.arrayContaining(['standardize', 'zscore']),
    );

    const dummy = getStepDefinition('step_dummy');
    expect(dummy?.keywords).toEqual(expect.arrayContaining(['one-hot']));

    const pca = getStepDefinition('step_pca');
    expect(pca?.keywords).toEqual(expect.arrayContaining(['principal component']));
  });

  it('leaves keywords undefined for steps with no curated synonyms (graceful)', () => {
    // A step intentionally absent from STEP_KEYWORDS must still be well-formed,
    // it just carries no `keywords` (search falls back to name/type/description).
    const withoutKeywords = ALL_STEPS.find((s) => s.keywords === undefined);
    expect(withoutKeywords).toBeDefined();
  });

  it('every keywords entry (when present) is a non-empty array of strings', () => {
    for (const step of ALL_STEPS) {
      if (step.keywords === undefined) continue;
      expect(Array.isArray(step.keywords)).toBe(true);
      expect(step.keywords.length).toBeGreaterThan(0);
      for (const kw of step.keywords) {
        expect(typeof kw).toBe('string');
        expect(kw.length).toBeGreaterThan(0);
      }
    }
  });
});

// ---------------------------------------------------------------------------
// UI assertions: the search input filtering the catalog through the real shell.
// ---------------------------------------------------------------------------

describe('Recipe Studio — Library search', () => {
  it('matches a step by its human name', () => {
    renderStudio();
    fireEvent.change(getSearch(), { target: { value: 'normalize' } });
    // The Normalize (Z-Score) step card is reachable as an "Add … step" button.
    expectStepCardPresent('step_normalize');
  });

  it('matches a step by a SYNONYM that is not in its name/type/description', () => {
    renderStudio();
    // "one-hot" appears ONLY in step_dummy's keywords — its name is "Dummy
    // Encoding" and its description never says "one-hot". A match here proves
    // the keyword dimension is wired into the search predicate.
    const dummy = getStepDefinition('step_dummy')!;
    const haystack =
      `${dummy.name} ${dummy.type} ${dummy.description}`.toLowerCase();
    expect(haystack.includes('one-hot')).toBe(false); // guard: synonym-only
    fireEvent.change(getSearch(), { target: { value: 'one-hot' } });
    expectStepCardPresent('step_dummy');
  });

  it('matches steps by CATEGORY name and preserves the category header', () => {
    renderStudio();
    fireEvent.change(getSearch(), { target: { value: 'imputation' } });
    // Every Imputation step survives; assert a representative one is present.
    const imputeMean = getStepDefinition('step_impute_mean');
    expect(imputeMean).toBeDefined();
    expect(
      screen.getAllByRole('button', {
        name: new RegExp(`add ${imputeMean!.name} step`, 'i'),
      }).length,
    ).toBeGreaterThan(0);
    // The category header itself remains rendered for the matching group.
    expect(screen.getAllByText('Imputation').length).toBeGreaterThan(0);
    // And a step from an unrelated category is filtered out.
    expect(
      screen.queryByRole('button', { name: /add lag features step/i }),
    ).not.toBeInTheDocument();
  });

  it('is case-insensitive', () => {
    renderStudio();
    // Upper-case synonym still resolves step_normalize via its keywords.
    fireEvent.change(getSearch(), { target: { value: 'STANDARDIZE' } });
    expectStepCardPresent('step_normalize');
  });

  it('shows the empty state for a no-match query', () => {
    renderStudio();
    fireEvent.change(getSearch(), { target: { value: 'zzzznomatch' } });
    expect(screen.getByText(/No steps found matching/i)).toBeInTheDocument();
  });

  it('shows a clear button only while there is a query, and it resets the filter', () => {
    renderStudio();
    const search = getSearch();
    // No clear button before typing.
    expect(
      screen.queryByRole('button', { name: /clear search/i }),
    ).not.toBeInTheDocument();

    fireEvent.change(search, { target: { value: 'zzzznomatch' } });
    expect(screen.getByText(/No steps found matching/i)).toBeInTheDocument();

    const clear = screen.getByRole('button', { name: /clear search/i });
    fireEvent.click(clear);

    // Filter reset: the input is empty and the empty state is gone.
    expect(search.value).toBe('');
    expect(screen.queryByText(/No steps found matching/i)).not.toBeInTheDocument();
  });

  it('the search input carries an accessible label and a status live region', () => {
    renderStudio();
    const search = getSearch();
    // aria-describedby points at a status region announcing result counts.
    const describedBy = search.getAttribute('aria-describedby');
    expect(describedBy).toBeTruthy();
    expect(document.getElementById(describedBy!)).toBeInTheDocument();
  });
});
