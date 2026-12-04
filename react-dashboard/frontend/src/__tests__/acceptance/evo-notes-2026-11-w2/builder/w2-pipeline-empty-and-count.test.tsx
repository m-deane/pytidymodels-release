/**
 * W2: the Recipe pipeline's empty prompt and step count read correctly.
 *
 * Today an empty pipeline says "Add steps from the library on the left", but
 * the step library is no longer a left column: it opens from the "Add step"
 * button. With one step the badge reads "1 steps".
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import '@testing-library/jest-dom';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { RecipeStudio } from '../../../../features/workflow/recipe/RecipeStudio';
import { seedPreemStore } from './preemStore';

beforeEach(() => {
  // The studio asks the backend for curated templates on mount; there is no
  // backend under jsdom, so the request fails and the local presets are kept.
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, json: async () => [] }));
  Element.prototype.scrollIntoView = vi.fn();
  seedPreemStore();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function renderStudio() {
  render(
    <MemoryRouter>
      <RecipeStudio />
    </MemoryRouter>,
  );
  return screen.getByTestId('recipe-studio-canvas');
}

describe('recipe pipeline', () => {
  it('points an empty pipeline at the Add step button, not a left-hand library', () => {
    const canvas = renderStudio();
    expect(within(canvas).queryByText(/on the left/i)).toBeNull();
    expect(within(canvas).getByText(/add step/i)).toBeInTheDocument();
  });

  it('counts one step as "1 step"', () => {
    const canvas = renderStudio();
    fireEvent.click(screen.getByTestId('toolbar-quick-add-step_lag'));
    expect(within(canvas).getAllByTestId('recipe-step-card')).toHaveLength(1);
    expect(within(canvas).queryByText('1 steps')).toBeNull();
    expect(within(canvas).getByText('1 step')).toBeInTheDocument();
  });
});
