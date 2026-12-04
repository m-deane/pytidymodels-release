/**
 * RecipeGridBuilder — the wired builder + preview + apply path.
 *
 * Asserts:
 *  - the live count badge reflects the seed grid and updates when a param is
 *    flipped to "multiple values" and values are added (parameter combinations);
 *  - a skip/None alternative produces with-step AND without-step variants in the
 *    preview;
 *  - Apply APPENDS N populated-step RecipeConfigs to the store via addRecipe
 *    (non-destructive over the existing seed recipe), and sets cross mode.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { RecipeGridBuilder } from '../RecipeGridBuilder';
import { useWorkflowStore } from '../../../store/workflowStore';

function renderBuilder() {
  return render(
    <RecipeGridBuilder availableColumns={['x1', 'x2']} targetColumn="y" onApply={() => {}} />,
  );
}

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
});

describe('RecipeGridBuilder — live count', () => {
  it('starts with the seed grid count (scale × [pca, skip] = 1 × 2 = 2)', () => {
    renderBuilder();
    const badge = screen.getByTestId('recipe-grid-count');
    expect(badge).toHaveTextContent('Will generate 2 recipes');
  });

  it('flipping a param to multi + adding a value updates the count (the headline)', () => {
    renderBuilder();
    const badge = screen.getByTestId('recipe-grid-count');
    expect(badge).toHaveTextContent('2 recipes');

    // The seed "reduce" stage's first alternative is StepPCA. Step params are
    // collapsed by default (declutter) — expand the pca alternative first, then
    // flip num_comp to multiple values. The seed single value becomes the first
    // list entry.
    fireEvent.click(screen.getByTestId('grid-alternative-toggle-step_pca'));
    const toggle = screen.getByTestId('grid-param-multi-toggle-step_pca-num_comp');
    fireEvent.click(toggle);

    // Now: 1 (scale) × [pca(1 value) + skip] = still 2 (one value so far).
    expect(badge).toHaveTextContent('2 recipes');

    // Add a second num_comp value → pca alternative now contributes 2 → stage
    // 'reduce' = 2 (pca) + 1 (skip) = 3 → 1 × 3 = 3.
    const addValue = screen.getByTestId('grid-param-add-value-step_pca-num_comp');
    fireEvent.click(addValue);
    expect(badge).toHaveTextContent('3 recipes');

    // A third value → 3 (pca) + 1 (skip) = 4.
    fireEvent.click(addValue);
    expect(badge).toHaveTextContent('4 recipes');
  });

  it('the pca alternative shows its own × {count} contribution badge', () => {
    renderBuilder();
    // Params are collapsed by default — expand the pca alternative first.
    fireEvent.click(screen.getByTestId('grid-alternative-toggle-step_pca'));
    fireEvent.click(screen.getByTestId('grid-param-multi-toggle-step_pca-num_comp'));
    fireEvent.click(screen.getByTestId('grid-param-add-value-step_pca-num_comp'));
    // The first alternative card (StepPCA) now contributes × 2.
    const altCounts = screen.getAllByTestId('grid-alternative-count');
    expect(altCounts.some((el) => el.textContent?.includes('× 2'))).toBe(true);
  });
});

describe('RecipeGridBuilder — preview + skip variants', () => {
  it('preview lists with-step AND without-step variants for the [pca, skip] stage', () => {
    renderBuilder();
    fireEvent.click(screen.getByTestId('recipe-grid-generate'));

    // Seed grid = scale(normalize) × [pca, skip] = 2 recipes.
    expect(screen.getByTestId('recipe-grid-preview-count')).toHaveTextContent('2 recipes');

    const rows = screen.getAllByTestId('recipe-grid-preview-row');
    expect(rows).toHaveLength(2);

    // The seed grid is scale(normalize) × [pca, skip], so BOTH variants carry
    // the scale step; the skip alternative produces the WITHOUT-pca variant and
    // the step alternative produces the WITH-pca variant.
    const rowText = rows.map((r) => r.textContent ?? '');
    const withPca = rowText.filter((t) => /pca/.test(t));
    const withoutPca = rowText.filter((t) => !/pca/.test(t));
    expect(withPca).toHaveLength(1); // with the pca step
    expect(withoutPca).toHaveLength(1); // without it (skip option)
    // Every variant still carries the always-present scale step.
    expect(rowText.every((t) => /normalize/.test(t))).toBe(true);
  });
});

describe('RecipeGridBuilder — apply appends populated recipes', () => {
  it('Apply adds N populated-step RecipeConfigs via addRecipe and sets cross mode', () => {
    // Store starts with exactly the seed recipe.
    expect(useWorkflowStore.getState().recipes).toHaveLength(1);
    const onApply = vi.fn();

    render(
      <RecipeGridBuilder availableColumns={['x1', 'x2']} targetColumn="y" onApply={onApply} />,
    );

    fireEvent.click(screen.getByTestId('recipe-grid-generate'));
    // Default apply mode is APPEND.
    fireEvent.click(screen.getByTestId('recipe-grid-apply'));

    expect(onApply).toHaveBeenCalledTimes(1);

    const after = useWorkflowStore.getState().recipes;
    // 1 seed + 2 generated = 3 (non-destructive append).
    expect(after).toHaveLength(3);

    // The seed recipe survives at the front.
    expect(after[0].id).toBe('recipe-1');

    // The two appended recipes carry the inherited formula `y ~ .`.
    const appended = after.slice(1);
    appended.forEach((r) => expect(r.formula).toBe('y ~ .'));

    // Every appended recipe has POPULATED steps[] (the seed grid always applies
    // the scale step) — the load-bearing divergence from the formula grid's
    // empty steps[].
    appended.forEach((r) => expect(r.steps.length).toBeGreaterThan(0));

    // The pca variant carries the populated pca step with resolved params +
    // leak-safe columns.
    const pcaRecipe = appended.find((r) => r.steps.some((s) => s.type === 'step_pca'));
    expect(pcaRecipe).toBeDefined();
    const pcaStep = pcaRecipe!.steps.find((s) => s.type === 'step_pca')!;
    expect(pcaStep.params).toHaveProperty('num_comp');
    expect(pcaStep.columns).toBe('all_numeric_predictors');
    expect(pcaStep.enabled).toBe(true);

    // The skip variant omits the pca step but still carries the scale step.
    const withoutPca = appended.find((r) => !r.steps.some((s) => s.type === 'step_pca'));
    expect(withoutPca).toBeDefined();
    expect(withoutPca!.steps.some((s) => s.type === 'step_normalize')).toBe(true);

    // Cross mode set so recipes × models fan out.
    expect(useWorkflowStore.getState().workflowSetConfig.mode).toBe('cross');
  });

  it('the Replace toggle replaces the seed recipe instead of appending', () => {
    expect(useWorkflowStore.getState().recipes).toHaveLength(1);
    const onApply = vi.fn();

    render(
      <RecipeGridBuilder availableColumns={['x1', 'x2']} targetColumn="y" onApply={onApply} />,
    );

    fireEvent.click(screen.getByTestId('recipe-grid-generate'));
    // Switch to Replace. The seed recipe is empty (not user-built) so no confirm.
    fireEvent.click(screen.getByTestId('recipe-grid-replace-toggle'));
    fireEvent.click(screen.getByTestId('recipe-grid-apply'));

    expect(onApply).toHaveBeenCalledTimes(1);
    const after = useWorkflowStore.getState().recipes;
    // Replaced: only the 2 generated recipes remain (seed discarded).
    expect(after).toHaveLength(2);
    expect(after.some((r) => r.id === 'recipe-1')).toBe(false);
  });
});
