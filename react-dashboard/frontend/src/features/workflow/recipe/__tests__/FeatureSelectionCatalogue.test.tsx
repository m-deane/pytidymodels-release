import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

const getFeatureSelectionCatalogue = vi.fn();
vi.mock('../../../../api/featureSelectionCatalogue', () => ({
  getFeatureSelectionCatalogue: () => getFeatureSelectionCatalogue(),
}));

vi.mock('../../../../data/recipeSteps', () => ({
  getStepDefinition: (type: string) =>
    type === 'step_zv' ? { type, disabled: false } : type === 'step_gone' ? undefined : { type, disabled: true },
}));

import { FeatureSelectionCatalogue } from '../FeatureSelectionCatalogue';

describe('FeatureSelectionCatalogue', () => {
  beforeEach(() => {
    getFeatureSelectionCatalogue.mockReset();
    getFeatureSelectionCatalogue.mockResolvedValue([
      {
        group: 'Unsupervised filters',
        step: 'step_zv',
        role: 'Remove zero variance columns.',
        class_name: 'StepZv',
        implementation: 'py_recipes/steps/filters.py',
        needs_outcome: false,
        allowlist: false,
        test: 'tests/test_recipes/test_filters.py',
        studio: 'yes',
        mcp: 'filtering',
        textbook: 'chapter',
        status: 'exposed',
      },
      {
        group: 'Supervised filters',
        step: 'step_pvalue',
        role: 'Drop weak p-values.',
        class_name: 'StepPvalue',
        implementation: 'py_recipes/steps/filters.py',
        needs_outcome: true,
        allowlist: true,
        test: 'tests/test_recipes/test_filters.py',
        studio: 'disabled',
        mcp: 'filtering',
        textbook: 'chapter',
        status: 'exposed',
      },
    ]);
  });

  it('filters the catalogue and inserts an enabled studio step', async () => {
    const onInsert = vi.fn();
    render(<FeatureSelectionCatalogue onInsert={onInsert} />);
    fireEvent.click(screen.getByRole('button', { name: 'Feature-selection catalogue' }));
    expect(await screen.findByText('step_zv')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Filter feature-selection catalogue'), {
      target: { value: 'zero variance' },
    });
    expect(screen.queryByText('step_pvalue')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Add step_zv' }));
    expect(onInsert).toHaveBeenCalledWith('step_zv');
  });

  it('disables Add when the studio step is disabled', async () => {
    render(<FeatureSelectionCatalogue onInsert={vi.fn()} />);
    fireEvent.click(screen.getByRole('button', { name: 'Feature-selection catalogue' }));
    expect(await screen.findByRole('button', { name: 'Add step_pvalue' })).toBeDisabled();
  });
});
