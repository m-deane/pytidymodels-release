/**
 * W-12: a step param declared `type: 'columns'` (step_lag Group By) is a column
 * picker fed by the available columns, not a free-text input.
 */
import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

import { StepParamField } from '../stepPresentation';
import { getStepDefinition } from '../../../../data/recipeSteps';
import type { StepConfig } from '../../../../store/workflowStore';

const lagDef = getStepDefinition('step_lag')!;
const groupBy = lagDef.params.find((p) => p.name === 'group_by')!;
const COLS = [
  { name: 'store', dtype: 'string' },
  { name: 'item', dtype: 'string' },
  { name: 'sales', dtype: 'float64' },
];

function step(params: Record<string, unknown> = {}): StepConfig {
  return { id: 's1', type: 'step_lag', name: 'Lag', params, enabled: true, columns: 'all_numeric_predictors' };
}

describe('StepParamField columns picker', () => {
  it('renders one toggle per available column and no free-text input', () => {
    render(
      <StepParamField param={groupBy} step={step()} recipeId="r" outcomeColumn="sales"
        availableColumns={COLS} onUpdate={vi.fn()} />,
    );
    expect(screen.queryByRole('textbox')).not.toBeInTheDocument();
    for (const c of COLS) {
      expect(screen.getByRole('button', { name: c.name })).toHaveAttribute('aria-pressed', 'false');
    }
  });

  it('writes a single pick as a string, two as an array, none as an empty string', () => {
    const onUpdate = vi.fn();
    const { rerender } = render(
      <StepParamField param={groupBy} step={step()} recipeId="r" outcomeColumn={null}
        availableColumns={COLS} onUpdate={onUpdate} />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'store' }));
    expect(onUpdate).toHaveBeenLastCalledWith('r', 's1', { params: { group_by: 'store' } });

    rerender(
      <StepParamField param={groupBy} step={step({ group_by: 'store' })} recipeId="r" outcomeColumn={null}
        availableColumns={COLS} onUpdate={onUpdate} />,
    );
    expect(screen.getByRole('button', { name: 'store' })).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(screen.getByRole('button', { name: 'item' }));
    expect(onUpdate).toHaveBeenLastCalledWith('r', 's1', { params: { group_by: ['store', 'item'] } });
    fireEvent.click(screen.getByRole('button', { name: 'store' }));
    expect(onUpdate).toHaveBeenLastCalledWith('r', 's1', { params: { group_by: '' } });
  });

  it('shows an empty-state hint when no columns are loaded', () => {
    render(
      <StepParamField param={groupBy} step={step()} recipeId="r" outcomeColumn={null}
        availableColumns={[]} onUpdate={vi.fn()} />,
    );
    expect(screen.getByText(/load a dataset/i)).toBeInTheDocument();
  });
});
