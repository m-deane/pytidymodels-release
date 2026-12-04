/**
 * Formula Grid — load a saved variable shortlist into slots.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { FormulaGridBuilder } from '../FormulaGridBuilder';
import { FormulaGridPreview } from '../FormulaGridPreview';
import { saveVariableShortlist } from '../../../features/workflow/templateStore';
import { useWorkflowStore, type RecipeConfig, type StepConfig } from '../../../store/workflowStore';
import { useNavigationStore } from '../../../store/navigationStore';

beforeEach(() => {
  localStorage.clear();
  useWorkflowStore.getState().resetWorkflow();
  useNavigationStore.setState({
    pendingShortlistId: null,
    openFormulaGrid: false,
    mainSection: 'workflow',
    workflowTab: 'build',
  });
});

function makeStep(): StepConfig {
  return {
    id: 'step-1',
    type: 'step_normalize',
    name: 'step_normalize',
    category: 'normalization',
    columns: 'all_numeric_predictors',
    params: {},
    enabled: true,
  };
}

describe('FormulaGridBuilder — variable shortlist loader', () => {
  it('lists a saved shortlist and loads it as optional slots', () => {
    saveVariableShortlist('Screened vars', 'y', ['x1', 'x2']);

    render(
      <FormulaGridBuilder
        availableColumns={['x1', 'x2', 'x3']}
        targetColumn="y"
        onApply={() => {}}
      />,
    );

    expect(screen.getByTestId('formula-grid-shortlist-loader')).toBeInTheDocument();
    const select = screen.getByTestId('formula-grid-shortlist-select') as HTMLSelectElement;
    expect(select).toHaveTextContent(/Screened vars/);

    fireEvent.change(select, { target: { value: select.options[1].value } });
    fireEvent.click(screen.getByTestId('formula-grid-load-shortlist'));

    expect(screen.getByTestId('formula-grid-shortlist-note')).toHaveTextContent(/combinations/);
    // Optional-slots: 2 variables → 4 formulas (each include/omit).
    expect(screen.getByText(/Will generate 4 formula/)).toBeInTheDocument();
  });

  it('hydrates from a pending navigation shortlist on mount', () => {
    const saved = saveVariableShortlist('From details', 'y', ['x1', 'x2', 'x3']);
    useNavigationStore.setState({ pendingShortlistId: saved.id, openFormulaGrid: true });

    render(
      <FormulaGridBuilder
        availableColumns={['x1', 'x2', 'x3']}
        targetColumn="y"
        onApply={() => {}}
      />,
    );

    expect(screen.getByTestId('formula-grid-shortlist-note')).toHaveTextContent(/3 variables/);
    expect(screen.getByText(/Will generate 8 formula/)).toBeInTheDocument();
    expect(useNavigationStore.getState().pendingShortlistId).toBeNull();
  });

  it('warns when the loaded shortlist outcome and names do not match the current data', () => {
    saveVariableShortlist('Other dataset', 'sales', ['missing_lag'], { fileId: 'file-old' });
    useWorkflowStore.setState({
      dataConfig: {
        ...useWorkflowStore.getState().dataConfig,
        selectedFileId: 'file-new',
        outcomeColumn: 'y',
      },
    });

    render(
      <FormulaGridBuilder
        availableColumns={['x1', 'x2']}
        targetColumn="y"
        onApply={() => {}}
      />,
    );

    const select = screen.getByTestId('formula-grid-shortlist-select') as HTMLSelectElement;
    fireEvent.change(select, { target: { value: select.options[1].value } });
    fireEvent.click(screen.getByTestId('formula-grid-load-shortlist'));

    const warn = screen.getByTestId('formula-grid-shortlist-mismatch');
    expect(warn).toHaveTextContent(/sales/);
    expect(warn).toHaveTextContent(/missing_lag/);
    expect(warn).toHaveTextContent(/different uploaded file/);
  });

  it('all-together mode produces one formula', () => {
    saveVariableShortlist('Together', 'y', ['x1', 'x2']);

    render(
      <FormulaGridBuilder
        availableColumns={['x1', 'x2']}
        targetColumn="y"
        onApply={() => {}}
      />,
    );

    const select = screen.getByTestId('formula-grid-shortlist-select') as HTMLSelectElement;
    fireEvent.change(select, { target: { value: select.options[1].value } });
    fireEvent.click(screen.getByRole('radio', { name: /All together/i }));
    fireEvent.click(screen.getByTestId('formula-grid-load-shortlist'));

    expect(screen.getByText(/Will generate 1 formula/)).toBeInTheDocument();
  });
});

describe('FormulaGridPreview — preserve screening steps', () => {
  function recipeWithSteps(): RecipeConfig {
    return { id: 'recipe-1', name: 'My Recipe', formula: 'y ~ .', steps: [makeStep()] };
  }

  it('copies screening steps onto each formula by default', () => {
    useWorkflowStore.getState().setRecipes([recipeWithSteps()]);
    const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValue(true);

    render(
      <FormulaGridPreview
        formulas={['y ~ x1', 'y ~ x2']}
        target="y"
        onBack={() => {}}
        onApply={() => {}}
      />,
    );

    expect(screen.getByTestId('formula-grid-preserve-steps-ack')).toBeChecked();
    fireEvent.click(screen.getByRole('button', { name: /Apply Grid/i }));

    const after = useWorkflowStore.getState().recipes;
    expect(after).toHaveLength(2);
    expect(after.map((r) => r.formula)).toEqual(['y ~ x1', 'y ~ x2']);
    expect(after[0].steps).toHaveLength(1);
    expect(after[0].steps[0].type).toBe('step_normalize');
    expect(after[1].steps[0].id).not.toBe(after[0].steps[0].id);
    expect(String(confirmSpy.mock.calls[0][0]).toLowerCase()).toContain('copied');
    confirmSpy.mockRestore();
  });

  it('applies empty steps when Keep screening steps is unchecked', () => {
    useWorkflowStore.getState().setRecipes([recipeWithSteps()]);
    const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValue(true);

    render(
      <FormulaGridPreview
        formulas={['y ~ x1']}
        target="y"
        onBack={() => {}}
        onApply={() => {}}
      />,
    );

    fireEvent.click(screen.getByTestId('formula-grid-preserve-steps-ack'));
    fireEvent.click(screen.getByRole('button', { name: /Apply Grid/i }));

    const after = useWorkflowStore.getState().recipes;
    expect(after).toHaveLength(1);
    expect(after[0].steps).toHaveLength(0);
    confirmSpy.mockRestore();
  });

  it('stamps the active shortlist onto applied formula recipes', () => {
    const saved = saveVariableShortlist('Screened vars', 'y', ['x1', 'x2'], undefined, undefined, {
      stage: 'after VIF',
    });
    useWorkflowStore.getState().setActiveShortlistId(saved.id);
    useWorkflowStore.getState().setRecipes([recipeWithSteps()]);
    const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValue(true);

    render(
      <FormulaGridPreview
        formulas={['y ~ x1', 'y ~ x2']}
        target="y"
        onBack={() => {}}
        onApply={() => {}}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: /Apply Grid/i }));

    const after = useWorkflowStore.getState().recipes;
    expect(after).toHaveLength(2);
    expect(after.every((r) => r.sourceShortlist?.id === saved.id)).toBe(true);
    expect(after[0].sourceShortlist?.name).toBe('Screened vars');
    expect(after[0].sourceShortlist?.stage).toBe('after VIF');
    confirmSpy.mockRestore();
  });
});
