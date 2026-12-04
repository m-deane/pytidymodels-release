/**
 * Recipe Grid Builder (mode D) — confirm before discarding in-progress edits.
 *
 * RecipeGridBuilder's stages[] lives in local state that is lost the moment
 * the component unmounts. The wizard drawer unmounts it on Back, Escape, and
 * backdrop-click with NO confirmation and NO draft persistence — a user who
 * spends time building a multi-stage grid could lose all of it with a single
 * misplaced click. This asserts the "at minimum" fix: Back/Close prompt
 * (mirroring the QW3 confirm-before-overwrite pattern) once the grid has
 * diverged from its initial seed, and do NOT prompt when it hasn't.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import '@testing-library/jest-dom';
import { WorkflowWizard } from '../WorkflowWizard';
import { useWorkflowStore } from '../../../store/workflowStore';

vi.mock('../../../api/formula', () => ({
  generateFormulas: vi.fn().mockResolvedValue({ formulas: [], total: 0 }),
  getFormulaTemplates: vi.fn().mockResolvedValue([]),
  validateFormula: vi.fn().mockResolvedValue({ valid: true }),
}));
vi.mock('../../../api/wizard', () => ({
  generateWizardWorkflows: vi.fn().mockResolvedValue({ total: 0, modeling_goal: 'prediction', workflows: [] }),
}));

let confirmSpy: ReturnType<typeof vi.spyOn>;

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
  confirmSpy = vi.spyOn(window, 'confirm');
});

afterEach(() => {
  confirmSpy.mockRestore();
  cleanup();
});

const COLUMNS = ['sales', 'x1', 'x2'];

// initialMode is typed WizardMode ('select'|'modeA'|'modeB'|'modeC'|'modeD')
// on WorkflowWizard, but the exported prop type isn't re-exported here — cast
// through the component's own prop shape is unnecessary; 'modeD' is a valid
// literal for the prop.
function renderAtModeD(onClose: () => void = () => {}) {
  return render(
    <WorkflowWizard
      isOpen
      onClose={onClose}
      availableColumns={COLUMNS}
      targetColumn="sales"
      initialMode={'modeD' as never}
    />
  );
}

describe('Recipe Grid Builder — confirm before discarding unsaved edits', () => {
  it('lands on the Recipe Grid Builder at modeD', () => {
    renderAtModeD();
    expect(screen.getByRole('heading', { level: 2, name: /Recipe Grid Builder/i })).toBeInTheDocument();
  });

  it('Back does NOT prompt when the grid is untouched (still the seed)', () => {
    renderAtModeD();
    fireEvent.click(screen.getByRole('button', { name: /Go back/i }));
    expect(confirmSpy).not.toHaveBeenCalled();
  });

  it('Back PROMPTS once a stage has been added, and stays on modeD when declined', () => {
    renderAtModeD();
    fireEvent.click(screen.getByTestId('recipe-grid-add-stage'));

    confirmSpy.mockReturnValue(false);
    fireEvent.click(screen.getByRole('button', { name: /Go back/i }));

    expect(confirmSpy).toHaveBeenCalledTimes(1);
    expect(String(confirmSpy.mock.calls[0][0]).toLowerCase()).toContain('grid');
    // Declined -- still on the Recipe Grid Builder, not bounced to the AI form.
    expect(screen.getByRole('heading', { level: 2, name: /Recipe Grid Builder/i })).toBeInTheDocument();
  });

  it('Back proceeds to the AI form when the prompt is confirmed', () => {
    renderAtModeD();
    fireEvent.click(screen.getByTestId('recipe-grid-add-stage'));

    confirmSpy.mockReturnValue(true);
    fireEvent.click(screen.getByRole('button', { name: /Go back/i }));

    expect(confirmSpy).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('heading', { level: 2, name: /Describe your goal/i })).toBeInTheDocument();
  });

  it('Close (X button) PROMPTS once dirty, and does NOT call onClose when declined', () => {
    const onClose = vi.fn();
    renderAtModeD(onClose);
    fireEvent.click(screen.getByTestId('recipe-grid-add-stage'));

    confirmSpy.mockReturnValue(false);
    fireEvent.click(screen.getByRole('button', { name: /close wizard/i }));

    expect(confirmSpy).toHaveBeenCalledTimes(1);
    expect(onClose).not.toHaveBeenCalled();
  });

  it('Close proceeds when the prompt is confirmed', () => {
    const onClose = vi.fn();
    renderAtModeD(onClose);
    fireEvent.click(screen.getByTestId('recipe-grid-add-stage'));

    confirmSpy.mockReturnValue(true);
    fireEvent.click(screen.getByRole('button', { name: /close wizard/i }));

    expect(confirmSpy).toHaveBeenCalledTimes(1);
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
