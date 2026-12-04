import '@testing-library/jest-dom';
/**
 * Curated Recipe Grid stage templates — the built-in "starter gallery" that
 * fills the gap RecipeGridTemplateManager's own header comment used to flag
 * ("unlike RecipeTemplateManager there are no curated presets for grids").
 *
 * Distinct from recipeGridStageTemplates.test.tsx (user-saved stage
 * templates) and recipeGridTemplates.test.tsx (whole-grid templates). This
 * pins the curated gallery on two levels:
 *
 *   A. Data level (curatedRecipeGridStageTemplates.ts):
 *      - every stepType referenced by every category resolves to a real
 *        catalog entry (getStepDefinition) — no typo'd/renamed step type;
 *      - buildCuratedGridStage produces one alternative per stepType plus
 *        exactly one trailing skip, with unique ids and no dead params (every
 *        alternative's params come straight from seedGridParams, so they can
 *        never drift from the step's real signature — see
 *        curatedRecipePresets.test.ts for the class of bug this avoids);
 *      - category ids are unique (they're used as React keys).
 *
 *   B. Wired level (GridStageTemplateManager -> RecipeGridBuilder):
 *      - the "Add stage from template" menu lists a curated section distinct
 *        from "Your stage templates";
 *      - picking a curated entry appends a new stage (fresh ids,
 *        non-destructive), matching the user-template insert behaviour;
 *      - inserting a curated stage never writes to templateStore/localStorage
 *        — curated entries are not saved/rename/delete-able.
 */
import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, within } from '@testing-library/react';
import { getStepDefinition } from '../../../data/recipeSteps';
import {
  buildCuratedGridStage,
  CURATED_GRID_STAGE_TEMPLATES,
} from '../curatedRecipeGridStageTemplates';
import { getSavedGridStageTemplates, TEMPLATES_KEY } from '../../../features/workflow/templateStore';
import { RecipeGridBuilder } from '../RecipeGridBuilder';
import { useWorkflowStore } from '../../../store/workflowStore';

// ===========================================================================
// A. Data level
// ===========================================================================

describe('CURATED_GRID_STAGE_TEMPLATES — category/step integrity', () => {
  it('every category has a unique id and a non-empty step list', () => {
    const ids = CURATED_GRID_STAGE_TEMPLATES.map((t) => t.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const tmpl of CURATED_GRID_STAGE_TEMPLATES) {
      expect(tmpl.stepTypes.length).toBeGreaterThan(0);
    }
  });

  it('every referenced step type resolves to a real catalog entry', () => {
    const missing: string[] = [];
    for (const tmpl of CURATED_GRID_STAGE_TEMPLATES) {
      for (const stepType of tmpl.stepTypes) {
        if (!getStepDefinition(stepType)) missing.push(`${tmpl.id}:${stepType}`);
      }
    }
    expect(missing).toEqual([]);
  });

  it('no category repeats the same step type twice', () => {
    for (const tmpl of CURATED_GRID_STAGE_TEMPLATES) {
      expect(new Set(tmpl.stepTypes).size).toBe(tmpl.stepTypes.length);
    }
  });
});

describe('buildCuratedGridStage', () => {
  it('produces one step alternative per stepType plus exactly one trailing skip', () => {
    const tmpl = CURATED_GRID_STAGE_TEMPLATES.find((t) => t.id === 'curated-normalization')!;
    const stage = buildCuratedGridStage(tmpl);

    expect(stage.name).toBe('Normalization');
    expect(stage.alternatives).toHaveLength(tmpl.stepTypes.length + 1);

    const stepAlts = stage.alternatives.filter((a) => a.kind === 'step');
    const skipAlts = stage.alternatives.filter((a) => a.kind === 'skip');
    expect(stepAlts.map((a) => a.stepType)).toEqual(tmpl.stepTypes);
    expect(skipAlts).toHaveLength(1);
    expect(stage.alternatives.at(-1)?.kind).toBe('skip');
  });

  it('every step alternative carries only params from that step\'s real catalog signature', () => {
    for (const tmpl of CURATED_GRID_STAGE_TEMPLATES) {
      const stage = buildCuratedGridStage(tmpl);
      for (const alt of stage.alternatives) {
        if (alt.kind !== 'step' || !alt.stepType) continue;
        const def = getStepDefinition(alt.stepType);
        const validNames = new Set((def?.params ?? []).map((p) => p.name));
        const altNames = alt.params.map((p) => p.name);
        const unknown = altNames.filter((n) => !validNames.has(n));
        expect(unknown, `${alt.stepType} has unknown seeded params`).toEqual([]);
      }
    }
  });

  it('mints unique ids for the stage and every alternative on each call', () => {
    const tmpl = CURATED_GRID_STAGE_TEMPLATES[0];
    const a = buildCuratedGridStage(tmpl);
    const b = buildCuratedGridStage(tmpl);

    expect(a.id).not.toBe(b.id);
    const idsA = a.alternatives.map((alt) => alt.id);
    expect(new Set(idsA).size).toBe(idsA.length);
    for (let i = 0; i < a.alternatives.length; i++) {
      expect(a.alternatives[i].id).not.toBe(b.alternatives[i].id);
    }
  });
});

// ===========================================================================
// B. Wired level
// ===========================================================================

describe('RecipeGridBuilder — "Add stage from template" curated section', () => {
  beforeEach(() => {
    localStorage.clear();
    useWorkflowStore.getState().resetWorkflow();
  });
  afterEach(() => {
    localStorage.clear();
  });

  it('lists every curated category and inserting one appends a new stage', () => {
    render(
      <RecipeGridBuilder availableColumns={['x1', 'x2']} targetColumn="y" onApply={() => {}} />,
    );

    // Seed grid has two stages (scale, reduce).
    expect(screen.getAllByTestId('grid-stage')).toHaveLength(2);

    fireEvent.click(screen.getByTestId('grid-stage-load-template'));
    const menu = screen.getByTestId('grid-stage-load-template-menu');

    const curatedItems = within(menu).getAllByTestId('grid-stage-load-curated-item');
    expect(curatedItems).toHaveLength(CURATED_GRID_STAGE_TEMPLATES.length);
    expect(curatedItems[0]).toHaveTextContent(CURATED_GRID_STAGE_TEMPLATES[0].name);

    fireEvent.click(curatedItems[0]);

    // A third stage is appended (non-destructive), named after the category.
    // The stage name renders as an editable input's VALUE, not text content.
    const stages = screen.getAllByTestId('grid-stage');
    expect(stages).toHaveLength(3);
    const nameInput = within(stages[2]).getByTestId('grid-stage-name') as HTMLInputElement;
    expect(nameInput.value).toBe(CURATED_GRID_STAGE_TEMPLATES[0].name);
  });

  it('inserting a curated stage never persists anything to templateStore/localStorage', () => {
    render(
      <RecipeGridBuilder availableColumns={['x1', 'x2']} targetColumn="y" onApply={() => {}} />,
    );

    fireEvent.click(screen.getByTestId('grid-stage-load-template'));
    const menu = screen.getByTestId('grid-stage-load-template-menu');
    fireEvent.click(within(menu).getAllByTestId('grid-stage-load-curated-item')[0]);

    expect(getSavedGridStageTemplates()).toHaveLength(0);
    expect(localStorage.getItem(TEMPLATES_KEY)).toBeNull();
  });
});
