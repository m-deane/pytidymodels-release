/**
 * Large-grid guardrail regression (perf opt: guard against a silent cartesian-
 * product explosion before launching a recipe grid).
 *
 * Two layers are proven:
 *
 *  A. Pure layer — evaluateRecipeGridGuard / computeRecipeGridCount / expand:
 *       - a normal-sized grid does NOT trip the guard (exceedsThreshold=false);
 *       - a grid past the recipe-count ceiling trips it with a precise reason;
 *       - the recipes × models fan-out trips the workflow ceiling even when the
 *         recipe count alone is small;
 *       - the count helper and the materialiser never diverge.
 *
 *  B. Wired layer — RecipeGridBuilder:
 *       - the seed (small) grid renders no warning and the Generate button is
 *         enabled (normal grid unaffected);
 *       - growing the configured model count so the fan-out exceeds the
 *         workflow ceiling surfaces the warning panel AND gates the Generate
 *         button (preview/launch path) until the ack checkbox is ticked;
 *       - ticking the ack un-gates Generate (warn-only, never a hard block).
 *
 *  C. Wired layer — RecipeGridPreview (the ACTUAL model-selection screen):
 *       - the builder's guard only sees the models configured BEFORE reaching
 *         preview; model selection happens ON the preview screen, so the same
 *         guard must be bound there too or a user can sidestep the builder's
 *         gate entirely by picking a large model set on this screen (this was
 *         the bug -- only an informational, non-blocking banner existed here);
 *       - toggling a model checkbox ON THIS SCREEN so the fan-out crosses the
 *         ceiling surfaces the warning AND gates Apply, proving the guard
 *         reacts live to the mainline model-selection flow, not just to
 *         whatever was configured on the prior screen.
 *
 * Reuses the same store-reset pattern as recipeGridBuilder.test.tsx but lives in
 * a NEW, non-recipe-named file and drives the gate via the configured model
 * count (the forward-looking fan-out) rather than the param-sweep UI.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { render, screen, fireEvent, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { RecipeGridBuilder } from '../RecipeGridBuilder';
import { RecipeGridPreview } from '../RecipeGridPreview';
import {
  computeRecipeGridCount,
  expandRecipeGrid,
  evaluateRecipeGridGuard,
  RECIPE_GRID_WARN_THRESHOLD,
  WORKFLOW_TOTAL_WARN_THRESHOLD,
  RECIPE_GRID_HARD_CAP,
} from '../recipeGridExpand';
import type { GridAlternative, GridStage } from '../recipeGridTypes';
import { useWorkflowStore } from '../../../store/workflowStore';
import type { ModelConfig } from '../../../store/workflowStore';

// ---------- pure-layer builders ----------

let counter = 0;
const id = () => `id-${counter++}`;

function stepAlt(stepType: string, params: GridAlternative['params'] = []): GridAlternative {
  return { id: id(), kind: 'step', stepType, columns: 'all_numeric_predictors', params };
}
function skipAlt(): GridAlternative {
  return { id: id(), kind: 'skip', params: [] };
}
function stage(name: string, alternatives: GridAlternative[]): GridStage {
  return { id: id(), name, alternatives };
}
function multiParam(
  name: string,
  values: (number | string)[],
): GridAlternative['params'][number] {
  return { name, mode: 'multi', value: values[0], values };
}

/** A stage whose single alternative sweeps `n` distinct param values. */
function sweepStage(n: number): GridStage {
  const values = Array.from({ length: n }, (_, i) => i + 1);
  return stage('reduce', [stepAlt('step_pca', [multiParam('num_comp', values)])]);
}

// ============================================================
// A. Pure guardrail layer
// ============================================================

describe('evaluateRecipeGridGuard — pure layer', () => {
  it('does NOT trip for a normal-sized grid', () => {
    const stages = [stage('scale', [stepAlt('step_normalize'), skipAlt()])]; // 2 recipes
    const guard = evaluateRecipeGridGuard(stages, 5); // 2 × 5 = 10 workflows
    expect(guard.recipeCount).toBe(2);
    expect(guard.totalWorkflows).toBe(10);
    expect(guard.exceedsThreshold).toBe(false);
    expect(guard.reasons).toEqual([]);
  });

  it('trips when the recipe count alone exceeds the recipe ceiling', () => {
    const n = RECIPE_GRID_WARN_THRESHOLD + 1; // one past the ceiling
    const stages = [sweepStage(n)];
    // count helper and the materialiser agree on the size.
    expect(computeRecipeGridCount(stages)).toBe(n);
    expect(expandRecipeGrid({ formula: 'y ~ .', stages }).length).toBe(n);

    const guard = evaluateRecipeGridGuard(stages, 0); // model count unknown
    expect(guard.recipeCount).toBe(n);
    expect(guard.exceedsThreshold).toBe(true);
    expect(guard.reasons.some((r) => /recipes exceeds/.test(r))).toBe(true);
  });

  it('exceedsHardCap flips independently of exceedsThreshold, and is NOT acknowledgement-overridable by design', () => {
    const stages = [sweepStage(RECIPE_GRID_HARD_CAP + 1)];
    const guard = evaluateRecipeGridGuard(stages, 0);
    expect(guard.recipeCount).toBe(RECIPE_GRID_HARD_CAP + 1);
    expect(guard.exceedsThreshold).toBe(true);
    expect(guard.exceedsHardCap).toBe(true);
    expect(guard.reasons.some((r) => /hard.*limit/i.test(r))).toBe(true);
  });

  it('trips on the workflow fan-out even when the recipe count is small', () => {
    const stages = [stage('scale', [stepAlt('step_normalize'), skipAlt()])]; // 2 recipes
    // 2 recipes × a big model count blows past the workflow ceiling.
    const models = Math.ceil((WORKFLOW_TOTAL_WARN_THRESHOLD + 1) / 2);
    const guard = evaluateRecipeGridGuard(stages, models);
    expect(guard.recipeCount).toBe(2);
    expect(guard.recipeCount).toBeLessThanOrEqual(RECIPE_GRID_WARN_THRESHOLD); // recipe count is fine
    expect(guard.totalWorkflows).toBeGreaterThan(WORKFLOW_TOTAL_WARN_THRESHOLD);
    expect(guard.exceedsThreshold).toBe(true);
    expect(guard.reasons.some((r) => /workflows/.test(r))).toBe(true);
  });

  it('treats the boundary exactly at the ceiling as NOT exceeding (warn is strict >)', () => {
    const stages = [sweepStage(RECIPE_GRID_WARN_THRESHOLD)]; // exactly at the ceiling
    const guard = evaluateRecipeGridGuard(stages, 0);
    expect(guard.recipeCount).toBe(RECIPE_GRID_WARN_THRESHOLD);
    expect(guard.exceedsThreshold).toBe(false);
  });
});

// ============================================================
// B. Wired RecipeGridBuilder gate
// ============================================================

function makeModels(n: number): ModelConfig[] {
  return Array.from({ length: n }, (_, i) => ({
    id: `model-${i}`,
    name: `Model ${i}`,
    type: 'linear_reg',
    engine: 'sklearn',
    params: [],
    enabled: true,
  }));
}

function renderBuilder() {
  return render(
    <RecipeGridBuilder availableColumns={['x1', 'x2']} targetColumn="y" onApply={() => {}} />,
  );
}

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
});

describe('RecipeGridBuilder — large-grid gate', () => {
  it('a normal-sized grid shows no warning and Generate is enabled', () => {
    // Seed grid = 2 recipes; default seed model count is small (1) → 2 workflows.
    renderBuilder();
    expect(screen.queryByTestId('recipe-grid-size-warning')).toBeNull();
    const generate = screen.getByTestId('recipe-grid-generate') as HTMLButtonElement;
    expect(generate.disabled).toBe(false);
  });

  it('a fan-out past the workflow ceiling surfaces the warning and gates Generate', () => {
    // Configure enough models that the seed 2-recipe grid × models exceeds the
    // 500-workflow ceiling: 2 × 251 = 502 > 500.
    const nModels = Math.ceil((WORKFLOW_TOTAL_WARN_THRESHOLD + 1) / 2);
    useWorkflowStore.getState().setModels(makeModels(nModels));

    renderBuilder();

    // The guardrail panel appears.
    const warning = screen.getByTestId('recipe-grid-size-warning');
    expect(warning).toBeInTheDocument();
    expect(warning).toHaveTextContent(/workflows/);

    // Generate is gated until the run is acknowledged.
    const generate = screen.getByTestId('recipe-grid-generate') as HTMLButtonElement;
    expect(generate.disabled).toBe(true);

    // Clicking Generate while gated does NOT advance to preview.
    fireEvent.click(generate);
    expect(screen.queryByTestId('recipe-grid-preview-count')).toBeNull();
  });

  it('acknowledging the warning un-gates Generate (warn-only, not a hard block)', () => {
    const nModels = Math.ceil((WORKFLOW_TOTAL_WARN_THRESHOLD + 1) / 2);
    useWorkflowStore.getState().setModels(makeModels(nModels));

    renderBuilder();

    const generate = screen.getByTestId('recipe-grid-generate') as HTMLButtonElement;
    expect(generate.disabled).toBe(true);

    // Tick the acknowledgement checkbox.
    const ack = screen.getByTestId('recipe-grid-size-ack');
    fireEvent.click(ack);

    // Now Generate is enabled and advances to the preview.
    expect(generate.disabled).toBe(false);
    fireEvent.click(generate);
    expect(screen.getByTestId('recipe-grid-preview-count')).toBeInTheDocument();
  });
});

// ============================================================
// C. Wired RecipeGridPreview gate (the actual model-selection screen)
// ============================================================

describe('RecipeGridPreview — large-grid gate reacts to model selection on THIS screen', () => {
  it('a small grid with the default model selection shows no warning and Apply is enabled', () => {
    const stages = [stage('scale', [stepAlt('step_normalize'), skipAlt()])]; // 2 recipes
    render(
      <RecipeGridPreview
        spec={{ formula: 'y ~ .', stages }}
        onBack={() => {}}
        onApply={() => {}}
      />,
    );
    expect(screen.queryByTestId('recipe-grid-preview-size-warning')).toBeNull();
    const apply = screen.getByTestId('recipe-grid-apply') as HTMLButtonElement;
    expect(apply.disabled).toBe(false);
  });

  it('selecting more models ON this screen (not configured before reaching preview) crosses the ceiling and gates Apply', () => {
    // 100 recipes stays comfortably under BOTH ceilings with the default 2
    // pre-selected models (100 x 2 = 200 <= 500), so the guard starts quiet.
    // Adding a whole model category's worth of engines here (nothing to do
    // with the builder screen) is what must trip it -- proving the guard
    // reacts to model selection made ON THIS screen, not just to whatever
    // was configured before the user ever reached it.
    const n = 100;
    const stages = [sweepStage(n)];
    render(
      <RecipeGridPreview
        spec={{ formula: 'y ~ .', stages }}
        onBack={() => {}}
        onApply={() => {}}
      />,
    );

    expect(screen.queryByTestId('recipe-grid-preview-size-warning')).toBeNull();
    const apply = screen.getByTestId('recipe-grid-apply') as HTMLButtonElement;
    expect(apply.disabled).toBe(false);

    // Select every Time Series model/engine via that category's own "All"
    // button -- the same in-screen affordance a real user would use (Time
    // Series alone has 15 engines, comfortably pushing the fan-out past the
    // ceiling on top of the 2 already-selected defaults).
    const tsSection = screen.getByText('Time Series').closest('div')!;
    fireEvent.click(within(tsSection).getByText('All'));

    // 100 recipes x (2 default + 15 Time Series engines) now exceeds 500.
    const warning = screen.getByTestId('recipe-grid-preview-size-warning');
    expect(warning).toBeInTheDocument();
    expect(warning).toHaveTextContent(/workflows/);
    expect((screen.getByTestId('recipe-grid-apply') as HTMLButtonElement).disabled).toBe(true);

    // Clearing that category again drops the fan-out back under the ceiling.
    fireEvent.click(within(tsSection).getByText('Clear'));
    expect(screen.queryByTestId('recipe-grid-preview-size-warning')).toBeNull();
    expect((screen.getByTestId('recipe-grid-apply') as HTMLButtonElement).disabled).toBe(false);
  });

  it('acknowledging the warning un-gates Apply (warn-only, not a hard block)', () => {
    const n = Math.ceil((WORKFLOW_TOTAL_WARN_THRESHOLD + 1) / 2);
    const stages = [sweepStage(n)];
    render(
      <RecipeGridPreview
        spec={{ formula: 'y ~ .', stages }}
        onBack={() => {}}
        onApply={() => {}}
      />,
    );

    const apply = screen.getByTestId('recipe-grid-apply') as HTMLButtonElement;
    expect(apply.disabled).toBe(true);

    fireEvent.click(screen.getByTestId('recipe-grid-preview-size-ack'));
    expect(apply.disabled).toBe(false);
  });
});
