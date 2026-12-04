/**
 * RecipeStateContext — a SINGLE shared useRecipeState instance for the studio
 * zones (Phase 0.5).
 *
 * The three zones (Library · PipelineCanvas · Inspector) all need the same
 * recipe data and the same mutators (selectedRecipeId, the stage-band
 * pipelinePlan, addStepAtStage, updateStep, editingStepId,
 * …). If each zone called `useRecipeState()` directly it would get its OWN
 * useState-backed instance — selecting a step or switching recipes in one zone
 * would not be visible in the others. So `RecipeStudio` mounts exactly one
 * provider and every zone reads from it via `useRecipeStateContext()`.
 *
 * Division of responsibility:
 *   - DATA + mutators flow through this context (the shared store-derived state).
 *   - Cross-zone COORDINATION (which step is selected) flows through the explicit
 *     props in ./types so the contract stays legible. The selection source of
 *     truth is `editingStepId` / `setEditingStepId` on the context — the shell
 *     passes it down as `selectedStepId` / `stepId`; there is no second copy.
 */
import { createContext, useContext } from 'react';
import { useRecipeState, type UseRecipeStateReturn } from './useRecipeState';

const RecipeStateContext = createContext<UseRecipeStateReturn | null>(null);

export function RecipeStateProvider({
  children,
}: {
  children: React.ReactNode;
}): React.JSX.Element {
  const value = useRecipeState();
  return <RecipeStateContext.Provider value={value}>{children}</RecipeStateContext.Provider>;
}

/**
 * Read the shared recipe state. Throws if used outside a `RecipeStateProvider`
 * so a mis-mounted zone fails loudly in dev rather than silently desyncing.
 */
// eslint-disable-next-line react-refresh/only-export-components
export function useRecipeStateContext(): UseRecipeStateReturn {
  const ctx = useContext(RecipeStateContext);
  if (!ctx) {
    throw new Error('useRecipeStateContext must be used within a RecipeStateProvider');
  }
  return ctx;
}
