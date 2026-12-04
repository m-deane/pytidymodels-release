/**
 * Recipe-studio shared contract (Phase 0).
 *
 * These interfaces are the FIXED prop contracts that the four later agents
 * (Library, PipelineCanvas, Inspector, and the RecipeStudio shell) build to.
 * They are intentionally minimal — extend them additively; do not change the
 * existing field shapes without coordinating across all four zones.
 */

import type { StepColumns } from '../../../store/workflowStore';

/**
 * Optional overrides for a one-click add — the engine's suggested params/columns
 * applied on top of the catalog defaults. The plain catalog StepCard add omits
 * this (undefined ⇒ unchanged default behaviour); the recommendation rail passes
 * it so the suggested values are honoured.
 *
 * `columns` reuses the canonical `StepColumns` (incl. the `PatternCombo`
 * selector added with the pattern-rule builder) so engine recommendations can
 * carry any valid column selection without a separate narrower union.
 */
export interface InsertStepOverrides {
  params?: Record<string, unknown>;
  columns?: StepColumns;
}

/** Props for the step Library zone (left rail — browse + insert steps). */
export interface LibraryProps {
  /**
   * Insert a step of the given catalog type into the active recipe. The optional
   * `overrides` carries engine-suggested params/columns (recommendation add);
   * when omitted the step is inserted with catalog defaults only.
   */
  onInsert: (stepType: string, overrides?: InsertStepOverrides) => void;
  /** Optional canonical stage to bias/scroll the library toward (e.g. 'transform'). */
  activeStageHint?: string;
  /**
   * Ask for recommendations: a new positive value (including the one present
   * when the library mounts) opens the "Recommend steps" panel and requests
   * the recommended steps.
   */
  recommendRequest?: number;
  /**
   * Narrow layout: the category index is a horizontal chip strip above the
   * step list at every width (used when the library is docked in a column
   * beside the pipeline).
   */
  compact?: boolean;
}

/** Props for the PipelineCanvas zone (centre — ordered step pipeline). */
export interface PipelineCanvasProps {
  /** Currently selected step id, or null when nothing is selected. */
  selectedStepId: string | null;
  /** Select a step (or clear selection with null). */
  onSelectStep: (id: string | null) => void;
  /**
   * Optional initial multi-selection (step ids). The canvas owns its own
   * multi-select state internally (shift/cmd-click range/toggle), so this is an
   * ADDITIVE seed only — the shell need not wire it. Provided so a future shell
   * can lift the selection if it wants to surface a cross-zone group action.
   */
  initialSelectedStepIds?: ReadonlySet<string> | readonly string[];
  /** Optional notification when the internal multi-selection changes. */
  onMultiSelectChange?: (ids: ReadonlySet<string>) => void;
  /**
   * Id of a step that was just added. When it changes to a new id the canvas
   * scrolls that card into view (clear of the sticky header and run bar) and
   * rings it briefly, so the user sees where the step landed.
   */
  revealStepId?: string | null;
}

/** Props for the Inspector zone (right rail — edit the selected step). */
export interface InspectorProps {
  /** The step being inspected/edited, or null when nothing is selected. */
  stepId: string | null;
  /** Close the inspector (clears the selection). */
  onClose: () => void;
}
