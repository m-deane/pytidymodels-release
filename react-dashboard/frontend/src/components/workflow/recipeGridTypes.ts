/**
 * recipeGridTypes
 * Client-only spec for the Recipe Grid Builder (wizard Mode D).
 *
 * This mirrors the library's `step_groups` concept: a recipe grid is an ordered
 * list of *stages* (= "groups" in library terms), and each stage holds 1+
 * *alternatives* — where an alternative is either a concrete recipe step (a
 * catalog `type` + resolved params) or a *skip* (the `None` / "no step here"
 * option). The cross-product of stage alternatives, multiplied by each step's
 * multi-value parameter dimensions, materialises into a set of RecipeConfigs.
 *
 * Structural analogue to FormulaGridBuilder's PositionSlot[] / SlotGroup:
 *   GridStage        ≈ PositionSlot
 *   GridAlternative  ≈ SlotGroup     (but a *step*, not a variable list)
 *   kind: 'skip'     ≈ includeNone   (the None / empty option)
 *
 * The load-bearing addition over the formula grid is GridParam[]: each param of
 * a step can be flipped to `mode: 'multi'`, and every value in its `values` list
 * becomes its own grid dimension. That is the entire point of the recipe grid —
 * *parameter combinations*.
 */

import type { StepConfig } from '../../store/workflowStore';
// StepParam is the catalog param shape (recipeSteps.ts) that GridParam mirrors
// one-for-one (name + type drive the editor controls). Imported for downstream
// type clarity even though GridParam only stores resolved values.
import type { StepParam } from '../../data/recipeSteps';

// Re-export so consumers can pull the param shape from a single module.
export type { StepParam };

/**
 * One concrete value of a (possibly multi-value) param dimension.
 * For `type: 'string'` CSV-list params (e.g. step_lag `lags`, step_lead
 * `leads`) the value stays a string ("1,7") — each distinct CSV string is one
 * grid dimension, exactly mirroring StepLag(lags=[1,7]) vs StepLag(lags=[1,7,14]).
 */
export type ParamValue = string | number | boolean;

/**
 * A single param inside an alternative.
 *   mode='single' → one active value (the normal case; reads `value`).
 *   mode='multi'  → a value-list, each entry spawning a grid dimension (the KEY
 *                   ask; reads `values`, which always holds >=1 entries).
 */
export interface GridParam {
  name: string; // matches StepParam.name from recipeSteps.ts
  mode: 'single' | 'multi';
  value: ParamValue; // active when mode='single'
  values: ParamValue[]; // active when mode='multi' (>=1 entries)
}

/**
 * One alternative in a stage: either a concrete step (catalog type + params)
 * or a skip (the `None` option).
 *   kind='step' → requires `stepType`; `params` carries one GridParam per
 *                 StepParam of that step type; `columns` mirrors the catalog
 *                 columnSelector default and is carried into the emitted
 *                 StepConfig (leak-safe default preserved).
 *   kind='skip' → no step; expands to the single `null` sentinel.
 */
export interface GridAlternative {
  id: string; // crypto.randomUUID()
  kind: 'step' | 'skip';
  stepType?: string; // catalog `type`, e.g. 'step_pca'; required when kind='step'
  columns?: StepConfig['columns']; // carried into the emitted StepConfig
  params: GridParam[]; // one entry per StepParam of the chosen stepType
}

/**
 * An ordered stage = one "group" in library terms; holds 1+ alternatives.
 * `name` is the human stage label used in recipe naming ("encode"/"scale"/…).
 */
export interface GridStage {
  id: string;
  name: string;
  alternatives: GridAlternative[]; // each is a step OR a skip; length >= 1
}

/**
 * The full client-only grid spec. `formula` is the active recipe's formula
 * (LHS ~ RHS), inherited when the builder opens — the grid is formula-agnostic
 * like the rest of the Studio (every generated recipe carries this formula).
 */
export interface RecipeGridSpec {
  formula: string;
  stages: GridStage[];
}

/**
 * A user-authored, named snapshot of a RecipeGridSpec saved as a reusable
 * template. Mirrors SavedRecipeTemplate (templateStore) one-for-one: a stable
 * `id`, a human `name`, a `savedAt` ISO timestamp, plus the spec payload
 * (`formula` + `stages`). The grid payload is plain JSON (string/number/boolean
 * leaves only — see ParamValue), so it round-trips through localStorage with no
 * adapter. Persisted via the shared `py-tidymodels-templates` key as a tagged
 * `{ type: 'grid' }` union member.
 */
export interface SavedRecipeGridTemplate {
  id: string;
  name: string;
  savedAt: string;
  formula: string;
  stages: GridStage[];
}

/**
 * A user-authored, named snapshot of a SINGLE GridStage saved as a reusable
 * building block. Where SavedRecipeGridTemplate captures the whole grid (formula
 * + every stage), this captures ONE stage so a user can curate a library of
 * stages ("scale", "encode + reduce", a tuned lag sweep, …) and drop any of them
 * into another grid later. The `stage` payload is plain JSON (string/number/
 * boolean leaves only — see ParamValue), so it round-trips through localStorage
 * with no adapter. The stage's `id` and its alternatives' `id`s are persisted as
 * saved, but fresh unique ids are minted at INSERT time (never at save time) so
 * re-using a stage never collides ids with the live grid. Persisted via the
 * shared `py-tidymodels-templates` key as a tagged `{ type: 'grid-stage' }`
 * union member.
 */
export interface SavedRecipeGridStageTemplate {
  id: string;
  name: string;
  savedAt: string;
  stage: GridStage;
}
