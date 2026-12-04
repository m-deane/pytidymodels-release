/**
 * Serialize a recipe step's column selection into the backend `columns_config`
 * object shape. Single source of truth for every site that POSTs steps
 * (workflow run + recipe bake preview).
 *
 * Mapping (matches backend `_parse_columns`):
 *   - preset string token  → { selector: "<token>" }
 *   - explicit column array → { columns: [...] }
 *   - PatternCombo object   → the object verbatim (it already carries
 *                             `type: "pattern_combo"`, the Feature-2 contract
 *                             shape the backend hands to make_pattern_selector).
 */
import type { StepConfig } from '../store/workflowStore';
import { isPatternCombo } from '../features/workflow/recipe/patternCombo';

export function serializeStepColumns(
  columns: StepConfig['columns'],
): Record<string, unknown> {
  if (isPatternCombo(columns)) {
    // Pass the pattern_combo object straight through — the backend
    // _parse_columns dispatches on type === "pattern_combo".
    return { ...columns };
  }
  if (typeof columns === 'string') {
    return { selector: columns };
  }
  return { columns };
}
