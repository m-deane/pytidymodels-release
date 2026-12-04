import type { PatternCombo } from '../../../store/workflowStore';

/** A fresh, empty PatternCombo (no rules; Any-combine; case-sensitive). */
export function emptyPatternCombo(): PatternCombo {
  return {
    type: 'pattern_combo',
    include_contains: [],
    include_starts_with: [],
    include_ends_with: [],
    exclude_contains: [],
    exclude_starts_with: [],
    exclude_ends_with: [],
    include_combine: 'any',
    ignore_case: false,
  };
}

/** Type guard: is this column selection a PatternCombo object? */
export function isPatternCombo(columns: unknown): columns is PatternCombo {
  return (
    typeof columns === 'object' &&
    columns !== null &&
    (columns as { type?: unknown }).type === 'pattern_combo'
  );
}
