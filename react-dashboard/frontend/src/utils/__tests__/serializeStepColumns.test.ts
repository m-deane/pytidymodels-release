/**
 * serializeStepColumns (Feature-2) — recipe-step column → backend columns_config.
 *
 * Locks the three wire shapes the backend `_parse_columns` dispatches on:
 *   preset string  → { selector }
 *   column array   → { columns }
 *   pattern_combo  → the object verbatim (type === "pattern_combo")
 */
import { describe, it, expect } from 'vitest';
import '@testing-library/jest-dom';

import { serializeStepColumns } from '../serializeStepColumns';
import type { PatternCombo } from '../../store/workflowStore';

describe('serializeStepColumns', () => {
  it('wraps a preset selector token under { selector }', () => {
    expect(serializeStepColumns('all_numeric_predictors')).toEqual({
      selector: 'all_numeric_predictors',
    });
  });

  it('wraps an explicit column array under { columns }', () => {
    expect(serializeStepColumns(['x1', 'x2'])).toEqual({ columns: ['x1', 'x2'] });
  });

  it('passes a pattern_combo object through verbatim (the make_pattern_selector contract)', () => {
    const combo: PatternCombo = {
      type: 'pattern_combo',
      include_contains: ['margin', 'lag'],
      include_starts_with: [],
      include_ends_with: [],
      exclude_contains: ['sin'],
      exclude_starts_with: [],
      exclude_ends_with: ['roll'],
      include_combine: 'any',
      ignore_case: false,
    };
    const out = serializeStepColumns(combo);
    expect(out).toEqual(combo);
    expect(out.type).toBe('pattern_combo');
  });
});
