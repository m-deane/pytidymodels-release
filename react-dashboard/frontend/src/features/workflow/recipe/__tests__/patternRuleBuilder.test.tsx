/**
 * PatternRuleBuilder (Feature-2) — combinable include/exclude pattern rules.
 *
 * Pins the contract between the rule-row UI and the flat PatternCombo object it
 * emits (the backend make_pattern_selector shape):
 *  1. Adding rules + filling patterns folds into the right include/exclude
 *     list, keyed by (op, match).
 *  2. The include-combine toggle flips include_combine between "any" (default)
 *     and "all".
 *  3. The ignore-case switch flips ignore_case.
 *  4. Removing a rule drops only that pattern.
 *  5. Empty/whitespace patterns never reach the emitted combo.
 *  6. isPatternCombo / emptyPatternCombo helpers behave.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { useState } from 'react';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import '@testing-library/jest-dom';

import { PatternRuleBuilder } from '../PatternRuleBuilder';
import { emptyPatternCombo, isPatternCombo } from '../patternCombo';
import type { PatternCombo } from '../../../../store/workflowStore';

/**
 * Controlled harness: holds the current PatternCombo in state and forwards every
 * emit to a spy so a test can assert the latest emitted object. Mirrors how the
 * StepColumnSelector wires the builder (value + onChange round-trip).
 */
function Harness({
  initial,
  onEmit,
}: {
  initial?: PatternCombo;
  onEmit: (combo: PatternCombo) => void;
}): React.JSX.Element {
  const [combo, setCombo] = useState<PatternCombo>(initial ?? emptyPatternCombo());
  return (
    <PatternRuleBuilder
      value={combo}
      onChange={(next) => {
        setCombo(next);
        onEmit(next);
      }}
    />
  );
}

describe('PatternRuleBuilder', () => {
  let onEmit: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    onEmit = vi.fn();
  });

  afterEach(() => {
    cleanup();
    vi.clearAllMocks();
  });

  /** Latest PatternCombo handed to onChange (the controlled emit). */
  const latest = (): PatternCombo => {
    expect(onEmit).toHaveBeenCalled();
    return onEmit.mock.calls[onEmit.mock.calls.length - 1][0] as PatternCombo;
  };

  it('starts with no rules and the empty-state hint', () => {
    render(<Harness onEmit={onEmit} />);
    expect(screen.queryByTestId('pattern-rule-row')).not.toBeInTheDocument();
    expect(screen.getByText(/No rules yet/i)).toBeInTheDocument();
  });

  it('adds include-contains and exclude-ends_with rules and emits the contract shape', () => {
    render(<Harness onEmit={onEmit} />);

    // Add first rule: default op=include, match=contains. Fill pattern "margin".
    fireEvent.click(screen.getByTestId('pattern-rule-add'));
    fireEvent.change(screen.getByLabelText('Rule 1 pattern'), {
      target: { value: 'margin' },
    });

    // Add second rule and make it exclude + ends_with + "roll".
    fireEvent.click(screen.getByTestId('pattern-rule-add'));
    fireEvent.change(screen.getByLabelText('Rule 2 operation'), {
      target: { value: 'exclude' },
    });
    fireEvent.change(screen.getByLabelText('Rule 2 match'), {
      target: { value: 'ends_with' },
    });
    fireEvent.change(screen.getByLabelText('Rule 2 pattern'), {
      target: { value: 'roll' },
    });

    expect(latest()).toEqual({
      type: 'pattern_combo',
      include_contains: ['margin'],
      include_starts_with: [],
      include_ends_with: [],
      exclude_contains: [],
      exclude_starts_with: [],
      exclude_ends_with: ['roll'],
      include_combine: 'any',
      ignore_case: false,
    });
  });

  it('routes include starts_with vs contains into separate lists', () => {
    render(<Harness onEmit={onEmit} />);

    fireEvent.click(screen.getByTestId('pattern-rule-add'));
    fireEvent.change(screen.getByLabelText('Rule 1 match'), {
      target: { value: 'starts_with' },
    });
    fireEvent.change(screen.getByLabelText('Rule 1 pattern'), {
      target: { value: 'lag' },
    });

    fireEvent.click(screen.getByTestId('pattern-rule-add'));
    fireEvent.change(screen.getByLabelText('Rule 2 pattern'), {
      target: { value: 'sin' },
    });

    const combo = latest();
    expect(combo.include_starts_with).toEqual(['lag']);
    expect(combo.include_contains).toEqual(['sin']);
  });

  it('toggles include_combine between Any (default) and All', () => {
    render(<Harness initial={{ ...emptyPatternCombo(), include_contains: ['a'] }} onEmit={onEmit} />);

    // Default is "any" until we flip it.
    fireEvent.change(screen.getByLabelText('Combine include rules'), {
      target: { value: 'all' },
    });
    expect(latest().include_combine).toBe('all');

    // Flip back to "any".
    fireEvent.change(screen.getByLabelText('Combine include rules'), {
      target: { value: 'any' },
    });
    expect(latest().include_combine).toBe('any');
  });

  it('toggles ignore_case via the switch', () => {
    render(<Harness initial={{ ...emptyPatternCombo(), include_contains: ['a'] }} onEmit={onEmit} />);

    fireEvent.click(screen.getByLabelText('Ignore case'));
    expect(latest().ignore_case).toBe(true);

    fireEvent.click(screen.getByLabelText('Ignore case'));
    expect(latest().ignore_case).toBe(false);
  });

  it('removing a rule drops only that pattern', () => {
    const initial: PatternCombo = {
      ...emptyPatternCombo(),
      include_contains: ['keep', 'drop'],
    };
    render(<Harness initial={initial} onEmit={onEmit} />);

    // Two rows render (one per pattern). Remove the second ("drop").
    expect(screen.getAllByTestId('pattern-rule-row')).toHaveLength(2);
    fireEvent.click(screen.getByLabelText('Remove rule 2'));

    expect(latest().include_contains).toEqual(['keep']);
  });

  it('omits empty/whitespace patterns from the emitted combo', () => {
    render(<Harness onEmit={onEmit} />);

    fireEvent.click(screen.getByTestId('pattern-rule-add'));
    fireEvent.change(screen.getByLabelText('Rule 1 pattern'), {
      target: { value: '   ' },
    });

    // The row stays visible (mid-typing) but contributes nothing to the combo.
    expect(screen.getByTestId('pattern-rule-row')).toBeInTheDocument();
    const combo = latest();
    expect(combo.include_contains).toEqual([]);
    expect(combo.include_starts_with).toEqual([]);
    expect(combo.include_ends_with).toEqual([]);
  });

  it('trims surrounding whitespace from patterns', () => {
    render(<Harness onEmit={onEmit} />);
    fireEvent.click(screen.getByTestId('pattern-rule-add'));
    fireEvent.change(screen.getByLabelText('Rule 1 pattern'), {
      target: { value: '  margin  ' },
    });
    expect(latest().include_contains).toEqual(['margin']);
  });

  it('emptyPatternCombo / isPatternCombo helpers behave', () => {
    const empty = emptyPatternCombo();
    expect(empty.type).toBe('pattern_combo');
    expect(empty.include_combine).toBe('any');
    expect(empty.ignore_case).toBe(false);

    expect(isPatternCombo(empty)).toBe(true);
    expect(isPatternCombo('all_numeric')).toBe(false);
    expect(isPatternCombo(['x', 'y'])).toBe(false);
    expect(isPatternCombo(null)).toBe(false);
    expect(isPatternCombo({ type: 'specific', columns: ['x'] })).toBe(false);
  });
});
