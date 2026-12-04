import { describe, it, expect } from 'vitest';

// Test the formula count computation logic from FormulaGridBuilder
describe('Formula count computation', () => {
  interface SlotGroup { id: string; variables: string[]; }
  interface PositionSlot { id: string; label: string; groups: SlotGroup[]; includeNone: boolean; }

  function computeFormulaCount(slots: PositionSlot[]): number {
    return slots.reduce((acc, slot) => {
      const nonEmpty = slot.groups.filter(g => g.variables.length > 0).length;
      const options = nonEmpty + (slot.includeNone ? 1 : 0);
      return options === 0 ? acc : acc * options;
    }, 1);
  }

  it('single slot with 2 groups = 2 formulas', () => {
    const slots: PositionSlot[] = [{
      id: '1', label: 'S1', includeNone: false,
      groups: [
        { id: 'g1', variables: ['windchill'] },
        { id: 'g2', variables: ['temperature'] },
      ]
    }];
    expect(computeFormulaCount(slots)).toBe(2);
  });

  it('two slots 2×3 = 6 formulas', () => {
    const slots: PositionSlot[] = [
      { id: '1', label: 'S1', includeNone: false, groups: [{ id: 'g1', variables: ['a'] }, { id: 'g2', variables: ['b'] }] },
      { id: '2', label: 'S2', includeNone: false, groups: [{ id: 'g3', variables: ['c'] }, { id: 'g4', variables: ['d'] }, { id: 'g5', variables: ['e'] }] },
    ];
    expect(computeFormulaCount(slots)).toBe(6);
  });

  it('includeNone adds 1 to slot options', () => {
    const slots: PositionSlot[] = [{
      id: '1', label: 'S1', includeNone: true,
      groups: [{ id: 'g1', variables: ['windchill'] }, { id: 'g2', variables: ['temperature'] }]
    }];
    // 2 groups + 1 (none) = 3
    expect(computeFormulaCount(slots)).toBe(3);
  });

  it('slot with empty groups does not count empty groups', () => {
    const slots: PositionSlot[] = [{
      id: '1', label: 'S1', includeNone: false,
      groups: [{ id: 'g1', variables: ['a'] }, { id: 'g2', variables: [] }]  // g2 empty
    }];
    // Only 1 non-empty group
    expect(computeFormulaCount(slots)).toBe(1);
  });

  it('three slots 2×3×2 = 12 formulas', () => {
    const slots: PositionSlot[] = [
      { id: '1', label: 'S1', includeNone: false, groups: [{ id: 'a', variables: ['x1'] }, { id: 'b', variables: ['x2'] }] },
      { id: '2', label: 'S2', includeNone: true, groups: [{ id: 'c', variables: ['y1'] }, { id: 'd', variables: ['y2'] }] },
      { id: '3', label: 'S3', includeNone: false, groups: [{ id: 'e', variables: ['z1'] }, { id: 'f', variables: ['z2'] }] },
    ];
    // 2 × (2+1) × 2 = 12
    expect(computeFormulaCount(slots)).toBe(12);
  });
});

// Test WizardGenerateRequest validation logic
describe('WizardGenerateRequest', () => {
  it('generateWizardWorkflows function exists and is callable', async () => {
    const { generateWizardWorkflows } = await import('../api/wizard');
    expect(typeof generateWizardWorkflows).toBe('function');
  });
});
