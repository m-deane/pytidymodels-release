/**
 * Step-group templates (multi-select) — store round-trip + persistence.
 *
 * Asserts:
 *  1. SAVE + LIST round-trips a step group under the unified key, tagged
 *     `type: 'step-group'`.
 *  2. PERSISTENCE — step groups (unlike curated presets) are written to
 *     localStorage, so they survive a reload (deduped by id on read).
 *  3. DELETE durability — a deleted group does not resurrect on the next read.
 *  4. COEXISTENCE — saving a step group never disturbs recipe/workflow templates.
 *  5. CLONE-ON-SAVE — saved steps are deep-cloned so later edits to the source
 *     array can't mutate the persisted group.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import {
  saveStepGroupTemplate,
  getSavedStepGroupTemplates,
  deleteStepGroupTemplate,
  getSavedRecipeTemplates,
  saveRecipeTemplate,
  readUnifiedTemplates,
  TEMPLATES_KEY,
} from '../templateStore';
import type { StepConfig } from '../../../store/workflowStore';

const groupSteps: StepConfig[] = [
  {
    id: 'step-a',
    type: 'step_lag',
    name: 'Lag',
    category: 'timeseries',
    columns: ['sales'],
    params: { lags: [1, 7] },
    enabled: true,
  },
  {
    id: 'step-b',
    type: 'step_normalize',
    name: 'Normalize',
    category: 'transform',
    columns: 'all_numeric_predictors',
    params: {},
    enabled: true,
  },
];

describe('step-group templates (multi-select)', () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it('saves and lists a step group, tagged type: step-group', () => {
    saveStepGroupTemplate('Lag + Normalize', groupSteps);

    const groups = getSavedStepGroupTemplates();
    expect(groups).toHaveLength(1);
    expect(groups[0].name).toBe('Lag + Normalize');
    expect(groups[0].steps).toHaveLength(2);
    expect(groups[0].steps.map((s) => s.type)).toEqual(['step_lag', 'step_normalize']);
    expect(groups[0].id).toMatch(/^grp-/);
    expect(groups[0].savedAt).toBeTruthy();

    // Tagged + persisted under the unified key.
    const raw = JSON.parse(localStorage.getItem(TEMPLATES_KEY) as string);
    expect(
      raw.some((t: { type: string; name: string }) => t.type === 'step-group' && t.name === 'Lag + Normalize'),
    ).toBe(true);
  });

  it('persists across a reload (deduped by id on read)', () => {
    saveStepGroupTemplate('Persisted Group', groupSteps);
    const savedId = getSavedStepGroupTemplates()[0].id;

    // Simulate a fresh read (the unified store is re-read from localStorage).
    const reread = readUnifiedTemplates().filter((t) => t.type === 'step-group');
    expect(reread).toHaveLength(1);
    expect(reread[0].id).toBe(savedId);
  });

  it('delete is durable (no resurrection on next read)', () => {
    saveStepGroupTemplate('Doomed Group', groupSteps);
    const id = getSavedStepGroupTemplates()[0].id;

    deleteStepGroupTemplate(id);
    expect(getSavedStepGroupTemplates()).toHaveLength(0);
    // And it stays gone on a fresh read.
    expect(readUnifiedTemplates().some((t) => t.id === id)).toBe(false);
  });

  it('coexists with recipe templates without disturbing them', () => {
    saveRecipeTemplate('A Recipe', { id: 'r', name: 'r', formula: 'y ~ x', steps: [] });
    saveStepGroupTemplate('A Group', groupSteps);

    expect(getSavedRecipeTemplates().map((r) => r.name)).toEqual(['A Recipe']);
    expect(getSavedStepGroupTemplates().map((g) => g.name)).toEqual(['A Group']);
  });

  it('deep-clones steps on save (source mutation does not leak in)', () => {
    const source: StepConfig[] = [
      { ...groupSteps[0], columns: ['sales'], params: { lags: [1] } },
    ];
    saveStepGroupTemplate('Immutable Group', source);

    // Mutate the source AFTER saving.
    (source[0].columns as string[]).push('promo');
    (source[0].params as { lags: number[] }).lags.push(99);

    const saved = getSavedStepGroupTemplates()[0];
    expect(saved.steps[0].columns).toEqual(['sales']);
    expect(saved.steps[0].params).toEqual({ lags: [1] });
  });
});
