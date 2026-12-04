/**
 * Gap 10 — the per-group single-level CV strategy must not be labelled
 * "Nested", which users confuse with true nested (outer x inner) CV
 * (py_tune.nested_tune). Internal ids stay unchanged so saved configs load.
 */

import { describe, it, expect } from 'vitest';
import { ALL_CV_METHODS, CV_PRESETS, DEFAULT_CV } from '../cvDefinitions';

describe('per-group CV labels (gap 10)', () => {
  const perGroup = ALL_CV_METHODS.find((m) => m.id === 'nested_cv');

  it('keeps the internal id nested_cv for saved-config compatibility', () => {
    expect(perGroup).toBeDefined();
    expect(DEFAULT_CV.grouped).toBe('nested_cv');
  });

  it('labels nested_cv as per-group time series CV, not nested CV', () => {
    expect(perGroup!.name).toBe('Per-group Time Series CV');
    expect(perGroup!.name.toLowerCase()).not.toContain('nested');
    expect(perGroup!.description.toLowerCase()).toContain('not nested');
  });

  it('labels the nested_panel preset without the word Nested', () => {
    const preset = CV_PRESETS.find((p) => p.id === 'nested_panel');
    expect(preset).toBeDefined();
    expect(preset!.cvMethod).toBe('nested_cv');
    expect(preset!.name.toLowerCase()).not.toContain('nested');
  });

  it('no user-facing CV method or preset name contains "Nested"', () => {
    for (const m of ALL_CV_METHODS) expect(m.name).not.toMatch(/nested/i);
    for (const p of CV_PRESETS) expect(p.name).not.toMatch(/nested/i);
  });
});
