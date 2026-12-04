import { describe, it, expect } from 'vitest';
import { renderHook } from '@testing-library/react';
import { useKeyboardShortcuts } from '../useKeyboardShortcuts';

type Section = 'workflow' | 'exploration' | 'dashboard' | 'featureSelection';
const labels = (s: Section) =>
  renderHook(() => useKeyboardShortcuts({ mainSection: s })).result.current.shortcuts.map(
    (x) => x.description
  );

describe('useKeyboardShortcuts tab shortcuts', () => {
  it('lists Model Details / Comparison only on the dashboard', () => {
    expect(labels('dashboard')).toEqual(
      expect.arrayContaining(['Go to Model Details', 'Go to Model Comparison'])
    );
  });
  it('lists Data / Build on the workflow section', () => {
    expect(labels('workflow')).toEqual(
      expect.arrayContaining(['Go to Data tab', 'Go to Build & Execute'])
    );
  });
  it.each(['featureSelection', 'exploration'] as Section[])('omits tab shortcuts on %s', (s) => {
    const l = labels(s);
    expect(l).not.toContain('Go to Model Details');
    expect(l).not.toContain('Go to Model Comparison');
  });
});
