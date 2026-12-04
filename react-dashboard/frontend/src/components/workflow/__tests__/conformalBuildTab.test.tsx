/**
 * C2 — Conformal prediction config on the Build tab.
 *
 * The ConformalConfigPanel is re-mounted as a sub-block of AdvancedConfigSection
 * (Expert/advanced tier) wired to the store `conformalConfig` (enabled / method
 * / alpha / symmetry) with NO new store field. Default OFF. The resolved status
 * ("Intervals: off" / "Intervals: 95% conformal") stays visible at Brief depth
 * (T1 invariant — result-affecting state is never hidden).
 *
 * Asserts:
 *  1. Store default is OFF (conformalConfig.enabled === false).
 *  2. setConformalConfig is a partial-merge setter (no other store field churns).
 *  3. Editing through ConformalConfigPanel persists to the store (the exact
 *     wiring AdvancedConfigSection uses: config={conformalConfig},
 *     onChange={setConformalConfig}).
 *  4. The Brief-depth summary string resolves to "Intervals: off" /
 *     "Intervals: 95% conformal" from conformalConfig (T1 invariant).
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { useWorkflowStore } from '../../../store/workflowStore';
import { ConformalConfigPanel } from '../ConformalConfig';

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
});

// Mirror of AdvancedConfigSection's intervals summary (T1 invariant). Kept here
// as a behavioural check that the resolved status is derivable from the store.
function intervalsSummary(c: { enabled: boolean; alpha: number }): string {
  return c.enabled
    ? `Intervals: ${((1 - c.alpha) * 100).toFixed(0)}% conformal`
    : 'Intervals: off';
}

// Minimal harness mirroring the exact wiring in AdvancedConfigSection:
//   <ConformalConfigPanel config={conformalConfig} onChange={setConformalConfig} />
function Harness() {
  const conformalConfig = useWorkflowStore((s) => s.conformalConfig);
  const setConformalConfig = useWorkflowStore((s) => s.setConformalConfig);
  return (
    <div>
      <p data-testid="summary">{intervalsSummary(conformalConfig)}</p>
      <ConformalConfigPanel config={conformalConfig} onChange={(next) => setConformalConfig(next)} />
    </div>
  );
}

describe('C2 — conformal on the Build tab', () => {
  it('defaults OFF in the store', () => {
    expect(useWorkflowStore.getState().conformalConfig.enabled).toBe(false);
  });

  it('Brief summary resolves "Intervals: off" by default and stays visible', () => {
    render(<Harness />);
    expect(screen.getByTestId('summary')).toHaveTextContent('Intervals: off');
  });

  it('toggling the panel switch persists enabled=true to the store', () => {
    render(<Harness />);
    // The panel's header switch is the enable toggle.
    const toggle = screen.getByLabelText('Enable conformal prediction');
    fireEvent.click(toggle);
    expect(useWorkflowStore.getState().conformalConfig.enabled).toBe(true);
  });

  it('summary updates to "95% conformal" once enabled (default alpha 0.05)', () => {
    render(<Harness />);
    fireEvent.click(screen.getByLabelText('Enable conformal prediction'));
    expect(screen.getByTestId('summary')).toHaveTextContent('Intervals: 95% conformal');
  });

  it('setConformalConfig is a partial-merge setter — method/alpha/symmetry persist independently', () => {
    const set = useWorkflowStore.getState().setConformalConfig;
    set({ enabled: true });
    set({ method: 'enbpi' });
    set({ alpha: 0.1 });
    set({ symmetry: false });
    const c = useWorkflowStore.getState().conformalConfig;
    expect(c).toEqual({ enabled: true, method: 'enbpi', alpha: 0.1, symmetry: false });
  });

  it('does not introduce a new store field — only conformalConfig changes', () => {
    const before = useWorkflowStore.getState();
    const recipesRef = before.recipes;
    const modelsRef = before.models;
    const wfRef = before.workflowSetConfig;
    useWorkflowStore.getState().setConformalConfig({ enabled: true });
    const after = useWorkflowStore.getState();
    // Result-affecting state lives in conformalConfig; nothing else churns.
    expect(after.recipes).toBe(recipesRef);
    expect(after.models).toBe(modelsRef);
    expect(after.workflowSetConfig).toBe(wfRef);
    expect(after.conformalConfig.enabled).toBe(true);
  });
});
