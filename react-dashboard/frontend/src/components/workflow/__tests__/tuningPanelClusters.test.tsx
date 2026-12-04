/**
 * Layout-redesign 2026-08 — TuningConfigPanel field clusters.
 *
 * The panel is grouped into <fieldset> clusters with visible <legend>s:
 *   "Method" · "<Method name> settings".
 * The budget and fit limits are not here: they sit in the Execute section
 * (builder/BudgetSafeguards), and this panel carries a one-line pointer.
 *
 * This test locks four contracts against the REAL Zustand store:
 *   1. The cluster legends render, and each cluster's headline control is the
 *      FIRST labelled control in DOM order.
 *   2. ONLY the currently-selected method's knobs are in the DOM — the other
 *      methods' clusters are not rendered (not merely hidden), and methods
 *      with no method-specific knobs render no settings cluster at all.
 *   3. There is no inner scroller: the page is the only scroll container.
 *   4. No budget cluster, no limit inputs; the pointer line is present.
 */

import { describe, it, expect, beforeEach } from 'vitest';
import { fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';

import { TuningConfigPanel } from '../TuningConfigPanel';
import { useWorkflowStore } from '../../../store/workflowStore';

function seedTunableModel() {
  const store = useWorkflowStore.getState();
  store.resetWorkflow();
  store.setModels([
    {
      id: 'm1',
      name: 'Ridge',
      type: 'linear_reg',
      engine: 'sklearn',
      enabled: true,
      params: [
        { name: 'penalty', value: 1, tune: true, tuneRange: [0.001, 1], tuneScale: 'log' },
      ],
    },
  ]);
}

/** First real form control inside a cluster (skips HelpTooltip "Help" buttons). */
function firstControl(el: HTMLElement) {
  return el.querySelector('input, select, textarea, [role="switch"], [role="radiogroup"]');
}

const RACE_ANOVA_KNOB = /Burn-in candidates for ANOVA racing/i;
const RACE_WIN_LOSS_KNOB = /Burn-in candidates for win\/loss racing/i;
const ANNEAL_KNOB = /Cooling factor for simulated annealing/i;
const GA_KNOB = /Population size for genetic algorithm/i;

describe('TuningConfigPanel — field clusters (layout-redesign 2026-08)', () => {
  beforeEach(() => {
    seedTunableModel();
    useWorkflowStore.getState().setWorkflowSetConfig({
      tuningMethod: 'bayes',
      tuningMaxIterations: 25,
    });
  });

  it('renders the "Method" legend and no budget cluster', () => {
    render(<TuningConfigPanel />);
    const method = screen.getByTestId('tuning-cluster-method');
    expect(method.tagName).toBe('FIELDSET');
    expect(within(method).getByText('Method', { selector: 'legend' })).toBeInTheDocument();
    expect(screen.queryByTestId('tuning-cluster-budget')).toBeNull();
    expect(screen.queryByText('Budget & safeguards')).toBeNull();
  });

  it('puts the headline control first in DOM order inside the Method cluster', () => {
    render(<TuningConfigPanel />);
    // Method → master enable toggle leads.
    const method = screen.getByTestId('tuning-cluster-method');
    const firstMethodControl = firstControl(method);
    expect(firstMethodControl).toHaveAttribute('aria-label', 'Enable hyperparameter tuning');
  });

  it('points to the Execute section for the budget and limits instead of holding them', () => {
    render(<TuningConfigPanel />);
    const pointer = screen.getByTestId('tuning-budget-pointer');
    expect(pointer).toHaveTextContent(/Max Model Fits, Max Grid Size/);
    expect(within(pointer).getByRole('button', { name: 'Execute section' })).toBeInTheDocument();
    expect(screen.queryByLabelText(/Maximum total model fits before warning/i)).toBeNull();
    expect(screen.queryByLabelText(/^Maximum grid size$/i)).toBeNull();
    expect(screen.queryByLabelText(/Enforce max grid size via random sampling/i)).toBeNull();
    expect(screen.queryByLabelText(/Maximum tuning iterations/i)).toBeNull();
    expect(screen.queryByRole('button', { name: /Safeguard limits/i })).toBeNull();
  });

  it('shows the live estimate inline, not in a side rail', () => {
    const { container } = render(<TuningConfigPanel />);
    expect(screen.queryByText('Live Estimate')).toBeNull();
    expect(container.querySelector('.sticky')).toBeNull();
    expect(screen.getByText(/^Estimated .* model fits$/)).toBeInTheDocument();
  });

  it('renders the "Method" legend even when tuning is off (enable toggle is the headline)', () => {
    useWorkflowStore.getState().setWorkflowSetConfig({ tuningMethod: 'none' });
    render(<TuningConfigPanel />);
    const method = screen.getByTestId('tuning-cluster-method');
    expect(within(method).getByText('Method', { selector: 'legend' })).toBeInTheDocument();
    expect(within(method).getByRole('switch', { name: /Enable hyperparameter tuning/i })).toBeInTheDocument();
    // No settings cluster and no pointer line while tuning is off.
    expect(screen.queryByTestId('tuning-cluster-method-settings')).toBeNull();
    expect(screen.queryByTestId('tuning-budget-pointer')).toBeNull();
  });

  it('renders NO method-settings cluster for a method without method-specific knobs (bayes)', () => {
    render(<TuningConfigPanel />);
    expect(screen.queryByTestId('tuning-cluster-method-settings')).toBeNull();
    expect(screen.queryByLabelText(RACE_ANOVA_KNOB)).toBeNull();
    expect(screen.queryByLabelText(RACE_WIN_LOSS_KNOB)).toBeNull();
    expect(screen.queryByLabelText(ANNEAL_KNOB)).toBeNull();
    expect(screen.queryByLabelText(GA_KNOB)).toBeNull();
  });

  it('renders ONLY the selected method\'s knobs — Racing (ANOVA)', () => {
    useWorkflowStore.getState().setWorkflowSetConfig({ tuningMethod: 'race_anova' });
    render(<TuningConfigPanel />);
    const settings = screen.getByTestId('tuning-cluster-method-settings');
    expect(
      within(settings).getByText('Racing (ANOVA) settings', { selector: 'legend' }),
    ).toBeInTheDocument();
    expect(within(settings).getByLabelText(RACE_ANOVA_KNOB)).toBeInTheDocument();
    // The other methods' knobs are not in the DOM at all.
    expect(screen.queryByLabelText(RACE_WIN_LOSS_KNOB)).toBeNull();
    expect(screen.queryByLabelText(ANNEAL_KNOB)).toBeNull();
    expect(screen.queryByLabelText(GA_KNOB)).toBeNull();
    // Exactly one settings cluster.
    expect(screen.getAllByTestId('tuning-cluster-method-settings')).toHaveLength(1);
  });

  it('renders ONLY the selected method\'s knobs — Genetic Algorithm', () => {
    useWorkflowStore.getState().setWorkflowSetConfig({ tuningMethod: 'genetic' });
    render(<TuningConfigPanel />);
    const settings = screen.getByTestId('tuning-cluster-method-settings');
    expect(
      within(settings).getByText('Genetic Algorithm settings', { selector: 'legend' }),
    ).toBeInTheDocument();
    // Headline knob first in DOM order.
    expect(firstControl(settings)).toHaveAttribute(
      'aria-label',
      'Population size for genetic algorithm',
    );
    // The GA fine-tune disclosure starts closed; one press shows the raw fast path.
    expect(
      within(settings).queryByLabelText(/Enable raw evaluator fast path for genetic tuning/i),
    ).toBeNull();
    fireEvent.click(within(settings).getByRole('button', { name: /Fine-tune GA parameters/i }));
    expect(
      within(settings).getByLabelText(/Enable raw evaluator fast path for genetic tuning/i),
    ).toBeInTheDocument();
    expect(screen.queryByLabelText(RACE_ANOVA_KNOB)).toBeNull();
    expect(screen.queryByLabelText(RACE_WIN_LOSS_KNOB)).toBeNull();
    expect(screen.queryByLabelText(ANNEAL_KNOB)).toBeNull();
  });

  it('renders ONLY the selected method\'s knobs — Simulated Annealing', () => {
    useWorkflowStore.getState().setWorkflowSetConfig({ tuningMethod: 'sim_anneal' });
    render(<TuningConfigPanel />);
    const settings = screen.getByTestId('tuning-cluster-method-settings');
    expect(
      within(settings).getByText('Simulated Annealing settings', { selector: 'legend' }),
    ).toBeInTheDocument();
    expect(within(settings).getByLabelText(ANNEAL_KNOB)).toBeInTheDocument();
    expect(screen.queryByLabelText(RACE_ANOVA_KNOB)).toBeNull();
    expect(screen.queryByLabelText(RACE_WIN_LOSS_KNOB)).toBeNull();
    expect(screen.queryByLabelText(GA_KNOB)).toBeNull();
  });

  it('keeps the tuning CV folds and the primary metric in the Method cluster', () => {
    render(<TuningConfigPanel />);
    const method = screen.getByTestId('tuning-cluster-method');
    expect(within(method).getByLabelText(/Tuning cross-validation folds/i)).toBeInTheDocument();
    expect(within(method).getByLabelText(/Primary metric for model selection/i)).toBeInTheDocument();
  });

  it('has no inner scroller — the page is the only scroll container', () => {
    const { container } = render(<TuningConfigPanel />);
    expect(container.querySelector('.overflow-y-auto')).toBeNull();
    expect(container.querySelector('[class*="max-h-"]')).toBeNull();
  });
});
