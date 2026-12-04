/**
 * Each tuning method's rarely-changed knobs sit behind that method's own
 * "Fine-tune …" disclosure. The disclosure starts closed (the knobs are not in
 * the DOM), and one press shows them — for every user, with no level to set.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

import { TuningConfigPanel } from '../TuningConfigPanel';
import { useWorkflowStore } from '../../../store/workflowStore';

const ARIA = {
  bayes: [/Acquisition function for Bayesian/i, /Initial random samples for Bayesian/i, /Kappa for Bayesian/i, /Xi for Bayesian/i, /No-improvement limit for Bayesian/i],
  sim_anneal: [/Restart after N iterations for simulated annealing/i, /Initial temperature for simulated annealing/i, /Cooling schedule for simulated annealing/i],
  genetic: [/No-improvement limit for genetic/i, /Tournament size for genetic/i, /Blend alpha for genetic/i, /Mutation scale for genetic/i],
} as const;

/** The button that opens each method's fine-tuning knobs. */
const DISCLOSURE = {
  bayes: /Fine-tune Bayesian search/i,
  sim_anneal: /Fine-tune annealing/i,
  genetic: /Fine-tune GA parameters/i,
} as const;

type Method = keyof typeof ARIA;

function setup(method: Method) {
  const store = useWorkflowStore.getState();
  store.resetWorkflow();
  store.setModels([
    {
      id: 'm1', name: 'Ridge', type: 'linear_reg', engine: 'sklearn', enabled: true,
      params: [{ name: 'penalty', value: 1, tune: true, tuneRange: [0.001, 1], tuneScale: 'log' }],
    },
  ]);
  store.setWorkflowSetConfig({ tuningMethod: method as never, tuningMaxIterations: 25 });
}

function openKnobs(method: Method) {
  fireEvent.click(screen.getByRole('button', { name: DISCLOSURE[method] }));
}

describe('TuningConfigPanel — fine-tuning knobs', () => {
  beforeEach(() => useWorkflowStore.getState().resetWorkflow());

  for (const method of ['bayes', 'sim_anneal', 'genetic'] as const) {
    it(`keeps the ${method} knobs out of the DOM until their disclosure is pressed`, () => {
      setup(method);
      render(<TuningConfigPanel />);
      const disclosure = screen.getByRole('button', { name: DISCLOSURE[method] });
      expect(disclosure).toHaveAttribute('aria-expanded', 'false');
      for (const re of ARIA[method]) expect(screen.queryByLabelText(re)).toBeNull();
    });

    it(`shows the ${method} knobs once the disclosure is pressed, and hides them again`, () => {
      setup(method);
      render(<TuningConfigPanel />);
      openKnobs(method);
      expect(screen.getByRole('button', { name: DISCLOSURE[method] })).toHaveAttribute('aria-expanded', 'true');
      for (const re of ARIA[method]) expect(screen.getByLabelText(re)).toBeInTheDocument();
      openKnobs(method);
      for (const re of ARIA[method]) expect(screen.queryByLabelText(re)).toBeNull();
    });
  }

  it('offers only the selected method\'s disclosure and knobs', () => {
    setup('bayes');
    render(<TuningConfigPanel />);
    expect(screen.queryByRole('button', { name: DISCLOSURE.sim_anneal })).toBeNull();
    expect(screen.queryByRole('button', { name: DISCLOSURE.genetic })).toBeNull();
    openKnobs('bayes');
    for (const re of [...ARIA.sim_anneal, ...ARIA.genetic]) expect(screen.queryByLabelText(re)).toBeNull();
  });

  it('the Bayesian fieldset shows whenever the method is bayes', () => {
    setup('bayes');
    render(<TuningConfigPanel />);
    expect(screen.getByTestId('tuning-cluster-bayes-expert')).toBeInTheDocument();
  });

  it('a level left in storage by an earlier version opens nothing', () => {
    localStorage.setItem('workflow-storage', JSON.stringify({ state: { builderDepth: 3 }, version: 0 }));
    useWorkflowStore.persist.rehydrate();
    setup('genetic');
    render(<TuningConfigPanel />);
    for (const re of ARIA.genetic) expect(screen.queryByLabelText(re)).toBeNull();
  });

  it('writes a typed value to the store and clears back to unset', () => {
    setup('bayes');
    render(<TuningConfigPanel />);
    openKnobs('bayes');
    const kappa = screen.getByLabelText(/Kappa for Bayesian/i);
    fireEvent.change(kappa, { target: { value: '1.5' } });
    expect(useWorkflowStore.getState().workflowSetConfig.bayesKappa).toBe(1.5);
    fireEvent.change(kappa, { target: { value: '' } });
    expect(useWorkflowStore.getState().workflowSetConfig.bayesKappa).toBeUndefined();
  });

  it('writes the selected acquisition function', () => {
    setup('bayes');
    render(<TuningConfigPanel />);
    openKnobs('bayes');
    fireEvent.change(screen.getByLabelText(/Acquisition function for Bayesian/i), { target: { value: 'ucb' } });
    expect(useWorkflowStore.getState().workflowSetConfig.bayesAcquisition).toBe('ucb');
  });
});
