/**
 * TuningExplorer on a run that tuned several models.
 *
 * - A "Selected configuration" table has one row per tuned model with the
 *   parameters its own tuner chose.
 * - The Best Configuration card and the 1-SE card describe the rows the
 *   filters show: with one workflow shown they are that workflow's.
 * - Filter chips say whether they are on (aria-pressed). With no filter set
 *   every chip is on; a chip that is off is not faded out.
 *
 * Only the fetch boundary and the Plotly runtime are replaced.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, within, cleanup } from '@testing-library/react';
import '@testing-library/jest-dom';

const fetchApiMock = vi.fn();
vi.mock('../../../../api/client', () => ({
  fetchApi: (...args: unknown[]) => fetchApiMock(...args),
}));
vi.mock('../../../../components/charts/SafePlot', () => ({
  SafePlot: () => <div data-testid="safeplot" />,
}));
const activeResult = { jobId: 'job-per-model', id: 'job-per-model' };
vi.mock('../../../../store/resultsStore', () => ({
  useResultsStore: (selector: (s: { getActiveResult: () => typeof activeResult }) => unknown) =>
    selector({ getActiveResult: () => activeResult }),
}));

import { TuningExplorer, TUNE_CHIP_CLASS, TUNE_CHIP_LINK_CLASS } from '../TuningExplorer';

const LR = 'formula_1_linear_reg';
const BT = 'formula_1_boost_tree';

const lr = (penalty: number, mixture: number, mean: number) => ({
  params: { penalty, mixture },
  metric: 'rmse',
  mean,
  std: 7.2,
  n: 3,
  wflow_id: LR,
  model: 'linear_reg',
  source: 'tuning',
  split: null,
});
const bt = (trees: number, tree_depth: number, mean: number) => ({
  params: { trees, tree_depth },
  metric: 'rmse',
  mean,
  std: 9.1,
  n: 3,
  wflow_id: BT,
  model: 'boost_tree',
  source: 'tuning',
  split: null,
});

const LANDSCAPE = {
  available: true,
  combinations: [
    lr(1, 1, 41.67),
    lr(0.5, 1, 41.68),
    lr(0.001, 0, 41.69),
    bt(50, 3, 43.5),
    bt(50, 6, 44.9),
    bt(200, 3, 45.8),
    bt(200, 6, 46.2),
  ],
  available_metrics: ['rmse'],
  best_params: { penalty: 1, mixture: 1 },
  one_se_params: { penalty: 0.001, mixture: 0 },
  best_wflow_id: LR,
  one_se_wflow_id: LR,
  selections: [
    { wflow_id: LR, best_params: { penalty: 1, mixture: 1 }, one_se_params: { penalty: 0.001, mixture: 0 } },
    { wflow_id: BT, best_params: { trees: 50, tree_depth: 3 }, one_se_params: { trees: 50, tree_depth: 6 } },
  ],
};

const bestCard = () => screen.getByText('Best Configuration').closest('.min-w-0') as HTMLElement;
const chip = (name: string, testId: string) =>
  screen.getAllByTestId(testId).find((b) => b.textContent === name) as HTMLElement;

beforeEach(() => {
  fetchApiMock.mockReset();
  fetchApiMock.mockResolvedValue(LANDSCAPE);
});
afterEach(cleanup);

describe('Selected configuration', () => {
  it('lists what tuning chose for each model', async () => {
    render(<TuningExplorer />);
    const table = await screen.findByTestId('tuning-selected-configurations');
    const rows = within(table).getAllByTestId('tuning-selected-row');
    expect(rows.map((r) => r.getAttribute('data-wflow'))).toEqual([LR, BT]);

    const boost = rows[1];
    expect(boost).toHaveTextContent('trees:50');
    expect(boost).toHaveTextContent('tree_depth:3');
    expect(boost).toHaveTextContent('43.5');
    expect(boost).toHaveTextContent('9.1');
    // Its 1-SE alternative and that alternative's score.
    expect(boost).toHaveTextContent('tree_depth:6');
    expect(boost).toHaveTextContent('44.9');
    expect(rows[0]).toHaveTextContent('penalty:1');
    expect(rows[0]).not.toHaveTextContent('trees');
  });
});

describe('summary cards follow the chosen model', () => {
  it('describes the overall best with no filter and the chosen workflow after "Show only"', async () => {
    render(<TuningExplorer />);
    await screen.findByText('Best Configuration');
    expect(bestCard()).toHaveTextContent('Best of 7');
    expect(bestCard()).toHaveTextContent(LR);
    expect(screen.getByTestId('tuning-importance-mixed')).toHaveTextContent('2 workflows together');

    fireEvent.click(screen.getByRole('button', { name: `Show only ${BT}` }));

    expect(bestCard()).toHaveTextContent('Best of 4 shown');
    expect(bestCard()).toHaveTextContent(BT);
    expect(bestCard()).toHaveTextContent('trees:50');
    expect(bestCard()).not.toHaveTextContent('penalty');
    expect(bestCard()).toHaveTextContent('43.5');

    // The 1-SE card is the boost_tree alternative, not linear_reg's.
    const oneSe = screen.getByText('1-SE Rule Configuration').closest('.min-w-0') as HTMLElement;
    expect(oneSe).toHaveTextContent(BT);
    expect(oneSe).toHaveTextContent('tree_depth:6');
    expect(oneSe).not.toHaveTextContent('penalty');

    // One workflow on screen: nothing is mixed, and the differentiators are its own.
    expect(screen.queryByTestId('tuning-importance-mixed')).not.toBeInTheDocument();
    expect(screen.queryByTestId('tuning-bestworst-mixed')).not.toBeInTheDocument();
    expect(screen.queryByText(/Key differentiators/)?.textContent ?? '').not.toMatch(/penalty|mixture/);

    fireEvent.click(screen.getByRole('button', { name: 'Show all models again' }));
    expect(bestCard()).toHaveTextContent('Best of 7');
  });
});

describe('filter chips', () => {
  it('are all on with no filter set and say so', async () => {
    render(<TuningExplorer />);
    await screen.findByText('Best Configuration');
    const chips = [
      ...screen.getAllByTestId('tuning-workflow-chip'),
      ...screen.getAllByTestId('tuning-model-chip'),
    ];
    expect(chips).toHaveLength(4);
    for (const c of chips) {
      expect(c).toHaveAttribute('aria-pressed', 'true');
      expect(c.className).not.toMatch(/opacity-|grayscale/);
    }
    expect(screen.getByRole('group', { name: 'Workflows shown: 2 of 2' })).toBeInTheDocument();
  });

  it('U9: a model chip keeps its label in the text colour and shows the series colour as a swatch', async () => {
    render(<TuningExplorer />);
    await screen.findByText('Best Configuration');
    const chips = screen.getAllByTestId('tuning-model-chip');
    expect(chips.length).toBeGreaterThan(0);
    for (const c of chips) {
      // No inline series colour on the label (it failed contrast in both themes).
      expect(c.style.color).toBe('');
      expect(c.style.backgroundColor).toBe('');
      expect(c.className).toContain('text-[var(--text-primary)]');
      const swatch = c.querySelector('[data-testid="tuning-model-chip-swatch"]') as HTMLElement;
      expect(swatch).not.toBeNull();
      expect(swatch).toHaveAttribute('aria-hidden', 'true');
      expect(swatch.style.backgroundColor).not.toBe('');
    }
  });

  it('turn off one at a time, stay readable when off, and filter the rows', async () => {
    render(<TuningExplorer />);
    await screen.findByText('Best Configuration');

    fireEvent.click(chip(LR, 'tuning-workflow-chip'));
    expect(chip(LR, 'tuning-workflow-chip')).toHaveAttribute('aria-pressed', 'false');
    expect(chip(LR, 'tuning-workflow-chip').className).toContain('text-[var(--text-primary)]');
    expect(chip(LR, 'tuning-workflow-chip').className).not.toMatch(/opacity-|grayscale/);
    expect(chip(BT, 'tuning-workflow-chip')).toHaveAttribute('aria-pressed', 'true');
    expect(bestCard()).toHaveTextContent('Best of 4 shown');
    expect(screen.getByRole('group', { name: 'Workflows shown: 1 of 2' })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Hide all workflows' }));
    expect(screen.getByTestId('tuning-nothing-shown')).toHaveTextContent('No configuration matches the filters');
    expect(screen.queryByText('Best Configuration')).not.toBeInTheDocument();
    for (const c of screen.getAllByTestId('tuning-workflow-chip')) {
      expect(c).toHaveAttribute('aria-pressed', 'false');
    }

    fireEvent.click(screen.getByRole('button', { name: 'Show all workflows' }));
    expect(bestCard()).toHaveTextContent('Best of 7');
  });

  it('are 44px touch targets under the sm breakpoint, with the All / None links and view buttons', async () => {
    render(<TuningExplorer />);
    await screen.findByText('Best Configuration');
    expect(TUNE_CHIP_CLASS).toContain('max-sm:min-h-11');
    expect(TUNE_CHIP_LINK_CLASS).toContain('max-sm:min-h-11');
    expect(TUNE_CHIP_LINK_CLASS).toContain('max-sm:min-w-11');
    expect(chip(BT, 'tuning-workflow-chip').className).toContain('max-sm:min-h-11');
    expect(screen.getByRole('button', { name: 'Hide all model types' }).className).toContain('max-sm:min-w-11');
    const views = within(screen.getByRole('group', { name: 'Results view' })).getAllByRole('button');
    expect(views.length).toBeGreaterThanOrEqual(2);
    for (const v of views) expect(v.className).toContain('max-sm:min-h-11');
  });
});
