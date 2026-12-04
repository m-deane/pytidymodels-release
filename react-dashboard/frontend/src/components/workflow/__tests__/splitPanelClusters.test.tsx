/**
 * Layout-redesign 2026-08 — TrainTestSplitPanel field clusters.
 *
 * The panel is regrouped into <fieldset> clusters with visible <legend>s:
 *   "How to split" · "Cross-validation" · "Training window" (walk-forward only).
 *
 * Locks, against the REAL Zustand store:
 *   1. The legends render and each cluster's headline control is the FIRST
 *      labelled control in DOM order.
 *   2. "Training window" exists only while walk-forward validation is on.
 *   3. The "More CV options" and "Window settings" disclosures start closed
 *      and open on click, independently; every window / preset / resampling
 *      control stays reachable.
 *   4. No inner scroller; the gating test ids survive the regroup.
 */

import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render, screen, within, act, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

// framer-motion stub — motion-only props are dropped so they don't leak onto
// the plain DOM node as unknown attributes.
const MOTION_ONLY_PROPS = new Set([
  'initial', 'animate', 'exit', 'transition', 'variants', 'layout', 'layoutId',
  'whileHover', 'whileTap', 'whileFocus', 'whileInView', 'drag',
]);
vi.mock('framer-motion', () => ({
  motion: new Proxy(
    {},
    {
      get: () =>
        ({ children, ...props }: Record<string, unknown> & { children?: React.ReactNode }) => {
          const domProps = Object.fromEntries(
            Object.entries(props).filter(([k]) => !MOTION_ONLY_PROPS.has(k)),
          );
          return <div {...domProps}>{children}</div>;
        },
    },
  ),
  AnimatePresence: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

/** First real form control inside a cluster (skips HelpTooltip "Help" buttons). */
function firstControl(el: HTMLElement) {
  return el.querySelector('input, select, textarea, [role="switch"], [role="radiogroup"]');
}

import { TrainTestSplitPanel } from '../TrainTestSplitPanel';
import { useWorkflowStore } from '../../../store/workflowStore';

function seedDatedFile() {
  const t0 = new Date('2024-01-01').getTime();
  const data = Array.from({ length: 1200 }, (_, i) => ({
    date: new Date(t0 + i * 86_400_000).toISOString().slice(0, 10),
    y: i,
  }));
  const store = useWorkflowStore.getState();
  store.addFile({
    id: 'f1',
    name: 'd.csv',
    size: 1,
    rows: 1200,
    columns: 2,
    status: 'ready',
    parsedData: {
      data,
      columnInfo: [
        { name: 'date', type: 'date' },
        { name: 'y', type: 'numeric' },
      ],
    } as never,
    uploadedAt: new Date(),
  });
  store.setDataConfig({ selectedFileId: 'f1', dateColumn: 'date' });
}

describe('TrainTestSplitPanel — field clusters (layout-redesign 2026-08)', () => {
  beforeEach(() => {
    useWorkflowStore.getState().resetWorkflow();
    seedDatedFile();
    useWorkflowStore.getState().setTimeSeriesSplitConfig({ cvEnabled: true, slices: 5 });
  });

  it('renders the three cluster legends in walk-forward mode', () => {
    render(<TrainTestSplitPanel />);
    const how = screen.getByTestId('split-cluster-how');
    const cv = screen.getByTestId('split-cluster-cv');
    const win = screen.getByTestId('split-cluster-window');
    for (const el of [how, cv, win]) expect(el.tagName).toBe('FIELDSET');
    expect(within(how).getByText('How to split', { selector: 'legend' })).toBeInTheDocument();
    expect(within(cv).getByText('Cross-validation', { selector: 'legend' })).toBeInTheDocument();
    expect(within(win).getByText('Training window', { selector: 'legend' })).toBeInTheDocument();
  });

  it('puts the headline control first in DOM order inside each cluster', () => {
    render(<TrainTestSplitPanel />);
    const how = screen.getByTestId('split-cluster-how');
    expect(firstControl(how)).toHaveAttribute('aria-label', 'How to split your data');

    const cv = screen.getByTestId('split-cluster-cv');
    const firstCvButton = cv.querySelector('button');
    expect(firstCvButton).toHaveTextContent(/Quick check/i);

    const win = screen.getByTestId('split-cluster-window');
    expect(firstControl(win)).toHaveAttribute(
      'aria-label',
      'Window type: expanding or rolling',
    );
  });

  it('drops the "Training window" cluster in Quick-check mode', () => {
    useWorkflowStore.getState().setTimeSeriesSplitConfig({ cvEnabled: false });
    render(<TrainTestSplitPanel />);
    expect(screen.getByTestId('split-cluster-how')).toBeInTheDocument();
    expect(screen.getByTestId('split-cluster-cv')).toBeInTheDocument();
    expect(screen.queryByTestId('split-cluster-window')).toBeNull();
    expect(screen.queryByLabelText(/Initial training window value/i)).toBeNull();
  });

  it('both disclosures start closed; clicking each reveals its own fields', () => {
    render(<TrainTestSplitPanel />);
    expect(screen.queryByLabelText(/Initial training window value/i)).toBeNull();
    expect(screen.queryByLabelText(/Select a cross-validation preset/i)).toBeNull();
    // The slice count is not behind either disclosure.
    expect(screen.getByLabelText(/Number of cross-validation slices/i)).toBeInTheDocument();

    act(() => {
      fireEvent.click(screen.getByRole('button', { name: /Show window settings/i }));
    });
    const win = screen.getByTestId('split-cluster-window');
    expect(within(win).getByLabelText(/Initial training window value/i)).toBeInTheDocument();
    expect(within(win).getByLabelText(/Assessment window value/i)).toBeInTheDocument();
    expect(within(win).getByLabelText(/Gap between folds value/i)).toBeInTheDocument();
    expect(within(win).getByLabelText(/Time window unit for cross-validation/i)).toBeInTheDocument();
    // The CV disclosure is independent — still closed.
    expect(screen.queryByLabelText(/Select a cross-validation preset/i)).toBeNull();

    act(() => {
      fireEvent.click(screen.getByRole('button', { name: /Show more CV options/i }));
    });
    const cv = screen.getByTestId('split-cluster-cv');
    expect(within(cv).getByLabelText(/Select a cross-validation preset/i)).toBeInTheDocument();
    expect(within(cv).getByRole('radiogroup', { name: /Resampling method/i })).toBeInTheDocument();
  });

  it('a level left in storage by an earlier version opens nothing', () => {
    localStorage.setItem('workflow-storage', JSON.stringify({ state: { builderDepth: 3 }, version: 0 }));
    useWorkflowStore.persist.rehydrate();
    useWorkflowStore.getState().resetWorkflow();
    seedDatedFile();
    useWorkflowStore.getState().setTimeSeriesSplitConfig({ cvEnabled: true, slices: 5 });
    render(<TrainTestSplitPanel />);
    expect(screen.queryByLabelText(/Initial training window value/i)).toBeNull();
    expect(screen.queryByLabelText(/Select a cross-validation preset/i)).toBeNull();
  });

  it('always shows the plain-language subtitle and offers no "Include CV metrics" control', () => {
    render(<TrainTestSplitPanel />);
    expect(screen.getByText('How your data is divided into training and test sets.')).toBeInTheDocument();
    expect(screen.queryByText(/include cv metrics/i)).toBeNull();
  });

  it('keeps the fold preview inline inside the Cross-validation cluster', () => {
    const { container } = render(<TrainTestSplitPanel />);
    expect(container.querySelector('.sticky')).toBeNull();
  });

  it('has no inner scroller — the page is the only scroll container', () => {
    const { container } = render(<TrainTestSplitPanel />);
    expect(container.querySelector('.overflow-y-auto')).toBeNull();
    expect(container.querySelector('[class*="max-h-"]')).toBeNull();
  });

  it('keeps the no-date gating test ids above the clusters', () => {
    // Date is a shared column role. Clearing only the scalar is healed back
    // from the role, so the no-date state has to drop the date role too.
    const { dataConfig, setDataConfig } = useWorkflowStore.getState();
    setDataConfig({
      dateColumn: null,
      columnRoles: dataConfig.columnRoles.map((entry) =>
        entry.role === 'date' ? { ...entry, role: 'predictor' as const } : entry,
      ),
    });
    render(<TrainTestSplitPanel />);
    expect(screen.getByTestId('quick-check-no-date')).toBeInTheDocument();
    expect(screen.getByTestId('walk-forward-no-date-column')).toBeInTheDocument();
    // CV / window clusters are date-gated; the split cluster always renders.
    expect(screen.getByTestId('split-cluster-how')).toBeInTheDocument();
    expect(screen.queryByTestId('split-cluster-cv')).toBeNull();
    expect(screen.queryByTestId('split-cluster-window')).toBeNull();
  });
});
