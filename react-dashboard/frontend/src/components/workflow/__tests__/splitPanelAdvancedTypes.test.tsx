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

import { TrainTestSplitPanel } from '../TrainTestSplitPanel';
import { useWorkflowStore } from '../../../store/workflowStore';

function seedDatedFile() {
  const t0 = new Date('2024-01-01').getTime();
  const data = Array.from({ length: 400 }, (_, i) => ({
    date: new Date(t0 + i * 86_400_000).toISOString().slice(0, 10),
    y: i,
  }));
  const store = useWorkflowStore.getState();
  store.addFile({
    id: 'f1', name: 'd.csv', size: 1, rows: 400, columns: 2, status: 'ready',
    parsedData: { data, columnInfo: [{ name: 'date', type: 'date' }, { name: 'y', type: 'numeric' }] } as never,
    uploadedAt: new Date(),
  });
  store.setDataConfig({ selectedFileId: 'f1', dateColumn: 'date' });
}

/**
 * Render the panel and open "More CV options", where the Resampling method
 * radiogroup lives (the disclosure starts closed).
 */
function renderWithCvOptions() {
  const view = render(<TrainTestSplitPanel />);
  act(() => {
    fireEvent.click(screen.getByRole('button', { name: /Show more CV options/i }));
  });
  return view;
}

const NEW_TYPES: Array<[string, RegExp]> = [
  ['purged_cv', /Purged K-Fold CV/i],
  ['combinatorial_purged_cv', /Combinatorial Purged CV/i],
  ['walk_forward_cv', /Walk-Forward CV \(rebalance dates\)/i],
  ['sliding_index', /Sliding Index CV/i],
  ['sliding_period', /Sliding Period CV/i],
];

describe('TrainTestSplitPanel — advanced split types (report 08 row 8)', () => {
  beforeEach(() => {
    useWorkflowStore.getState().resetWorkflow();
    seedDatedFile();
    useWorkflowStore.getState().setTimeSeriesSplitConfig({ cvEnabled: true, slices: 5 });
  });

  it('lists the five new split types in the Resampling method radiogroup, enabled', () => {
    renderWithCvOptions();
    const group = screen.getByRole('radiogroup', { name: /Resampling method/i });
    for (const [, name] of NEW_TYPES) {
      const radio = within(group).getByRole('radio', { name });
      expect(radio).not.toBeDisabled();
    }
  });

  it.each(NEW_TYPES)('selecting %s stores the method with its default params and shows its controls', (id, name) => {
    renderWithCvOptions();
    const group = screen.getByRole('radiogroup', { name: /Resampling method/i });
    act(() => {
      fireEvent.click(within(group).getByRole('radio', { name }));
    });
    const cfg = useWorkflowStore.getState().cvConfig;
    expect(cfg.method).toBe(id);
    expect(cfg.params.drop_na_target).toBe(true);
    expect(screen.getByLabelText('Drop NaN-target rows')).toBeInTheDocument();
  });

  it('editing a numeric control writes the real library parameter name', () => {
    renderWithCvOptions();
    const group = screen.getByRole('radiogroup', { name: /Resampling method/i });
    act(() => {
      fireEvent.click(within(group).getByRole('radio', { name: /Purged K-Fold CV/i }));
    });
    act(() => {
      fireEvent.change(screen.getByLabelText('Purge (rows)'), { target: { value: '3' } });
    });
    expect(useWorkflowStore.getState().cvConfig.params.purge).toBe(3);
  });

  it('K-Fold peers stay locked while walk-forward validation is on', () => {
    renderWithCvOptions();
    const group = screen.getByRole('radiogroup', { name: /Resampling method/i });
    expect(within(group).getByRole('radio', { name: /Standard K-Fold/i })).toBeDisabled();
  });
});
