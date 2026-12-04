/**
 * The "Grouped Data Detected" notice sends the user to the section that holds
 * the Fit mode control. That control is the first one in Execute; Tuning has
 * none, so the link and its text must name Execute.
 */

import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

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

function seedGroupedFile() {
  const t0 = new Date('2024-01-01').getTime();
  const data = Array.from({ length: 200 }, (_, i) => ({
    date: new Date(t0 + Math.floor(i / 2) * 86_400_000).toISOString().slice(0, 10),
    country: i % 2 === 0 ? 'A' : 'B',
    y: i,
  }));
  const store = useWorkflowStore.getState();
  store.addFile({
    id: 'g1',
    name: 'panel.csv',
    size: 1,
    rows: 200,
    columns: 3,
    status: 'ready',
    parsedData: {
      data,
      columnInfo: [
        { name: 'date', type: 'date' },
        { name: 'country', type: 'categorical' },
        { name: 'y', type: 'numeric' },
      ],
    } as never,
    uploadedAt: new Date(),
  });
  store.setDataConfig({ selectedFileId: 'g1', dateColumn: 'date', groupColumn: 'country' });
}

/** A scroller with the builder's sections laid out at known offsets. */
function mountSections(tops: Record<string, number>) {
  const main = document.createElement('main');
  main.id = 'main-content';
  main.getBoundingClientRect = () => ({ top: 0 }) as DOMRect;
  const scrollTo = vi.fn();
  main.scrollTo = scrollTo as never;
  for (const [id, top] of Object.entries(tops)) {
    const el = document.createElement('section');
    el.id = `section-${id}`;
    el.getBoundingClientRect = () => ({ top }) as DOMRect;
    main.appendChild(el);
  }
  document.body.appendChild(main);
  return { main, scrollTo };
}

describe('TrainTestSplitPanel: grouped-data notice', () => {
  let main: HTMLElement | null = null;

  beforeEach(() => {
    useWorkflowStore.getState().resetWorkflow();
    seedGroupedFile();
  });

  afterEach(() => {
    main?.remove();
    main = null;
  });

  it('names the Execute section, where Fit mode is', () => {
    render(<TrainTestSplitPanel />);
    const notice = screen.getByText('Grouped Data Detected').parentElement as HTMLElement;
    expect(notice).toHaveTextContent(/fit mode\s+in the Execute section/);
    expect(notice).not.toHaveTextContent(/Tuning tab/);
    expect(
      screen.getByRole('button', {
        name: 'Go to the Execute section to choose Nested or Global fit mode',
      }),
    ).toHaveTextContent('Configure fit mode');
  });

  it('scrolls to the Execute section, not to Tuning', () => {
    const mounted = mountSections({ tuning: 400, execute: 900 });
    main = mounted.main;
    render(<TrainTestSplitPanel />);
    fireEvent.click(screen.getByRole('button', { name: /choose Nested or Global fit mode/ }));
    expect(mounted.scrollTo).toHaveBeenCalledTimes(1);
    // jsdom reports no chrome height, so the target is the section's own top
    // less the 52px fallback header offset.
    expect(mounted.scrollTo.mock.calls[0][0]).toMatchObject({ top: 900 - 52 });
  });
});
