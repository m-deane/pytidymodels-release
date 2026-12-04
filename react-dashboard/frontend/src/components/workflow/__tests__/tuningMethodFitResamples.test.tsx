/**
 * E7 regression — `fit_resamples` is offered by the tuning-method picker and
 * serializes as `tuning.method = "fit_resamples"`.
 *
 * The executor has always supported the CV-only `fit_resamples` tuning method,
 * but the picker never listed it (only the 7 search methods), so it was
 * unreachable from the dashboard. This test locks two things:
 *
 *   Part A (options include it): rendering TuningConfigPanel against the REAL
 *     Zustand store exposes a "Fit Resamples (CV only)" method option, and
 *     selecting it writes `tuningMethod = 'fit_resamples'` to the store.
 *   Part B (payload carries it): convertToAPIConfig (the live serializer)
 *     forwards that method verbatim to `tuning.method`.
 */

import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render, screen, act, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

// framer-motion is stubbed the same way the sibling TrainTestSplitPanel test
// does — the panel's decorative motion is irrelevant to this assertion. Motion-
// only props are dropped so they don't leak onto the plain DOM node as unknown
// attributes.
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

import { TuningConfigPanel } from '../TuningConfigPanel';
import { useWorkflowStore } from '../../../store/workflowStore';
import {
  convertToAPIConfig,
  type GenerationConfig,
} from '../../../services/workflowExecutionService';
import type {
  DataConfig,
  WorkflowSetConfig,
  TimeSeriesSplitConfig,
} from '../../../store/workflowStore';

// ---------------------------------------------------------------------------
// Part A — the picker offers fit_resamples and selecting it updates the store
// ---------------------------------------------------------------------------

describe('E7 — TuningConfigPanel offers the fit_resamples method', () => {
  beforeEach(() => {
    const store = useWorkflowStore.getState();
    store.resetWorkflow();
    // A tunable param + an enabled method are required for the method picker to
    // render (the panel only shows the active tuning UI when tuning is on AND
    // at least one param is marked to tune).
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
    store.setWorkflowSetConfig({ tuningMethod: 'bayes', tuningMaxIterations: 25 });
  });

  /** The full method list sits behind the "All N methods" disclosure. */
  function openAllMethods() {
    act(() => {
      fireEvent.click(screen.getByRole('button', { name: /All \d+ methods/i }));
    });
  }

  it('renders a "Fit Resamples (CV only)" method option', () => {
    render(<TuningConfigPanel />);
    expect(screen.queryByRole('radio', { name: /Fit Resamples \(CV only\)/i })).toBeNull();
    openAllMethods();
    expect(
      screen.getByRole('radio', { name: /Fit Resamples \(CV only\)/i }),
    ).toBeInTheDocument();
  });

  it('selecting it sets workflowSetConfig.tuningMethod to "fit_resamples"', () => {
    render(<TuningConfigPanel />);
    openAllMethods();
    const option = screen.getByRole('radio', { name: /Fit Resamples \(CV only\)/i });
    act(() => {
      fireEvent.click(option);
    });
    expect(useWorkflowStore.getState().workflowSetConfig.tuningMethod).toBe('fit_resamples');
  });
});

// ---------------------------------------------------------------------------
// Part B — the serializer forwards fit_resamples to tuning.method
// ---------------------------------------------------------------------------

function makeDataConfig(): DataConfig {
  return {
    selectedFileId: 'file-123',
    columnRoles: [
      { column: 'y', role: 'outcome' },
      { column: 'x1', role: 'predictor' },
    ] as DataConfig['columnRoles'],
    dateColumn: 'date',
    outcomeColumn: 'y',
    groupColumn: null,
    excludedGroups: [],
    trainTestSplit: 0.8,
    splitType: 'time',
    nanHandling: { enabled: false } as DataConfig['nanHandling'],
  };
}

function makeWorkflowSetConfig(): WorkflowSetConfig {
  return {
    name: 'test-run',
    mode: 'cross',
    fitMode: 'standard',
    cvFolds: 5,
    tuningMethod: 'fit_resamples',
    tuningGridSize: 5,
    tuningMaxIterations: 50,
    maxModelFits: 1000,
    maxGridSize: 50,
    metrics: ['rmse'],
    primaryMetric: 'rmse',
    parallelWorkers: 1,
    randomSeed: 42,
    perGroupPrep: true,
    prePrepRecipes: false,
    raceBurnIn: 4,
    raceConfidence: 0.05,
    raceMinMargin: 0.05,
    simAnnealRestart: true,
    simAnnealCooling: 0.9,
    geneticPopulationSize: 50,
    geneticCrossoverRate: 0.8,
    geneticMutationRate: 0.1,
    geneticEliteCount: 2,
    geneticSelection: 'tournament',
    geneticCrossover: 'uniform',
    useRawEvaluator: false,
    enforceMaxGridSize: true,
    verbose: true,
    suppressWarnings: false,
    showProgress: false,
    minGroupSize: 30,
    flattenFolds: false,
    allowPooledFallback: false,
  };
}

function makeTimeSeriesSplitConfig(): TimeSeriesSplitConfig {
  return {
    trainTestSplit: 0.8,
    splitType: 'time',
    useExplicitDates: false,
    cvEnabled: false,
    initial: 100,
    assess: 30,
    skip: 0,
    slices: 5,
    cumulative: false,
    windowUnit: 'rows',
  };
}

describe('E7 — convertToAPIConfig forwards fit_resamples to tuning.method', () => {
  it('serializes tuningMethod "fit_resamples" as tuning.method', () => {
    const config: GenerationConfig = {
      dataConfig: makeDataConfig(),
      recipes: [],
      models: [],
      workflowSetConfig: makeWorkflowSetConfig(),
      timeSeriesSplitConfig: makeTimeSeriesSplitConfig(),
      parsedData: null,
      fileId: 'file-123',
    };
    const api = convertToAPIConfig(config);
    expect(api.tuning.method).toBe('fit_resamples');
  });
});
