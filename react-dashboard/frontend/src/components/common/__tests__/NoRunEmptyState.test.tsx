/**
 * U21: one empty state for every results tab with no run loaded: the same
 * title, and buttons named after the pages they open.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';

import { BacktestTab } from '../../../features/backtest/BacktestTab';
import { ReconcileTab } from '../../../features/dashboard/ReconcileTab';
import { TuningExplorer } from '../../../features/tuning/components/TuningExplorer';
import { useNavigationStore } from '../../../store/navigationStore';
import { useResultsStore } from '../../../store/resultsStore';
import { NoRunEmptyState } from '../NoRunEmptyState';

beforeEach(() => {
  cleanup();
  useResultsStore.setState({ results: [], activeResultId: null });
  useNavigationStore.setState({ mainSection: 'dashboard', workflowTab: 'data', dashboardTab: 'backtest' });
});

describe('NoRunEmptyState', () => {
  it('shows the shared title, what the tab shows, and two named ways forward', () => {
    render(<NoRunEmptyState shows="This tab shows a thing." />);
    expect(screen.getByRole('heading', { name: 'No run loaded' })).toBeInTheDocument();
    expect(screen.getByText(/This tab shows a thing\./)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Go to Build & Execute' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Open a past run in Experiments' })).toBeInTheDocument();
    expect(screen.queryByText(/Workflow Builder/)).not.toBeInTheDocument();
  });

  it('the first button opens Build & Execute', () => {
    render(<NoRunEmptyState shows="x" />);
    fireEvent.click(screen.getByRole('button', { name: 'Go to Build & Execute' }));
    expect(useNavigationStore.getState().mainSection).toBe('workflow');
    expect(useNavigationStore.getState().workflowTab).toBe('build');
  });

  it('the second button opens Experiments', () => {
    render(<NoRunEmptyState shows="x" />);
    fireEvent.click(screen.getByRole('button', { name: 'Open a past run in Experiments' }));
    expect(useNavigationStore.getState().mainSection).toBe('dashboard');
    expect(useNavigationStore.getState().dashboardTab).toBe('experiments');
  });
});

describe('tabs that had their own design, or no way forward', () => {
  it.each([
    ['Backtest', BacktestTab],
    ['Reconcile', ReconcileTab],
    ['Tuning', TuningExplorer],
  ])('%s shows the shared empty state with both buttons', (_name, Tab) => {
    render(<Tab />);
    expect(screen.getByRole('heading', { name: 'No run loaded' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Go to Build & Execute' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Open a past run in Experiments' })).toBeInTheDocument();
  });
});
