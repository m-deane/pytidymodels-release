/**
 * Execution History panel: counts agree in number, and "Clear history" can be
 * undone (the Undo action of its toast puts the same entries back).
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import '@testing-library/jest-dom';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { WorkflowHistoryPanel } from '../WorkflowHistoryPanel';
import { useWorkflowStore, type WorkflowHistoryEntry } from '../../../store/workflowStore';
import { useToastStore } from '../../ui/toastStore';

function entry(id: string, over: Partial<WorkflowHistoryEntry> = {}): WorkflowHistoryEntry {
  return {
    id,
    name: `Run ${id}`,
    timestamp: new Date('2026-11-01T10:00:00Z'),
    status: 'completed',
    duration: 2500,
    numWorkflows: 1,
    numModels: 1,
    recipes: ['Basic Recipe'],
    models: ['Linear Regression'],
    tuningMethod: 'none',
    ...over,
  };
}

beforeEach(() => {
  useWorkflowStore.getState().clearWorkflowHistory();
  useToastStore.getState().clearToasts();
});

afterEach(() => {
  cleanup();
});

describe('WorkflowHistoryPanel counts', () => {
  it('reads "1 run", "1 workflow", "1 model" for a single one-model run', () => {
    useWorkflowStore.getState().addWorkflowHistory(entry('a'));
    render(<WorkflowHistoryPanel />);
    expect(screen.getByText('1 run')).toBeInTheDocument();
    expect(screen.getByText('1 workflow')).toBeInTheDocument();
    expect(screen.getByText('1 model')).toBeInTheDocument();
    expect(screen.queryByText(/1 (runs|workflows|models)/)).toBeNull();
  });

  it('uses the plural for more than one', () => {
    const store = useWorkflowStore.getState();
    store.addWorkflowHistory(entry('a', { numWorkflows: 3, numModels: 2 }));
    store.addWorkflowHistory(entry('b', { numWorkflows: 0, numModels: 0 }));
    render(<WorkflowHistoryPanel />);
    expect(screen.getByText('2 runs')).toBeInTheDocument();
    expect(screen.getByText('3 workflows')).toBeInTheDocument();
    expect(screen.getByText('2 models')).toBeInTheDocument();
    expect(screen.getByText('0 workflows')).toBeInTheDocument();
    expect(screen.getByText('0 models')).toBeInTheDocument();
  });

  it('shows the recorded duration', () => {
    useWorkflowStore.getState().addWorkflowHistory(entry('a', { duration: 2500 }));
    render(<WorkflowHistoryPanel />);
    expect(screen.getByText('2.5s')).toBeInTheDocument();
  });
});

describe('Clear history', () => {
  it('is a named button that empties the list and offers Undo', () => {
    const store = useWorkflowStore.getState();
    store.addWorkflowHistory(entry('a'));
    store.addWorkflowHistory(entry('b'));
    render(<WorkflowHistoryPanel />);

    fireEvent.click(screen.getByRole('button', { name: 'Clear history' }));
    expect(useWorkflowStore.getState().workflowHistory).toEqual([]);
    expect(screen.queryByText('Run a')).toBeNull();
    expect(screen.getByText('No workflow executions yet')).toBeInTheDocument();

    const toasts = useToastStore.getState().toasts;
    expect(toasts).toHaveLength(1);
    expect(toasts[0].title).toBe('Execution history cleared');
    expect(toasts[0].action?.label).toBe('Undo');
  });

  it('Undo restores the same entries in the same order', () => {
    const store = useWorkflowStore.getState();
    store.addWorkflowHistory(entry('a'));
    store.addWorkflowHistory(entry('b'));
    render(<WorkflowHistoryPanel />);

    fireEvent.click(screen.getByRole('button', { name: 'Clear history' }));
    useToastStore.getState().toasts[0].action?.onClick();

    expect(useWorkflowStore.getState().workflowHistory.map((e) => e.id)).toEqual(['b', 'a']);
    // The panel follows the store.
    cleanup();
    render(<WorkflowHistoryPanel />);
    const names = screen.getAllByText(/^Run [ab]$/).map((el) => el.textContent);
    expect(names).toEqual(['Run b', 'Run a']);
    expect(within(screen.getByText('Run b').closest('button')!).getByText('1 workflow')).toBeInTheDocument();
  });
});
