/**
 * Ledger redesign (2026-08) — Guided-depth headline rows write through the
 * SAME store setters as the full panels (single write path).
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, fireEvent } from '@testing-library/react';
import { useWorkflowStore } from '../../../store/workflowStore';
import {
  RecipeHeadline,
  ModelHeadline,
  SplitHeadline,
  TuningHeadline,
  ExecuteHeadline,
} from '../builder/SectionHeadlines';

beforeEach(() => {
  useWorkflowStore.getState().resetWorkflow();
});

describe('RecipeHeadline', () => {
  it('lists enabled step chips and routes Add step / Recommend / chip clicks', () => {
    const store = useWorkflowStore.getState();
    store.updateRecipe(store.recipes[0].id, {
      steps: [
        { id: 's1', type: 'step_normalize', name: 'Normalize', params: {}, enabled: true },
        { id: 's2', type: 'step_lag', name: 'Lag', params: {}, enabled: false },
      ],
    });
    const onAddStep = vi.fn();
    const onRecommend = vi.fn();
    const onOpenStep = vi.fn();
    render(<RecipeHeadline onAddStep={onAddStep} onRecommend={onRecommend} onOpenStep={onOpenStep} />);
    expect(screen.getByRole('button', { name: 'Edit Normalize step' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Edit Lag step' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Edit Normalize step' }));
    expect(onOpenStep).toHaveBeenCalledWith('s1');
    fireEvent.click(screen.getByTestId('headline-add-step'));
    expect(onAddStep).toHaveBeenCalled();
    fireEvent.click(screen.getByTestId('headline-recommend-steps'));
    expect(onRecommend).toHaveBeenCalled();
  });
});

describe('ModelHeadline', () => {
  it('renders a chip per model that toggles `enabled` through updateModel', () => {
    render(<ModelHeadline onAddModel={vi.fn()} />);
    const chip = screen.getByRole('switch', { name: /disable linear regression/i });
    expect(chip).toHaveAttribute('aria-checked', 'true');
    fireEvent.click(chip);
    expect(useWorkflowStore.getState().models[0].enabled).toBe(false);
    expect(screen.getByRole('switch', { name: /enable linear regression/i })).toHaveAttribute('aria-checked', 'false');
  });

  it('Add model calls the gallery opener', () => {
    const onAddModel = vi.fn();
    render(<ModelHeadline onAddModel={onAddModel} />);
    fireEvent.click(screen.getByTestId('headline-add-model'));
    expect(onAddModel).toHaveBeenCalled();
  });
});

describe('SplitHeadline', () => {
  it('the train slider writes timeSeriesSplitConfig.trainTestSplit', () => {
    render(<SplitHeadline />);
    const slider = screen.getByRole('slider', { name: /train set percentage/i });
    fireEvent.change(slider, { target: { value: '70' } });
    expect(useWorkflowStore.getState().timeSeriesSplitConfig.trainTestSplit).toBeCloseTo(0.7);
    expect(screen.getByText('70% / 30%')).toBeInTheDocument();
  });

  it('the CV switch is disabled without a date column and enables CV (time split) with one', () => {
    const { rerender } = render(<SplitHeadline />);
    const sw = screen.getByRole('switch', { name: /enable time-series cross-validation/i });
    expect(sw).toBeDisabled();
    expect(screen.getByText(/needs a date column/i)).toBeInTheDocument();
    useWorkflowStore.getState().setDataConfig({ dateColumn: 'date' });
    useWorkflowStore.getState().setTimeSeriesSplitConfig({ cvEnabled: false, splitType: 'random' });
    rerender(<SplitHeadline />);
    fireEvent.click(screen.getByRole('switch', { name: /enable time-series cross-validation/i }));
    const cfg = useWorkflowStore.getState().timeSeriesSplitConfig;
    expect(cfg.cvEnabled).toBe(true);
    expect(cfg.splitType).toBe('time');
  });
});

describe('TuningHeadline', () => {
  it('the switch turns tuning on (bayes, Balanced) and off (none); the method select appears only when on', () => {
    render(<TuningHeadline tunableCount={0} />);
    expect(screen.queryByRole('combobox', { name: /tuning method/i })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('switch', { name: /enable hyperparameter tuning/i }));
    expect(useWorkflowStore.getState().workflowSetConfig.tuningMethod).toBe('bayes');
    const select = screen.getByRole('combobox', { name: /tuning method/i });
    fireEvent.change(select, { target: { value: 'grid' } });
    expect(useWorkflowStore.getState().workflowSetConfig.tuningMethod).toBe('grid');
    fireEvent.click(screen.getByRole('switch', { name: /enable hyperparameter tuning/i }));
    expect(useWorkflowStore.getState().workflowSetConfig.tuningMethod).toBe('none');
  });
});

describe('ExecuteHeadline', () => {
  it('fit mode writes workflowSetConfig.fitMode and reveals the grouping column for nested', () => {
    render(<ExecuteHeadline />);
    expect(screen.queryByRole('combobox', { name: /grouping column/i })).not.toBeInTheDocument();
    fireEvent.change(screen.getByRole('combobox', { name: /^fit mode$/i }), { target: { value: 'nested' } });
    expect(useWorkflowStore.getState().workflowSetConfig.fitMode).toBe('nested');
    expect(screen.getByRole('combobox', { name: /grouping column/i })).toBeInTheDocument();
  });
});
