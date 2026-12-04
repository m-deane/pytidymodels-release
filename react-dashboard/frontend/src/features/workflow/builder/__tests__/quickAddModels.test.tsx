import { describe, it, expect, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';

import { ModelHeadline } from '../SectionHeadlines';
import { ModelManager } from '../ModelManager';
import { buildModelConfig } from '../modelFactory';
import { getModelDefinition } from '../../../../data/modelDefinitions';
import { useWorkflowStore } from '../../../../store/workflowStore';

function reset() {
  useWorkflowStore.setState({
    models: [],
    dataConfig: { ...useWorkflowStore.getState().dataConfig, dateColumn: 'date' },
  });
}

describe('quick-add model chips', () => {
  beforeEach(reset);

  it('headline chip adds Random Forest in one tap and then hides itself', () => {
    render(<ModelHeadline onAddModel={() => {}} />);
    fireEvent.click(screen.getByRole('button', { name: 'Quick add Random Forest' }));
    const models = useWorkflowStore.getState().models;
    expect(models.map((m) => m.type)).toEqual(['rand_forest']);
    expect(models[0].enabled).toBe(true);
    expect(models[0].params.every((p) => p.tune === false)).toBe(true);
    expect(screen.queryByRole('button', { name: 'Quick add Random Forest' })).toBeNull();
    expect(screen.getByRole('button', { name: 'Quick add Boosted Trees' })).toBeInTheDocument();
  });

  it('keeps the Add model button as the path to the full gallery', () => {
    render(<ModelHeadline onAddModel={() => {}} />);
    expect(screen.getByTestId('headline-add-model')).toBeInTheDocument();
  });

  it('panel header chip adds Boosted Trees without opening the gallery', () => {
    render(<ModelManager />);
    fireEvent.click(screen.getByRole('button', { name: 'Quick add Boosted Trees' }));
    expect(useWorkflowStore.getState().models.map((m) => m.type)).toEqual(['boost_tree']);
    expect(screen.queryByLabelText('Search models')).toBeNull();
  });

  it('buildModelConfig suffixes a repeated type', () => {
    const def = getModelDefinition('rand_forest')!;
    const first = buildModelConfig(def, []);
    const second = buildModelConfig(def, [first]);
    expect(first.name).toBe('Random Forest');
    expect(second.name).toBe('Random Forest 2');
    expect(second.id).not.toBe(first.id);
  });
});
