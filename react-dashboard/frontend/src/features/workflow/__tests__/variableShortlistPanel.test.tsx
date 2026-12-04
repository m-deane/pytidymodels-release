/**
 * VariableShortlistPanel — builder-side edit + version snapshots.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { VariableShortlistPanel } from '../VariableShortlistPanel';
import { openVariableShortlist } from './_studioHelpers';
import {
  getSavedVariableShortlists,
  saveVariableShortlist,
} from '../templateStore';
import { useWorkflowStore } from '../../../store/workflowStore';
import { useNavigationStore } from '../../../store/navigationStore';

beforeEach(() => {
  localStorage.clear();
  useWorkflowStore.getState().resetWorkflow();
  useNavigationStore.setState({
    pendingShortlistId: null,
    openFormulaGrid: false,
    mainSection: 'workflow',
    workflowTab: 'build',
  });
});

function addCustom(name: string) {
  fireEvent.change(screen.getByTestId('variable-shortlist-custom'), {
    target: { value: name },
  });
  fireEvent.click(screen.getByTestId('variable-shortlist-add-custom'));
}

// The panel is collapsed to a one-line header by default (Ledger redesign);
// every control lives behind the Show ▾ disclosure, so open it after render.
function renderPanel() {
  const result = render(<VariableShortlistPanel />);
  openVariableShortlist();
  return result;
}

describe('VariableShortlistPanel — collapsed by default', () => {
  it('renders only the header until Show ▾ is clicked, and Hide ▴ collapses it again', () => {
    render(<VariableShortlistPanel />);
    const toggle = screen.getByTestId('variable-shortlist-toggle');
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.getByText('Variable shortlist')).toBeInTheDocument();
    expect(screen.queryByTestId('variable-shortlist-name')).not.toBeInTheDocument();
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByTestId('variable-shortlist-name')).toBeInTheDocument();
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByTestId('variable-shortlist-name')).not.toBeInTheDocument();
  });
});

describe('VariableShortlistPanel', () => {
  it('saves a new shortlist from manually added variables and tracks it', () => {
    renderPanel();

    fireEvent.change(screen.getByTestId('variable-shortlist-name'), {
      target: { value: 'Linear screen' },
    });
    fireEvent.change(screen.getByTestId('variable-shortlist-stage'), {
      target: { value: 'initial' },
    });
    addCustom('promo');
    addCustom('price');
    fireEvent.click(screen.getByTestId('variable-shortlist-save-version'));

    const saved = getSavedVariableShortlists();
    expect(saved).toHaveLength(1);
    expect(saved[0].name).toBe('Linear screen');
    expect(saved[0].stage).toBe('initial');
    expect(saved[0].variables).toEqual(['promo', 'price']);
    expect(saved[0].version).toBe(1);
    expect(useWorkflowStore.getState().activeShortlistId).toBe(saved[0].id);
    expect(screen.getByTestId('variable-shortlist-active-badge')).toHaveTextContent(/v1/);
  });

  it('Save as new version snapshots without overwriting v1', () => {
    const v1 = saveVariableShortlist('Linear screen', 'outcome', ['promo', 'price', 'noise'], undefined, undefined, {
      stage: 'initial',
    });
    useWorkflowStore.getState().setActiveShortlistId(v1.id);

    renderPanel();

    fireEvent.click(screen.getByRole('checkbox', { name: 'noise' }));
    fireEvent.change(screen.getByTestId('variable-shortlist-stage'), {
      target: { value: 'after VIF' },
    });
    fireEvent.click(screen.getByTestId('variable-shortlist-save-version'));

    const all = getSavedVariableShortlists();
    expect(all.map((s) => s.version).sort()).toEqual([1, 2]);
    const latest = all.find((s) => s.version === 2)!;
    expect(latest.variables).toEqual(['promo', 'price']);
    expect(latest.stage).toBe('after VIF');
    expect(getSavedVariableShortlists().find((s) => s.id === v1.id)?.variables).toEqual([
      'promo',
      'price',
      'noise',
    ]);
    expect(screen.getByTestId('variable-shortlist-history')).toHaveTextContent(/after VIF/);
  });

  it('Update this version mutates in place', () => {
    const v1 = saveVariableShortlist('Linear screen', 'outcome', ['promo']);
    useWorkflowStore.getState().setActiveShortlistId(v1.id);
    renderPanel();

    addCustom('price');
    fireEvent.click(screen.getByTestId('variable-shortlist-update'));

    expect(getSavedVariableShortlists()).toHaveLength(1);
    expect(getSavedVariableShortlists()[0].variables).toEqual(['promo', 'price']);
  });

  it('Use in Formula Grid hands off the active version', () => {
    const v1 = saveVariableShortlist('Linear screen', 'outcome', ['promo']);
    useWorkflowStore.getState().setActiveShortlistId(v1.id);
    renderPanel();

    fireEvent.click(screen.getByTestId('variable-shortlist-send'));

    const nav = useNavigationStore.getState();
    expect(nav.pendingShortlistId).toBe(v1.id);
    expect(nav.openFormulaGrid).toBe(true);
    expect(nav.mainSection).toBe('workflow');
  });

  it('lists recipe-created columns from the last bake snapshot', () => {
    useWorkflowStore.getState().setLastBakeColumns({
      recipeId: 'r1',
      recipeName: 'Basic Recipe',
      columns: ['promo', 'sales_lag_1'],
      newColumns: ['sales_lag_1'],
      bakedAt: new Date().toISOString(),
      fileId: 'f1',
    });

    renderPanel();

    expect(screen.getByTestId('variable-shortlist-bake-hint')).toHaveTextContent('sales_lag_1');
    expect(screen.getByTestId('variable-shortlist-recipe-col')).toHaveTextContent('sales_lag_1');
  });

  it('warns when the active shortlist outcome does not match the current data', () => {
    const saved = saveVariableShortlist('Linear screen', 'sales', ['missing_lag'], {
      fileId: 'file-old',
    });
    useWorkflowStore.getState().addFile({
      id: 'file-new',
      name: 'data.csv',
      size: 1,
      rows: 2,
      columns: 2,
      status: 'ready',
      uploadedAt: new Date(),
      parsedData: {
        columns: ['promo', 'outcome'],
        data: [],
        dtypes: { promo: 'float64', outcome: 'float64' },
        columnInfo: [
          { name: 'promo', dtype: 'float64', nullCount: 0, uniqueCount: 2, sample: [] },
          { name: 'outcome', dtype: 'float64', nullCount: 0, uniqueCount: 2, sample: [] },
        ],
        rowCount: 2,
        parseErrors: [],
      },
    });
    useWorkflowStore.getState().setDataConfig({
      selectedFileId: 'file-new',
      outcomeColumn: 'outcome',
    });
    useWorkflowStore.getState().setActiveShortlistId(saved.id);

    renderPanel();

    const warn = screen.getByTestId('variable-shortlist-mismatch');
    expect(warn).toHaveTextContent(/sales/);
    expect(warn).toHaveTextContent(/missing_lag/);
    expect(warn).toHaveTextContent(/different uploaded file/);
  });
});
