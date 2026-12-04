/**
 * A model that needs a date column cannot be fitted on a file that has none.
 * The builder says so before the run: Start is disabled and the reason under
 * it names the model and what to do.
 */
import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen, cleanup } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { useWorkflowStore, type UploadedFile } from '../../../store/workflowStore';
import { getModelDefinition } from '../../../data/modelDefinitions';
import { buildModelConfig } from '../builder/modelFactory';
import { validateWorkflowConfig } from '../builder/runExecution';
import { sectionForReason } from '../builder/sectionForReason';
import { ModelCompatibilityWarnings } from '../builder/ModelCompatibilityWarnings';
import { StickyRunBar } from '../UnifiedWorkflowBuilder';

function seedFile(withDate: boolean) {
  const rows = Array.from({ length: 40 }, (_, i) => ({
    ...(withDate ? { date: `2021-${String((i % 12) + 1).padStart(2, '0')}-01` } : {}),
    x1: i * 0.5,
    y: i * 1.5,
  }));
  const info = (name: string, dtype: string) => ({
    name,
    dtype,
    nullCount: 0,
    uniqueCount: 40,
    sample: [],
  });
  const file: UploadedFile = {
    id: 'f',
    name: withDate ? 'dated.csv' : 'tabular_nodate.csv',
    size: 100,
    rows: rows.length,
    columns: withDate ? 3 : 2,
    status: 'ready',
    uploadedAt: new Date(),
    parsedData: {
      columns: Object.keys(rows[0]),
      data: rows,
      dtypes: {},
      columnInfo: [
        ...(withDate ? [info('date', 'datetime64[ns]')] : []),
        info('x1', 'float64'),
        info('y', 'float64'),
      ],
      rowCount: rows.length,
      parseErrors: [],
    },
  };
  const store = useWorkflowStore.getState();
  store.resetWorkflow();
  store.addFile(file);
  store.setDataConfig({ selectedFileId: 'f', outcomeColumn: 'y' });
  store.setTimeSeriesSplitConfig({ cvEnabled: false });
}

function useModel(type: string) {
  const def = getModelDefinition(type);
  if (!def) throw new Error(`${type} is missing from the model catalogue`);
  const store = useWorkflowStore.getState();
  store.setModels([buildModelConfig(def, [])]);
  return useWorkflowStore.getState().models[0].name;
}

function validate() {
  const s = useWorkflowStore.getState();
  return validateWorkflowConfig(
    s.dataConfig,
    s.models,
    s.recipes,
    s.getSelectedFile(),
    s.timeSeriesSplitConfig,
    s.workflowSetConfig.tuningMethod,
    s.workflowSetConfig.fitMode,
    s.dataConfig.groupColumn,
    s.workflowSetConfig.minGroupSize,
  );
}

describe('a model that needs a date column, on a file with none', () => {
  afterEach(cleanup);

  describe('validation', () => {
    beforeEach(() => seedFile(false));

    it('is invalid, with a reason that names the model and the fix', () => {
      const name = useModel('arima_reg');
      const result = validate();
      const reason = `${name} needs a date column. Assign one on the Data tab, or disable this model.`;
      expect(result.isValid).toBe(false);
      expect(result.errors).toContain(reason);
      // The "Fix:" link under Start goes to the builder's Data section.
      expect(sectionForReason(reason)).toBe('data');
    });

    it('raises no date-column reason for a model that does not need one', () => {
      useModel('linear_reg');
      expect(validate().errors.filter((e) => /date column/.test(e))).toEqual([]);
    });
  });

  it('is valid once the file has a date column assigned', () => {
    seedFile(true);
    useWorkflowStore.getState().setDataConfig({ dateColumn: 'date' });
    const name = useModel('arima_reg');
    const result = validate();
    expect(result.errors.filter((e) => e.startsWith(name))).toEqual([]);
  });

  it('disables Start and shows the reason as the Fix link', () => {
    seedFile(false);
    const name = useModel('arima_reg');
    render(
      <MemoryRouter initialEntries={['/']}>
        <StickyRunBar />
      </MemoryRouter>,
    );
    expect(screen.getByTestId('run-fix-reason')).toHaveTextContent(
      `Fix: ${name} needs a date column. Assign one on the Data tab, or disable this model.`,
    );
    expect(screen.getByRole('button', { name: /start/i })).toBeDisabled();
  });

  it('states it as a requirement in the Model section, not as "typically"', () => {
    seedFile(false);
    const name = useModel('arima_reg');
    render(<ModelCompatibilityWarnings />);
    const note = screen.getByRole('alert');
    expect(note).toHaveTextContent(`${name} needs a date column.`);
    expect(note).not.toHaveTextContent(/typically/);
  });
});
