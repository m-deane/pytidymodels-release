/**
 * Example usage of MultiModelTimeSeries component
 */

import { MultiModelTimeSeries, MultiModelResiduals } from './MultiModelTimeSeries';
import type { OutputRow } from '@/types/modelResults';

// Sample data
const sampleOutputs: OutputRow[] = [
  {
    date: '2024-01-01',
    actuals: 100,
    fitted: 98,
    residuals: 2,
    model_id: 'model_1',
    model: 'Linear Regression',
    model_unique: 'wflow_1 | group_a | Linear Regression',
    wflow_id: 'wflow_1',
    group: 'group_a',
    split: 'train',
  },
  {
    date: '2024-01-02',
    actuals: 105,
    fitted: 103,
    residuals: 2,
    model_id: 'model_1',
    model: 'Linear Regression',
    model_unique: 'wflow_1 | group_a | Linear Regression',
    wflow_id: 'wflow_1',
    group: 'group_a',
    split: 'train',
  },
  {
    date: '2024-01-03',
    actuals: 110,
    fitted: 108,
    residuals: 2,
    model_id: 'model_1',
    model: 'Linear Regression',
    model_unique: 'wflow_1 | group_a | Linear Regression',
    wflow_id: 'wflow_1',
    group: 'group_a',
    split: 'test',
  },
  {
    date: '2024-01-01',
    actuals: 100,
    fitted: 101,
    residuals: -1,
    model_id: 'model_2',
    model: 'Random Forest',
    model_unique: 'wflow_2 | group_a | Random Forest',
    wflow_id: 'wflow_2',
    group: 'group_a',
    split: 'train',
  },
  {
    date: '2024-01-02',
    actuals: 105,
    fitted: 106,
    residuals: -1,
    model_id: 'model_2',
    model: 'Random Forest',
    model_unique: 'wflow_2 | group_a | Random Forest',
    wflow_id: 'wflow_2',
    group: 'group_a',
    split: 'train',
  },
  {
    date: '2024-01-03',
    actuals: 110,
    fitted: 111,
    residuals: -1,
    model_id: 'model_2',
    model: 'Random Forest',
    model_unique: 'wflow_2 | group_a | Random Forest',
    wflow_id: 'wflow_2',
    group: 'group_a',
    split: 'test',
  },
];

export function MultiModelTimeSeriesExample() {
  return (
    <div className="space-y-8 p-4">
      <div>
        <h2 className="text-lg font-semibold mb-4">Fitted vs Actuals (Daily)</h2>
        <MultiModelTimeSeries
          outputs={sampleOutputs}
          selectedModels={[
            'wflow_1 | group_a | Linear Regression',
            'wflow_2 | group_a | Random Forest',
          ]}
          valueColumn="fitted"
          hierarchyLevel="D"
          showSplitIndicator={true}
          isDark={true}
          height={400}
        />
      </div>

      <div>
        <h2 className="text-lg font-semibold mb-4">Residuals Over Time</h2>
        <MultiModelResiduals
          outputs={sampleOutputs}
          selectedModels={[
            'wflow_1 | group_a | Linear Regression',
            'wflow_2 | group_a | Random Forest',
          ]}
          hierarchyLevel="D"
          isDark={true}
          height={300}
        />
      </div>

      <div>
        <h2 className="text-lg font-semibold mb-4">Actuals Only</h2>
        <MultiModelTimeSeries
          outputs={sampleOutputs}
          selectedModels={[
            'wflow_1 | group_a | Linear Regression',
            'wflow_2 | group_a | Random Forest',
          ]}
          valueColumn="actuals"
          hierarchyLevel="D"
          isDark={true}
          height={300}
        />
      </div>

      <div>
        <h2 className="text-lg font-semibold mb-4">Light Theme Example</h2>
        <MultiModelTimeSeries
          outputs={sampleOutputs}
          selectedModels={[
            'wflow_1 | group_a | Linear Regression',
            'wflow_2 | group_a | Random Forest',
          ]}
          valueColumn="fitted"
          hierarchyLevel="D"
          showSplitIndicator={true}
          isDark={false}
          height={400}
        />
      </div>
    </div>
  );
}
