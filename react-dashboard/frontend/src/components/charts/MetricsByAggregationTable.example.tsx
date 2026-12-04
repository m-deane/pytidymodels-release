/**
 * Example usage of MetricsByAggregationTable component
 *
 * This component matches the Plotly Dash implementation:
 * py_visualize/dash/callbacks/model_comparison_cb.py (lines 784-1131)
 */

import { MetricsByAggregationTable } from './MetricsByAggregationTable';
import type { OutputRow } from '@/types/modelResults';

/**
 * Example 1: Monthly RMSE by Model
 */
export function Example1MonthlyRMSE() {
  // Mock data simulating extract_outputs() format
  const outputs: OutputRow[] = [
    // Model 1 - January
    {
      date: '2024-01-15',
      actuals: 100,
      fitted: 98,
      residuals: 2,
      model_id: 'model_1',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      split: 'train',
    },
    {
      date: '2024-01-20',
      actuals: 105,
      fitted: 103,
      residuals: 2,
      model_id: 'model_1',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      split: 'train',
    },
    // Model 1 - February
    {
      date: '2024-02-10',
      actuals: 110,
      fitted: 108,
      residuals: 2,
      model_id: 'model_1',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      split: 'train',
    },
    // Model 2 - January
    {
      date: '2024-01-15',
      actuals: 100,
      fitted: 95,
      residuals: 5,
      model_id: 'model_2',
      model: 'rand_forest',
      wflow_id: 'recipe_pca',
      split: 'train',
    },
    // Model 2 - February
    {
      date: '2024-02-10',
      actuals: 110,
      fitted: 105,
      residuals: 5,
      model_id: 'model_2',
      model: 'rand_forest',
      wflow_id: 'recipe_pca',
      split: 'train',
    },
  ];

  const selectedModels = [
    'recipe_basic | linear_reg',
    'recipe_pca | rand_forest',
  ];

  return (
    <div style={{ padding: '20px' }}>
      <h2>Example 1: Monthly RMSE Comparison</h2>
      <p>
        Compares RMSE across different months for two models.
        Uses month_label hierarchy for readable column headers.
      </p>
      <MetricsByAggregationTable
        outputs={outputs}
        selectedModels={selectedModels}
        metricName="rmse"
        hierarchyLevels={['month_label']}
        isDark={true}
        decimalPlaces={2}
        rowsPerPage={10}
      />
    </div>
  );
}

/**
 * Example 2: Train vs Test Split
 */
export function Example2TrainTestSplit() {
  const outputs: OutputRow[] = [
    // Model 1 - Train
    {
      date: '2024-01-15',
      actuals: 100,
      fitted: 98,
      residuals: 2,
      model_id: 'model_1',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      split: 'train',
    },
    // Model 1 - Test
    {
      date: '2024-02-15',
      actuals: 105,
      fitted: 100,
      residuals: 5,
      model_id: 'model_1',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      split: 'test',
    },
    // Model 1 - Forecast
    {
      date: '2024-03-15',
      actuals: 110,
      fitted: 102,
      residuals: 8,
      model_id: 'model_1',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      split: 'forecast',
    },
    // Model 2 - Train
    {
      date: '2024-01-15',
      actuals: 100,
      fitted: 95,
      residuals: 5,
      model_id: 'model_2',
      model: 'rand_forest',
      wflow_id: 'recipe_pca',
      split: 'train',
    },
    // Model 2 - Test
    {
      date: '2024-02-15',
      actuals: 105,
      fitted: 98,
      residuals: 7,
      model_id: 'model_2',
      model: 'rand_forest',
      wflow_id: 'recipe_pca',
      split: 'test',
    },
  ];

  const selectedModels = [
    'recipe_basic | linear_reg',
    'recipe_pca | rand_forest',
  ];

  return (
    <div style={{ padding: '20px' }}>
      <h2>Example 2: SMAPE by Split</h2>
      <p>
        Compares SMAPE across train/test/forecast splits.
        Columns are automatically ordered: train → test → forecast.
      </p>
      <MetricsByAggregationTable
        outputs={outputs}
        selectedModels={selectedModels}
        metricName="smape"
        hierarchyLevels={['split']}
        isDark={true}
        decimalPlaces={2}
        rowsPerPage={10}
      />
    </div>
  );
}

/**
 * Example 3: R² by Quarter (Higher is Better)
 */
export function Example3QuarterlyRSQ() {
  const outputs: OutputRow[] = [
    // Model 1 - Q1
    {
      date: '2024-01-15',
      actuals: 100,
      fitted: 98,
      residuals: 2,
      model_id: 'model_1',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      split: 'train',
    },
    {
      date: '2024-02-15',
      actuals: 105,
      fitted: 103,
      residuals: 2,
      model_id: 'model_1',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      split: 'train',
    },
    // Model 1 - Q2
    {
      date: '2024-04-15',
      actuals: 110,
      fitted: 109,
      residuals: 1,
      model_id: 'model_1',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      split: 'train',
    },
    // Model 2 - Q1
    {
      date: '2024-01-15',
      actuals: 100,
      fitted: 95,
      residuals: 5,
      model_id: 'model_2',
      model: 'rand_forest',
      wflow_id: 'recipe_pca',
      split: 'train',
    },
    // Model 2 - Q2
    {
      date: '2024-04-15',
      actuals: 110,
      fitted: 107,
      residuals: 3,
      model_id: 'model_2',
      model: 'rand_forest',
      wflow_id: 'recipe_pca',
      split: 'train',
    },
  ];

  const selectedModels = [
    'recipe_basic | linear_reg',
    'recipe_pca | rand_forest',
  ];

  return (
    <div style={{ padding: '20px' }}>
      <h2>Example 3: Quarterly R² Comparison</h2>
      <p>
        Compares R² across quarters. Note the color scale is REVERSED
        (green=high, red=low) because higher R² is better.
      </p>
      <MetricsByAggregationTable
        outputs={outputs}
        selectedModels={selectedModels}
        metricName="rsq"
        hierarchyLevels={['quarter']}
        isDark={true}
        decimalPlaces={3}
        rowsPerPage={10}
      />
    </div>
  );
}

/**
 * Example 4: Multi-level Hierarchy (Year + Quarter)
 */
export function Example4YearQuarter() {
  const outputs: OutputRow[] = [
    // 2023 Q4
    {
      date: '2023-10-15',
      actuals: 95,
      fitted: 93,
      residuals: 2,
      model_id: 'model_1',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      split: 'train',
    },
    // 2024 Q1
    {
      date: '2024-01-15',
      actuals: 100,
      fitted: 98,
      residuals: 2,
      model_id: 'model_1',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      split: 'train',
    },
    // 2024 Q2
    {
      date: '2024-04-15',
      actuals: 105,
      fitted: 103,
      residuals: 2,
      model_id: 'model_1',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      split: 'train',
    },
  ];

  const selectedModels = ['recipe_basic | linear_reg'];

  return (
    <div style={{ padding: '20px' }}>
      <h2>Example 4: Year + Quarter Hierarchy</h2>
      <p>
        Uses multiple hierarchy levels to create combined period labels.
        Column headers show: 2023 | Q4, 2024 | Q1, etc.
      </p>
      <MetricsByAggregationTable
        outputs={outputs}
        selectedModels={selectedModels}
        metricName="mae"
        hierarchyLevels={['year', 'quarter']}
        isDark={true}
        decimalPlaces={2}
        rowsPerPage={10}
      />
    </div>
  );
}

/**
 * Example 5: Grouped Models (Panel Data)
 */
export function Example5GroupedModels() {
  const outputs: OutputRow[] = [
    // Group A - Model 1 - January
    {
      date: '2024-01-15',
      actuals: 100,
      fitted: 98,
      residuals: 2,
      model_id: 'model_1_A',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      group: 'A',
      split: 'train',
    },
    // Group B - Model 1 - January
    {
      date: '2024-01-15',
      actuals: 200,
      fitted: 195,
      residuals: 5,
      model_id: 'model_1_B',
      model: 'linear_reg',
      wflow_id: 'recipe_basic',
      group: 'B',
      split: 'train',
    },
  ];

  const selectedModels = [
    'recipe_basic | A | linear_reg',
    'recipe_basic | B | linear_reg',
  ];

  return (
    <div style={{ padding: '20px' }}>
      <h2>Example 5: Grouped/Panel Models</h2>
      <p>
        Compares models across different groups (e.g., stores, regions).
        Each row shows a unique workflow | group | model combination.
      </p>
      <MetricsByAggregationTable
        outputs={outputs}
        selectedModels={selectedModels}
        metricName="rmse"
        hierarchyLevels={['month_label']}
        isDark={true}
        decimalPlaces={2}
        rowsPerPage={10}
      />
    </div>
  );
}

/**
 * All Examples Component
 */
export function AllExamples() {
  return (
    <div style={{ padding: '40px', backgroundColor: '#0f172a', minHeight: '100vh' }}>
      <h1 style={{ color: 'white', marginBottom: '40px' }}>
        MetricsByAggregationTable Examples
      </h1>

      <div style={{ display: 'flex', flexDirection: 'column', gap: '40px' }}>
        <Example1MonthlyRMSE />
        <Example2TrainTestSplit />
        <Example3QuarterlyRSQ />
        <Example4YearQuarter />
        <Example5GroupedModels />
      </div>
    </div>
  );
}
