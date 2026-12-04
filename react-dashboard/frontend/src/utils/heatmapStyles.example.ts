/**
 * Example usage of heatmap styling utilities.
 *
 * Demonstrates how to use the heatmap functions in the Model Comparison tab
 * Summary Statistics table.
 */

import {
  getHeatmapCellStyle,
  calculateAllColumnStats,
  isHigherBetter,
  getHeatmapColor,
} from './heatmapStyles';

// Example: Model comparison summary statistics
const summaryData = [
  {
    model: 'Linear Regression',
    formula: 'y ~ x1 + x2',
    train_rmse: 2.5,
    test_rmse: 2.8,
    train_rsq: 0.85,
    test_rsq: 0.82,
    train_mae: 1.8,
    test_mae: 2.0,
  },
  {
    model: 'Random Forest',
    formula: 'y ~ x1 + x2 + x3',
    train_rmse: 1.2,
    test_rmse: 1.5,
    train_rsq: 0.92,
    test_rsq: 0.89,
    train_mae: 0.9,
    test_mae: 1.1,
  },
  {
    model: 'XGBoost',
    formula: 'y ~ .',
    train_rmse: 0.8,
    test_rmse: 1.0,
    train_rsq: 0.95,
    test_rsq: 0.93,
    train_mae: 0.6,
    test_mae: 0.8,
  },
];

// Define which columns should have heatmap styling
const numericColumns = [
  'train_rmse',
  'test_rmse',
  'train_rsq',
  'test_rsq',
  'train_mae',
  'test_mae',
];

// Calculate statistics for all numeric columns
const columnStats = calculateAllColumnStats(summaryData, numericColumns);

console.log('=== Heatmap Styling Example ===\n');

// Example 1: Check which metrics are "higher is better"
console.log('Metric Direction (higher is better?):');
numericColumns.forEach(col => {
  console.log(`  ${col}: ${isHigherBetter(col)}`);
});

console.log('\n');

// Example 2: Show color for best/worst values
console.log('Color Examples:');
console.log('  Best RMSE (0.8):', getHeatmapColor(0.8, 0.8, 2.8, false));
console.log('  Worst RMSE (2.8):', getHeatmapColor(2.8, 0.8, 2.8, false));
console.log('  Best R² (0.95):', getHeatmapColor(0.95, 0.82, 0.95, true));
console.log('  Worst R² (0.82):', getHeatmapColor(0.82, 0.82, 0.95, true));

console.log('\n');

// Example 3: Full cell styling for each model
console.log('Full Cell Styles:');
summaryData.forEach(row => {
  console.log(`\n${row.model}:`);

  // RMSE styling (lower is better - should be green for low values)
  const rmseStats = columnStats.get('test_rmse')!;
  const rmseStyle = getHeatmapCellStyle(row.test_rmse, 'test_rmse', rmseStats);
  console.log(`  Test RMSE (${row.test_rmse}):`, rmseStyle);

  // R² styling (higher is better - should be green for high values)
  const rsqStats = columnStats.get('test_rsq')!;
  const rsqStyle = getHeatmapCellStyle(row.test_rsq, 'test_rsq', rsqStats);
  console.log(`  Test R² (${row.test_rsq}):`, rsqStyle);
});

console.log('\n');

// Example 4: Using in React component
console.log('React Component Usage Example:');
console.log(`
// In a table cell component:
const TableCell = ({ value, column, data }) => {
  // Calculate stats once for all columns
  const statsMap = calculateAllColumnStats(data, numericColumns);
  const stats = statsMap.get(column);

  if (!stats) {
    return <td>{value}</td>;
  }

  // Get heatmap styling
  const style = getHeatmapCellStyle(value, column, stats);

  return (
    <td style={style}>
      {typeof value === 'number' ? value.toFixed(3) : value}
    </td>
  );
};

// Or apply to all cells at once:
const StyledTable = ({ data, columns }) => {
  const statsMap = calculateAllColumnStats(data, columns);

  return (
    <table>
      <tbody>
        {data.map((row, i) => (
          <tr key={i}>
            {columns.map(col => {
              const value = row[col];
              const stats = statsMap.get(col);
              const style = stats
                ? getHeatmapCellStyle(value, col, stats)
                : {};

              return (
                <td key={col} style={style}>
                  {typeof value === 'number' ? value.toFixed(3) : value}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
};
`);

console.log('\n=== Expected Results ===');
console.log('For test_rmse (lower is better):');
console.log('  XGBoost (1.0) - lowest → emerald green');
console.log('  Random Forest (1.5) - middle → yellow/amber');
console.log('  Linear (2.8) - highest → red');
console.log('');
console.log('For test_rsq (higher is better):');
console.log('  XGBoost (0.93) - highest → emerald green');
console.log('  Random Forest (0.89) - middle → yellow/amber');
console.log('  Linear (0.82) - lowest → red');
console.log('');
console.log('All colored cells use white text (#ffffff) for contrast.');
