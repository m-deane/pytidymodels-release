/**
 * TileEditModal
 * Modal dialog for editing tile configuration: title, type-specific options,
 * chart variant, metric selection, table data, text formatting, filter and slicer config.
 */

import { useState, useMemo } from 'react';
import { Modal } from '../ui/Modal';
import { Input } from '../ui/Input';
import { Select } from '../ui/Select';
import {
  type ReportTile,
  type TileSize,
  type ChartVariant,
  type TableVariant,
  CHART_VARIANT_OPTIONS,
  TABLE_VARIANT_OPTIONS,
  METRIC_OPTIONS,
} from '../../store/reportTileStore';
import { useWorkflowStore } from '../../store/workflowStore';
import { useResultsStore } from '../../store/resultsStore';
import { columnKind } from './datasetProfile';

interface TileEditModalProps {
  tile: ReportTile | null;
  isOpen: boolean;
  onClose: () => void;
  onSave: (id: string, updates: Partial<Omit<ReportTile, 'id'>>) => void;
}

const SIZE_OPTIONS = [
  { value: 'small', label: 'Small (1 column)' },
  { value: 'medium', label: 'Medium (2 columns)' },
  { value: 'large', label: 'Large (3 columns, tall)' },
  { value: 'full', label: 'Full Width (3 columns)' },
];

const FORMAT_OPTIONS = [
  { value: 'number', label: 'Number' },
  { value: 'percent', label: 'Percent' },
  { value: 'currency', label: 'Currency' },
];

const HEADING_OPTIONS = [
  { value: 'none', label: 'Normal text' },
  { value: 'h1', label: 'Heading 1' },
  { value: 'h2', label: 'Heading 2' },
  { value: 'h3', label: 'Heading 3' },
];

const FILTER_TYPE_OPTIONS = [
  { value: 'model', label: 'Model' },
  { value: 'group', label: 'Group' },
  { value: 'split', label: 'Split' },
];

/** A metric filter narrows no tile, so it is offered only on a tile saved with one. */
const METRIC_FILTER_OPTION = { value: 'metric', label: 'Metric' };

/** Numeric fields of a result's output rows a range slicer can narrow. */
const OUTPUT_NUMERIC_FIELDS = ['actuals', 'fitted', 'residuals', 'forecast'];

const DISPLAY_AS_OPTIONS = [
  { value: 'dropdown', label: 'Dropdown' },
  { value: 'checkbox_list', label: 'Checkbox List' },
  { value: 'radio', label: 'Radio Buttons' },
];

const SLICER_TYPE_OPTIONS = [
  { value: 'date_range', label: 'Date Range' },
  { value: 'numeric_range', label: 'Numeric Range' },
];

export function TileEditModal({ tile, isOpen, onClose, onSave }: TileEditModalProps) {
  const [title, setTitle] = useState('');
  const [size, setSize] = useState<TileSize>('medium');
  const [metric, setMetric] = useState('test_rmse');
  const [format, setFormat] = useState('number');
  const [higherIsBetter, setHigherIsBetter] = useState(false);
  const [chartVariant, setChartVariant] = useState<ChartVariant>('model_comparison_bar');
  const [dataField, setDataField] = useState('test_rmse');
  const [tableVariant, setTableVariant] = useState<TableVariant>('metrics_summary');
  const [content, setContent] = useState('');
  const [textBold, setTextBold] = useState(false);
  const [textItalic, setTextItalic] = useState(false);
  const [textHeading, setTextHeading] = useState('none');
  const [columnName, setColumnName] = useState('');
  const [selectedMetrics, setSelectedMetrics] = useState<string[]>(['test_rmse', 'test_mae', 'test_rsq']);
  // Filter tile state
  const [filterType, setFilterType] = useState('model');
  const [displayAs, setDisplayAs] = useState('dropdown');
  const [filterLabel, setFilterLabel] = useState('');
  // Slicer tile state
  const [slicerType, setSlicerType] = useState('date_range');
  const [slicerColumn, setSlicerColumn] = useState('');
  const [slicerLabel, setSlicerLabel] = useState('');
  const [appliedTileId, setAppliedTileId] = useState<string | null>(null);
  const [prevMetric, setPrevMetric] = useState(metric);

  const tileId = tile?.id ?? null;
  if (tile && tileId !== appliedTileId) {
    const nextMetric = tile.config.metric || 'test_rmse';
    const catalog = METRIC_OPTIONS.find((option) => option.value === nextMetric);
    setAppliedTileId(tileId);
    setPrevMetric(nextMetric);
    setTitle(tile.title);
    setSize(tile.size);
    setMetric(nextMetric);
    setFormat(tile.config.format || 'number');
    setHigherIsBetter(catalog ? catalog.higherIsBetter : Boolean(tile.config.higherIsBetter));
    setChartVariant(tile.config.chartVariant || 'model_comparison_bar');
    setDataField(tile.config.dataField || 'test_rmse');
    setTableVariant(tile.config.tableVariant || 'metrics_summary');
    setContent(tile.config.content || '');
    setTextBold(tile.config.textBold || false);
    setTextItalic(tile.config.textItalic || false);
    setTextHeading(tile.config.textHeading || 'none');
    setColumnName(tile.config.columnName || '');
    setSelectedMetrics(tile.config.selectedMetrics || ['test_rmse', 'test_mae', 'test_rsq']);
    setFilterType(tile.config.filterType || 'model');
    setDisplayAs(tile.config.displayAs || 'dropdown');
    setFilterLabel(tile.config.label || '');
    setSlicerType(tile.config.slicerType || 'date_range');
    setSlicerColumn(tile.config.slicerColumn || '');
    setSlicerLabel(tile.config.label || '');
  } else if (metric !== prevMetric) {
    setPrevMetric(metric);
    const found = METRIC_OPTIONS.find((option) => option.value === metric);
    if (found) setHigherIsBetter(found.higherIsBetter);
  }

  // Select STABLE references (the action + the file id) and derive the column
  // list in a memo. Calling s.getAvailableColumns() directly inside the selector
  // returns a new array every render (the `|| []` fallback), which under Zustand
  // v5 / useSyncExternalStore triggers "getSnapshot should be cached" →
  // "Maximum update depth exceeded" (Reports tab infinite-render crash).
  const getAvailableColumns = useWorkflowStore((s) => s.getAvailableColumns);
  const selectedFileId = useWorkflowStore((s) => s.dataConfig.selectedFileId);
  const availableColumns = useMemo(
    () => getAvailableColumns(),
    [getAvailableColumns, selectedFileId],
  );
  const numericColumnOptions = availableColumns
    .filter((c) => columnKind(c.dtype) === 'numeric')
    .map((c) => ({ value: c.name, label: c.name }));

  // A range slicer narrows the result's output rows, so its columns are theirs.
  const activeResult = useResultsStore((s) => s.getActiveResult());
  const slicerColumnOptions = useMemo(() => {
    const rows = activeResult?.outputs ?? [];
    return OUTPUT_NUMERIC_FIELDS.filter((field) =>
      rows.some((row) => {
        const value = (row as unknown as Record<string, unknown>)[field];
        return typeof value === 'number' && Number.isFinite(value);
      }),
    ).map((field) => ({ value: field, label: field }));
  }, [activeResult]);
  const filterTypeOptions =
    tile?.config.filterType === 'metric' ? [...FILTER_TYPE_OPTIONS, METRIC_FILTER_OPTION] : FILTER_TYPE_OPTIONS;

  const handleSave = () => {
    if (!tile) return;

    const updates: Partial<Omit<ReportTile, 'id'>> = {
      title,
      size,
    };

    const config = { ...tile.config };

    if (tile.type === 'metric_card') {
      config.metric = metric;
      config.format = format as 'number' | 'percent' | 'currency';
      config.higherIsBetter = higherIsBetter;
    } else if (tile.type === 'chart') {
      config.chartVariant = chartVariant;
      config.dataField = dataField;
      // The column picker shows the first numeric column when none was chosen.
      config.columnName =
        chartVariant === 'distribution_histogram'
          ? columnName || numericColumnOptions[0]?.value || ''
          : columnName;
      config.selectedMetrics = selectedMetrics;
      // Set legacy chartType based on variant
      if (chartVariant === 'forecast_vs_actuals' || chartVariant === 'time_series_overview') {
        config.chartType = 'line';
      } else if (chartVariant === 'actual_vs_fitted_scatter' || chartVariant === 'residuals_vs_fitted') {
        config.chartType = 'scatter';
      } else {
        config.chartType = 'bar';
      }
    } else if (tile.type === 'table') {
      config.tableVariant = tableVariant;
      // Set default columns based on variant
      if (tableVariant === 'coefficients') {
        config.columns = ['variable', 'coefficient', 'std_error', 'p_value', 'vif'];
      } else if (tableVariant === 'feature_importance') {
        config.columns = ['variable', 'coefficient'];
      } else if (tableVariant === 'dataset_overview') {
        config.columns = ['property', 'value'];
      } else if (tableVariant === 'column_statistics') {
        config.columns = ['name', 'type', 'non_null', 'unique', 'mean', 'std', 'min', 'max'];
      } else if (tableVariant === 'residuals_table') {
        config.columns = ['date', 'actuals', 'fitted', 'residuals'];
      } else if (tableVariant === 'model_comparison_full') {
        // Dynamic — determined at render time
        config.columns = undefined;
      } else {
        config.columns = ['model', 'test_rmse', 'test_rsq', 'test_mape', 'test_smape'];
      }
    } else if (tile.type === 'text') {
      config.content = content;
      config.textBold = textBold;
      config.textItalic = textItalic;
      config.textHeading = textHeading as 'none' | 'h1' | 'h2' | 'h3';
    } else if (tile.type === 'filter') {
      config.filterType = filterType as 'model' | 'group' | 'metric' | 'split';
      config.displayAs = displayAs as 'dropdown' | 'checkbox_list' | 'radio';
      config.label = filterLabel || filterType;
    } else if (tile.type === 'slicer') {
      config.slicerType = slicerType as 'date_range' | 'numeric_range';
      config.slicerColumn =
        slicerType === 'numeric_range' ? slicerColumn || slicerColumnOptions[0]?.value || '' : slicerColumn;
      config.label = slicerLabel || (slicerType === 'date_range' ? 'Date Range' : 'Range');
    }

    updates.config = config;
    onSave(tile.id, updates);
    onClose();
  };

  if (!tile) return null;

  return (
    <Modal
      isOpen={isOpen}
      onClose={onClose}
      title={`Edit Tile: ${tile.type.replace(/_/g, ' ')}`}
      size="md"
      footer={
        <>
          <button
            onClick={onClose}
            className="px-4 py-2 text-sm rounded-lg border border-[var(--border-primary)]
              text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] transition-colors"
          >
            Cancel
          </button>
          <button
            onClick={handleSave}
            className="px-4 py-2 text-sm rounded-lg bg-[var(--primary)] text-[var(--on-primary)]
              hover:bg-[var(--primary-hover)] transition-colors font-medium"
          >
            Save Changes
          </button>
        </>
      }
    >
      <div className="space-y-5">
        {/* Common: Title */}
        <Input
          label="Title"
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          placeholder="Tile title"
        />

        {/* Common: Size */}
        <Select
          label="Size"
          options={SIZE_OPTIONS}
          value={size}
          onChange={(v) => setSize(v as TileSize)}
        />

        {/* Metric Card Options */}
        {tile.type === 'metric_card' && (
          <>
            <Select
              label="Metric"
              options={METRIC_OPTIONS.map((m) => ({ value: m.value, label: m.label }))}
              value={metric}
              onChange={setMetric}
            />
            <Select
              label="Format"
              options={FORMAT_OPTIONS}
              value={format}
              onChange={setFormat}
            />
            <label className="flex items-center gap-2 text-sm text-[var(--text-secondary)] cursor-pointer">
              <input
                type="checkbox"
                checked={higherIsBetter}
                onChange={(e) => setHigherIsBetter(e.target.checked)}
                className="w-4 h-4 rounded border-[var(--border-primary)] text-[var(--primary)]
                  focus:ring-[var(--accent-text)] bg-[var(--bg-tertiary)]"
              />
              Higher is better (affects color coding)
            </label>
          </>
        )}

        {/* Chart Options */}
        {tile.type === 'chart' && (
          <>
            <Select
              label="Chart Type"
              options={CHART_VARIANT_OPTIONS.map((c) => ({ value: c.value, label: c.label }))}
              value={chartVariant}
              onChange={(v) => setChartVariant(v as ChartVariant)}
            />
            {(chartVariant === 'model_comparison_bar' || chartVariant === 'metric_heatmap') && (
              <Select
                label="Data Field"
                options={METRIC_OPTIONS.filter((m) => m.value !== 'best_model').map((m) => ({
                  value: m.value,
                  label: m.label,
                }))}
                value={dataField}
                onChange={setDataField}
              />
            )}
            {chartVariant === 'distribution_histogram' && numericColumnOptions.length > 0 && (
              <Select
                label="Column"
                options={numericColumnOptions}
                value={columnName || numericColumnOptions[0].value}
                onChange={setColumnName}
              />
            )}
            {chartVariant === 'metric_comparison_grouped' && (
              <div>
                <label className="block text-sm font-medium text-[var(--text-secondary)] mb-1">
                  Metrics to Compare
                </label>
                <div className="grid grid-cols-2 gap-1 max-h-[160px] overflow-auto">
                  {METRIC_OPTIONS.filter((m) => m.value !== 'best_model').map((m) => (
                    <label key={m.value} className="flex items-center gap-1.5 text-xs text-[var(--text-secondary)] cursor-pointer py-0.5">
                      <input
                        type="checkbox"
                        checked={selectedMetrics.includes(m.value)}
                        onChange={(e) => {
                          if (e.target.checked) {
                            setSelectedMetrics([...selectedMetrics, m.value]);
                          } else {
                            setSelectedMetrics(selectedMetrics.filter((s) => s !== m.value));
                          }
                        }}
                        className="w-3.5 h-3.5 rounded border-[var(--border-primary)] text-[var(--primary)]
                          focus:ring-[var(--accent-text)] bg-[var(--bg-tertiary)]"
                      />
                      {m.label}
                    </label>
                  ))}
                </div>
              </div>
            )}
          </>
        )}

        {/* Table Options */}
        {tile.type === 'table' && (
          <Select
            label="Table Data"
            options={TABLE_VARIANT_OPTIONS.map((t) => ({ value: t.value, label: t.label }))}
            value={tableVariant}
            onChange={(v) => setTableVariant(v as TableVariant)}
          />
        )}

        {/* Text Options */}
        {tile.type === 'text' && (
          <>
            <div>
              <label className="block text-sm font-medium text-[var(--text-secondary)] mb-1">
                Content
              </label>
              <textarea
                value={content}
                onChange={(e) => setContent(e.target.value)}
                rows={5}
                className="w-full rounded-md border px-3 py-2 text-sm
                  bg-[var(--bg-tertiary)] text-[var(--text-primary)]
                  border-[var(--border-primary)] focus:ring-2 focus:ring-[var(--accent-text)]
                  focus:outline-none focus:border-transparent resize-y"
                placeholder="Enter your text..."
              />
            </div>
            <Select
              label="Heading Style"
              options={HEADING_OPTIONS}
              value={textHeading}
              onChange={setTextHeading}
            />
            <div className="flex items-center gap-4">
              <label className="flex items-center gap-2 text-sm text-[var(--text-secondary)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={textBold}
                  onChange={(e) => setTextBold(e.target.checked)}
                  className="w-4 h-4 rounded border-[var(--border-primary)] text-[var(--primary)]
                    focus:ring-[var(--accent-text)] bg-[var(--bg-tertiary)]"
                />
                <span className="font-bold">Bold</span>
              </label>
              <label className="flex items-center gap-2 text-sm text-[var(--text-secondary)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={textItalic}
                  onChange={(e) => setTextItalic(e.target.checked)}
                  className="w-4 h-4 rounded border-[var(--border-primary)] text-[var(--primary)]
                    focus:ring-[var(--accent-text)] bg-[var(--bg-tertiary)]"
                />
                <span className="italic">Italic</span>
              </label>
            </div>
          </>
        )}

        {/* Filter Options */}
        {tile.type === 'filter' && (
          <>
            <Select
              label="Filter Type"
              options={filterTypeOptions}
              value={filterType}
              onChange={setFilterType}
            />
            <Select
              label="Display As"
              options={DISPLAY_AS_OPTIONS}
              value={displayAs}
              onChange={setDisplayAs}
            />
            <Input
              label="Label"
              value={filterLabel}
              onChange={(e) => setFilterLabel(e.target.value)}
              placeholder={filterType}
            />
          </>
        )}

        {/* Slicer Options */}
        {tile.type === 'slicer' && (
          <>
            <Select
              label="Slicer Type"
              options={SLICER_TYPE_OPTIONS}
              value={slicerType}
              onChange={setSlicerType}
            />
            {slicerType === 'numeric_range' && slicerColumnOptions.length > 0 && (
              <Select
                label="Column"
                options={slicerColumnOptions}
                value={slicerColumn || slicerColumnOptions[0].value}
                onChange={setSlicerColumn}
              />
            )}
            <Input
              label="Label"
              value={slicerLabel}
              onChange={(e) => setSlicerLabel(e.target.value)}
              placeholder={slicerType === 'date_range' ? 'Date Range' : 'Range'}
            />
          </>
        )}
      </div>
    </Modal>
  );
}
