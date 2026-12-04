/**
 * ExportDialog Component
 * Pre-export dialog with chart selection, title, and data table toggle.
 */

import { useState, useCallback } from 'react';
import {
  Download,
  Loader2,
  CheckSquare,
  Square,
  BarChart3,
  LineChart,
  PieChart,
  Table2,
  TrendingUp,
  LayoutList,
} from 'lucide-react';
import { Modal } from '../ui/Modal';
import type { ExportChartType } from '../../types';

interface ChartOption {
  id: ExportChartType;
  label: string;
  description: string;
  icon: React.ReactNode;
}

const CHART_OPTIONS: ChartOption[] = [
  {
    id: 'forecast',
    label: 'Forecast vs Actuals',
    description: 'Time series predictions overlaid on actual values',
    icon: <LineChart className="w-4 h-4" />,
  },
  {
    id: 'residuals',
    label: 'Residual Diagnostics',
    description: 'Histogram, Q-Q plot, residuals vs fitted',
    icon: <BarChart3 className="w-4 h-4" />,
  },
  {
    id: 'comparison',
    label: 'Model Comparison',
    description: 'Bar chart comparing models across metrics',
    icon: <PieChart className="w-4 h-4" />,
  },
  {
    id: 'metrics_summary',
    label: 'Metrics Heatmap',
    description: 'Heatmap of all model metrics',
    icon: <LayoutList className="w-4 h-4" />,
  },
  {
    id: 'feature_importance',
    label: 'Feature Importance',
    description: 'Horizontal bar chart of coefficient magnitudes',
    icon: <TrendingUp className="w-4 h-4" />,
  },
  {
    id: 'coefficients_table',
    label: 'Coefficients Table',
    description: 'Full table of model coefficients and p-values',
    icon: <Table2 className="w-4 h-4" />,
  },
  {
    id: 'metrics_table',
    label: 'Metrics Summary Table',
    description: 'Tabular summary of performance metrics',
    icon: <Table2 className="w-4 h-4" />,
  },
];

export interface ExportDialogProps {
  isOpen: boolean;
  onClose: () => void;
  onExport: (options: {
    title: string;
    charts: ExportChartType[];
    includeData: boolean;
  }) => Promise<void>;
  defaultTitle?: string;
}

export function ExportDialog({
  isOpen,
  onClose,
  onExport,
  defaultTitle = 'Dashboard Snapshot',
}: ExportDialogProps) {
  const [title, setTitle] = useState(defaultTitle);
  const [selectedCharts, setSelectedCharts] = useState<Set<ExportChartType>>(
    new Set(CHART_OPTIONS.map((o) => o.id))
  );
  const [includeData, setIncludeData] = useState(false);
  const [exporting, setExporting] = useState(false);

  const allSelected = selectedCharts.size === CHART_OPTIONS.length;
  const noneSelected = selectedCharts.size === 0;

  const toggleChart = useCallback((id: ExportChartType) => {
    setSelectedCharts((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  }, []);

  const toggleAll = useCallback(() => {
    if (allSelected) {
      setSelectedCharts(new Set());
    } else {
      setSelectedCharts(new Set(CHART_OPTIONS.map((o) => o.id)));
    }
  }, [allSelected]);

  const handleExport = useCallback(async () => {
    setExporting(true);
    try {
      await onExport({
        title,
        charts: Array.from(selectedCharts),
        includeData,
      });
      onClose();
    } catch {
      // Error handling done by parent
    } finally {
      setExporting(false);
    }
  }, [title, selectedCharts, includeData, onExport, onClose]);

  const footer = (
    <>
      <button
        onClick={onClose}
        disabled={exporting}
        className="px-4 py-2 text-sm font-medium rounded-lg
          text-[var(--text-secondary)] bg-[var(--bg-tertiary)]
          hover:bg-[var(--bg-hover)] transition-colors
          disabled:opacity-50"
      >
        Cancel
      </button>
      <button
        onClick={handleExport}
        disabled={exporting || noneSelected}
        className="flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-lg
          bg-[var(--primary)] text-[var(--on-primary)] hover:bg-[var(--primary-hover)]
          disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
      >
        {exporting ? (
          <Loader2 className="w-4 h-4 animate-spin" />
        ) : (
          <Download className="w-4 h-4" />
        )}
        {exporting ? 'Exporting...' : 'Export HTML'}
      </button>
    </>
  );

  return (
    <Modal
      isOpen={isOpen}
      onClose={onClose}
      title="Export Dashboard"
      size="md"
      footer={footer}
    >
      <div className="space-y-5">
        {/* Title input */}
        <div>
          <label className="block text-sm font-medium text-[var(--text-secondary)] mb-1.5">
            Report Title
          </label>
          <input
            type="text"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            className="w-full px-3 py-2 text-sm rounded-lg
              bg-[var(--bg-primary)] border border-[var(--border-primary)]
              text-[var(--text-primary)] placeholder-[var(--text-muted)]
              focus:outline-none focus:ring-2 focus:ring-[color-mix(in_srgb,var(--accent-text)_40%,transparent)] focus:border-[color-mix(in_srgb,var(--accent-text)_60%,transparent)]
              transition-colors"
            placeholder="Dashboard Snapshot"
          />
        </div>

        {/* Chart selection */}
        <div>
          <div className="flex items-center justify-between mb-2">
            <label className="text-sm font-medium text-[var(--text-secondary)]">
              Include Charts
            </label>
            <button
              onClick={toggleAll}
              className="flex items-center gap-1.5 text-xs font-medium
                text-[var(--accent-text)] hover:text-[var(--primary-hover)] transition-colors"
            >
              {allSelected ? (
                <CheckSquare className="w-3.5 h-3.5" />
              ) : (
                <Square className="w-3.5 h-3.5" />
              )}
              {allSelected ? 'Deselect All' : 'Select All'}
            </button>
          </div>

          <div className="space-y-1">
            {CHART_OPTIONS.map((option) => {
              const isSelected = selectedCharts.has(option.id);
              return (
                <button
                  key={option.id}
                  onClick={() => toggleChart(option.id)}
                  className={`w-full flex items-center gap-3 px-3 py-2 rounded-lg text-left
                    transition-colors text-sm
                    ${
                      isSelected
                        ? 'bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] border border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]'
                        : 'bg-[var(--bg-primary)] border border-transparent hover:border-[var(--border-primary)]'
                    }`}
                >
                  <span
                    className={
                      isSelected ? 'text-[var(--accent-text)]' : 'text-[var(--text-muted)]'
                    }
                  >
                    {isSelected ? (
                      <CheckSquare className="w-4 h-4" />
                    ) : (
                      <Square className="w-4 h-4" />
                    )}
                  </span>
                  <span
                    className={
                      isSelected ? 'text-[var(--accent-text)]' : 'text-[var(--text-muted)]'
                    }
                  >
                    {option.icon}
                  </span>
                  <div className="flex-1 min-w-0">
                    <div
                      className={`font-medium ${
                        isSelected
                          ? 'text-[var(--text-primary)]'
                          : 'text-[var(--text-secondary)]'
                      }`}
                    >
                      {option.label}
                    </div>
                    <div className="text-xs text-[var(--text-muted)] truncate">
                      {option.description}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Include data toggle */}
        <div className="flex items-center justify-between py-2">
          <div>
            <div className="text-sm font-medium text-[var(--text-secondary)]">
              Include Data Tables
            </div>
            <div className="text-xs text-[var(--text-muted)]">
              Append raw prediction data to the export
            </div>
          </div>
          <button
            onClick={() => setIncludeData(!includeData)}
            className={`relative inline-flex h-6 w-11 items-center rounded-full
              transition-colors
              ${includeData ? 'bg-[var(--primary)]' : 'bg-[var(--bg-tertiary)]'}`}
          >
            <span
              className={`inline-block h-4 w-4 transform rounded-full bg-white
                transition-transform
                ${includeData ? 'translate-x-6' : 'translate-x-1'}`}
            />
          </button>
        </div>

        {/* Summary */}
        <div className="text-xs text-[var(--text-muted)] pt-1 border-t border-[var(--border-primary)]">
          {selectedCharts.size} chart{selectedCharts.size !== 1 ? 's' : ''} selected
          {includeData ? ' + data tables' : ''}
          {' '} | Format: HTML (self-contained)
        </div>
      </div>
    </Modal>
  );
}
