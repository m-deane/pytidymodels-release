/**
 * ChartTypeSelector - Small toggle for switching between chart types.
 * Displays Lucide icons for each available chart type and highlights the active selection.
 */

import { LineChart, BarChart3, ScatterChart, AreaChart, BoxSelect, Activity, Waves, AlignVerticalSpaceAround, type LucideIcon } from 'lucide-react';

export type ChartType = 'line' | 'bar' | 'scatter' | 'area' | 'box' | 'violin' | 'density' | 'strip';

const CHART_TYPE_CONFIG: Record<ChartType, { icon: LucideIcon; label: string }> = {
  line: { icon: LineChart, label: 'Line' },
  bar: { icon: BarChart3, label: 'Bar' },
  scatter: { icon: ScatterChart, label: 'Scatter' },
  area: { icon: AreaChart, label: 'Area' },
  box: { icon: BoxSelect, label: 'Box Plot' },
  violin: { icon: Activity, label: 'Violin' },
  density: { icon: Waves, label: 'Density' },
  strip: { icon: AlignVerticalSpaceAround, label: 'Strip' },
};

export interface ChartTypeSelectorProps {
  /** Which chart types are available for selection */
  options: ChartType[];
  /** The currently selected chart type */
  selected: ChartType;
  /** Callback when the user selects a different chart type */
  onChange: (type: ChartType) => void;
  /** Optional additional CSS class */
  className?: string;
}

export function ChartTypeSelector({ options, selected, onChange, className = '' }: ChartTypeSelectorProps) {
  return (
    <div
      className={`inline-flex items-center rounded-md border border-[var(--border-secondary)] overflow-hidden ${className}`}
      role="radiogroup"
      aria-label="Chart type"
    >
      {options.map((type) => {
        const config = CHART_TYPE_CONFIG[type];
        const Icon = config.icon;
        const isActive = type === selected;

        return (
          <button
            key={type}
            role="radio"
            aria-checked={isActive}
            aria-label={config.label}
            title={config.label}
            onClick={() => onChange(type)}
            className={`p-1.5 transition-colors ${
              isActive
                ? 'bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)]'
                : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
            }`}
          >
            <Icon className="w-3.5 h-3.5" />
          </button>
        );
      })}
    </div>
  );
}
