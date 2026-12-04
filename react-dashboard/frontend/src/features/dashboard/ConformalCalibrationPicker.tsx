/**
 * Conformal Calibration Picker (Enh 4)
 * -------------------------------------
 * Exposed inside the conformal-comparison panel so reviewers can slice the
 * calibration set without leaving the dashboard. Emits the request payload
 * back to the parent via onCompare — the parent owns the mutation.
 */
import { useState } from 'react';
import type { CompareConformalRequest } from '../../types';
import {
  buildComparePayload,
  type CalibrationStrategy,
} from './conformalCalibrationPayload';

export interface ConformalCalibrationPickerProps {
  workflowId: string;
  alpha?: number;
  methods?: string[];
  modelId?: string;
  group?: string;
  onCompare: (payload: CompareConformalRequest) => void;
  /** Optional warnings bubbled up from the last compare call. */
  warnings?: string[];
  /** Optional busy flag so the button can disable while the mutation runs. */
  loading?: boolean;
}

const STRATEGIES: { value: CalibrationStrategy; label: string; help: string }[] = [
  {
    value: 'last_20',
    label: 'Use last 20%',
    help: 'Time-aware default — final 20% of rows calibrate the intervals.',
  },
  {
    value: 'first_20',
    label: 'Use first 20%',
    help: 'Use the first 20% of rows (helpful when the tail is dirty).',
  },
  {
    value: 'custom',
    label: 'Custom split',
    help: 'Specify calibration_start / calibration_end as fractions (0-1).',
  },
];

export function ConformalCalibrationPicker(props: ConformalCalibrationPickerProps) {
  const {
    workflowId,
    alpha = 0.05,
    methods = ['split', 'cv+', 'jackknife+'],
    modelId,
    group,
    onCompare,
    warnings = [],
    loading = false,
  } = props;

  const [strategy, setStrategy] = useState<CalibrationStrategy>('last_20');
  const [customStart, setCustomStart] = useState<number>(0.8);
  const [customEnd, setCustomEnd] = useState<number>(1.0);

  const handleSubmit = () => {
    const payload = buildComparePayload({
      workflowId,
      alpha,
      methods,
      modelId,
      group,
      strategy,
      customStart: strategy === 'custom' ? customStart : undefined,
      customEnd: strategy === 'custom' ? customEnd : undefined,
    });
    onCompare(payload);
  };

  return (
    <div
      data-testid="conformal-calibration-picker"
      className="space-y-3 p-3 rounded-lg bg-[var(--bg-tertiary)] border border-[var(--border-secondary)]"
    >
      <div>
        <label htmlFor="conformal-calibration-strategy" className="block text-xs text-[var(--text-muted)] mb-1">
          Calibration slice
        </label>
        <select
          id="conformal-calibration-strategy"
          aria-label="Calibration slice strategy"
          className="w-full rounded bg-[var(--bg-secondary)] text-[var(--text-primary)] px-2 py-1 text-sm border border-[var(--border-secondary)] focus:outline-none focus:ring-2 focus:ring-[var(--accent-text)]"
          value={strategy}
          onChange={(e) => setStrategy(e.target.value as CalibrationStrategy)}
        >
          {STRATEGIES.map((s) => (
            <option key={s.value} value={s.value}>
              {s.label}
            </option>
          ))}
        </select>
        <p className="text-xs text-[var(--text-muted)] mt-1">
          {STRATEGIES.find((s) => s.value === strategy)?.help}
        </p>
      </div>

      {strategy === 'custom' && (
        <div className="grid grid-cols-2 gap-2">
          <label className="text-xs text-[var(--text-muted)]">
            Start (0-1)
            <input
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={customStart}
              onChange={(e) => setCustomStart(parseFloat(e.target.value) || 0)}
              aria-label="Custom calibration start fraction"
              className="block w-full mt-1 rounded bg-[var(--bg-secondary)] text-[var(--text-primary)] px-2 py-1 text-sm border border-[var(--border-secondary)] focus:outline-none focus:ring-2 focus:ring-[var(--accent-text)]"
            />
          </label>
          <label className="text-xs text-[var(--text-muted)]">
            End (0-1)
            <input
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={customEnd}
              onChange={(e) => setCustomEnd(parseFloat(e.target.value) || 1)}
              aria-label="Custom calibration end fraction"
              className="block w-full mt-1 rounded bg-[var(--bg-secondary)] text-[var(--text-primary)] px-2 py-1 text-sm border border-[var(--border-secondary)] focus:outline-none focus:ring-2 focus:ring-[var(--accent-text)]"
            />
          </label>
        </div>
      )}

      <button
        type="button"
        onClick={handleSubmit}
        disabled={loading}
        className="w-full px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)] text-sm font-medium hover:bg-[color-mix(in_srgb,var(--accent-text)_30%,transparent)] disabled:opacity-50 disabled:cursor-not-allowed focus:outline-none focus:ring-2 focus:ring-[var(--accent-text)]"
        aria-label="Run conformal comparison with selected calibration slice"
      >
        {loading ? 'Running…' : 'Run conformal comparison'}
      </button>

      {warnings.length > 0 && (
        <div
          role="status"
          aria-live="polite"
          className="p-2 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)] text-xs text-[var(--warning-text)]"
        >
          <p className="font-medium mb-1">Calibration warnings</p>
          <ul className="list-disc pl-5 space-y-0.5">
            {warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export default ConformalCalibrationPicker;
