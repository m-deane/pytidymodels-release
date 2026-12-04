/**
 * FeatureSlider Component
 * Slider with a number box for numeric features, dropdown for categorical
 * features. The box takes an exact value; the slider moves freely between the
 * training minimum and maximum. Shows the default indicator and a per-feature
 * reset.
 */

import { useCallback, useMemo, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import type { FeatureInfo } from '../../../api/whatif';
import { isOutsideTrainingRange, numberBoxText, parseTypedNumber } from './whatIfHelpers';

export interface FeatureSliderProps {
  feature: FeatureInfo;
  value: unknown;
  defaultValue: unknown;
  isChanged: boolean;
  isLoading?: boolean;
  onChange: (name: string, value: unknown) => void;
  onReset: (name: string) => void;
}

const WHATIF_SLIDER_CSS = `
.whatif-slider-wrap { display: flex; align-items: center; }
.whatif-slider-input {
  -webkit-appearance: none;
  appearance: none;
  background: transparent;
  height: 18px;
  margin: 0;
}
.whatif-slider-input::-webkit-slider-runnable-track {
  height: 6px;
  border-radius: 3px;
  background: linear-gradient(to right, var(--accent-text) 0%, var(--accent-text) var(--whatif-fill, 0%), var(--border-secondary) var(--whatif-fill, 0%), var(--border-secondary) 100%);
}
.whatif-slider-input::-moz-range-track {
  height: 6px;
  border-radius: 3px;
  background: linear-gradient(to right, var(--accent-text) 0%, var(--accent-text) var(--whatif-fill, 0%), var(--border-secondary) var(--whatif-fill, 0%), var(--border-secondary) 100%);
}
.whatif-slider-input::-webkit-slider-thumb { margin-top: -6px; }
@media (pointer: coarse) {
  .whatif-slider-wrap { min-height: 44px; }
  .whatif-slider-input { height: 44px; }
  .whatif-slider-input::-webkit-slider-thumb {
    box-sizing: border-box;
    width: 28px;
    height: 28px;
    margin-top: -11px;
    box-shadow: 0 0 0 8px color-mix(in srgb, var(--primary) 12%, transparent), 0 1px 3px rgba(0, 0, 0, 0.3);
  }
  .whatif-slider-input::-moz-range-thumb {
    box-sizing: border-box;
    width: 28px;
    height: 28px;
    box-shadow: 0 0 0 8px color-mix(in srgb, var(--primary) 12%, transparent), 0 1px 3px rgba(0, 0, 0, 0.3);
  }
}
`;

export function FeatureSlider({
  feature,
  value,
  defaultValue,
  isChanged,
  isLoading = false,
  onChange,
  onReset,
}: FeatureSliderProps) {
  const handleNumericChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      onChange(feature.name, parseFloat(e.target.value));
    },
    [feature.name, onChange]
  );

  const handleCategoricalChange = useCallback(
    (e: React.ChangeEvent<HTMLSelectElement>) => {
      onChange(feature.name, e.target.value);
    },
    [feature.name, onChange]
  );

  const handleReset = useCallback(() => {
    onReset(feature.name);
  }, [feature.name, onReset]);

  const numValue = typeof value === 'number' ? value : 0;
  const min = feature.min ?? 0;
  const max = feature.max ?? 1;
  // What is being typed in the number box, kept as text while the box has
  // focus so a half-typed entry ("8", "-", "80.") is not rewritten under the
  // analyst. Null when the box simply mirrors the value.
  const [draft, setDraft] = useState<string | null>(null);
  const handleBoxChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      setDraft(e.target.value);
      const typed = parseTypedNumber(e.target.value);
      if (typed !== null) onChange(feature.name, typed);
    },
    [feature.name, onChange]
  );
  const outsideRange = isOutsideTrainingRange(numValue, min, max);
  const fillPct = useMemo(() => {
    if (max === min) return 50;
    return Math.max(0, Math.min(100, ((numValue - min) / (max - min)) * 100));
  }, [numValue, min, max]);

  if (feature.type === 'categorical') {
    return (
      <div className={`flex items-center gap-3 py-2 px-3 rounded-lg bg-[var(--bg-tertiary)] group transition-colors ${isChanged ? 'ring-1 ring-[color-mix(in_srgb,var(--accent-text)_20%,transparent)]' : ''}`}>
        <div className="flex-1 min-w-0">
          <div className="flex items-center justify-between mb-1">
            <label className="text-xs font-medium text-[var(--text-secondary)] truncate" title={feature.name}>
              {feature.name}
            </label>
            {isChanged && (
              <button
                onClick={handleReset}
                className="shell-hit inline-flex items-center justify-center opacity-0 transition-opacity p-0.5 rounded hover:bg-[var(--bg-hover)] group-hover:opacity-100 [@media(pointer:coarse)]:opacity-100"
                title="Reset to default"
                aria-label={`Reset ${feature.name} to default`}
              >
                <RotateCcw className="w-3 h-3 text-[var(--text-muted)]" />
              </button>
            )}
          </div>
          <select
            value={String(value ?? '')}
            onChange={handleCategoricalChange}
            className="form-control form-hit w-full px-2 py-1 text-xs rounded border border-[var(--border-secondary)] bg-[var(--bg-secondary)] text-[var(--text-primary)] focus:outline-none focus:ring-1 focus:ring-[var(--accent-text)]"
            aria-label={feature.name}
          >
            {feature.categories?.map((cat) => (
              <option key={cat} value={cat}>
                {cat}
              </option>
            ))}
          </select>
          {isChanged && (
            <span className="text-xs text-[var(--text-muted)] mt-0.5 block">
              Default: {String(defaultValue)}
            </span>
          )}
        </div>
      </div>
    );
  }

  // No real training statistics for this feature (e.g. an imported/hydrated
  // result with no retained training data). HONESTY HOLD: do NOT fabricate
  // [0, 1] slider bounds — render a free-text numeric input so the analyst
  // types a value directly instead of dragging a slider with bogus limits.
  if (feature.available === false) {
    return (
      <div className={`flex items-center gap-3 py-2 px-3 rounded-lg bg-[var(--bg-tertiary)] group transition-colors ${isChanged ? 'ring-1 ring-[color-mix(in_srgb,var(--accent-text)_20%,transparent)]' : ''}`}>
        <div className={`flex-1 min-w-0 ${isLoading ? 'opacity-60' : ''}`}>
          <div className="flex items-center justify-between mb-1">
            <label
              className="text-xs font-medium text-[var(--text-secondary)] truncate"
              title={feature.name}
              htmlFor={`whatif-input-${feature.name}`}
            >
              {feature.name}
            </label>
            {isChanged && (
              <button
                onClick={handleReset}
                className="shell-hit inline-flex items-center justify-center opacity-0 transition-opacity p-0.5 rounded hover:bg-[var(--bg-hover)] group-hover:opacity-100 [@media(pointer:coarse)]:opacity-100"
                title="Reset to default"
                aria-label={`Reset ${feature.name} to default`}
              >
                <RotateCcw className="w-3 h-3 text-[var(--text-muted)]" />
              </button>
            )}
          </div>
          <input
            id={`whatif-input-${feature.name}`}
            type="number"
            value={typeof value === 'number' ? value : ''}
            onChange={handleNumericChange}
            placeholder="Enter a value"
            className="form-control form-hit w-full px-2 py-1 text-xs font-mono tabular-nums rounded border border-[var(--border-secondary)] bg-[var(--bg-secondary)] text-[var(--text-primary)] focus:outline-none focus:ring-1 focus:ring-[var(--accent-text)]"
            aria-label={feature.name}
          />
          <span className="text-xs text-[var(--text-muted)] mt-0.5 block">
            No training-data range available — enter a value directly.
          </span>
        </div>
      </div>
    );
  }

  return (
    <div className={`flex items-center gap-3 py-2 px-3 rounded-lg bg-[var(--bg-tertiary)] group transition-colors ${isChanged ? 'ring-1 ring-[color-mix(in_srgb,var(--accent-text)_20%,transparent)]' : ''}`}>
      <div className={`flex-1 min-w-0 ${isLoading ? 'opacity-60' : ''}`}>
        <div className="flex items-center justify-between gap-2 mb-1">
          <label className="min-w-0 text-xs font-medium text-[var(--text-secondary)] truncate" title={feature.name}>
            {feature.name}
          </label>
          <div className="flex shrink-0 items-center gap-2">
            <input
              type="number"
              step="any"
              inputMode="decimal"
              value={draft ?? numberBoxText(numValue)}
              onChange={handleBoxChange}
              onBlur={() => setDraft(null)}
              aria-label={`${feature.name} value`}
              className={`form-control form-hit w-24 px-1.5 py-0.5 text-xs text-right font-mono tabular-nums rounded border border-[var(--border-secondary)] bg-[var(--bg-secondary)] focus:outline-none focus:ring-1 focus:ring-[var(--accent-text)] ${isChanged ? 'text-[var(--accent-text)]' : 'text-[var(--text-primary)]'}`}
            />
            {isChanged && (
              <button
                onClick={handleReset}
                className="shell-hit opacity-0 transition-opacity p-0.5 rounded hover:bg-[var(--bg-hover)] group-hover:opacity-100 [@media(pointer:coarse)]:opacity-100"
                title="Reset to default"
                aria-label={`Reset ${feature.name} to default`}
              >
                <RotateCcw className="w-3 h-3 text-[var(--text-muted)]" />
              </button>
            )}
          </div>
        </div>
        <div className="whatif-slider-wrap relative">
          {/* H-P0-15: the 6px track is painted on the runnable-track (not the input), so
              the 44px hit box on touch no longer paints a 44px bar. */}
          <style>{WHATIF_SLIDER_CSS}</style>
          <input
            type="range"
            min={min}
            max={max}
            /* "any": the slider holds the exact value (a default off a fixed
               grid was drawn at the nearest stop and could not be returned to). */
            step="any"
            value={numValue}
            onChange={handleNumericChange}
            className="whatif-slider whatif-slider-input w-full cursor-pointer"
            style={{ ['--whatif-fill' as string]: `${fillPct}%` }}
            aria-label={feature.name}
            aria-valuemin={min}
            aria-valuemax={max}
            aria-valuenow={numValue}
          />
          {/* Default value indicator */}
          {isChanged && typeof defaultValue === 'number' && (
            <div
              className="absolute top-1/2 -translate-y-1/2 w-0.5 h-3 bg-[color-mix(in_srgb,var(--warning)_80%,transparent)] rounded-full pointer-events-none"
              style={{
                left: `${((defaultValue - min) / (max - min)) * 100}%`,
              }}
              title={`Default: ${defaultValue.toFixed(2)}`}
            />
          )}
        </div>
        <div className="flex justify-between mt-0.5">
          <span className="text-xs text-[var(--text-muted)]">{min.toFixed(1)}</span>
          <span className="text-xs text-[var(--text-muted)]">{max.toFixed(1)}</span>
        </div>
        {outsideRange && (
          <span className="text-xs text-[var(--warning-text)] mt-0.5 block">
            Outside the range the model was trained on ({numberBoxText(min)} to {numberBoxText(max)}).
          </span>
        )}
      </div>
    </div>
  );
}
