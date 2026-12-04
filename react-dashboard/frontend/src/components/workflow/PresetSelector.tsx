/**
 * PresetSelector
 * Dense radio list for AutoML presets (institutional row grammar, F-28/F-31).
 *
 * Reuses the WizardModeSelector dense-row pattern: divide-y rows, hairline
 * borders, focus-ring-inset on --primary, theme tokens only (no icon-in-tile
 * card, no gradient/glow, no hardcoded hex). Each row shows
 *   name · n models · ~time · rationale
 * and the auto-recommended preset carries a "Recommended" tag.
 */

interface PresetSelectorProps {
  presets: PresetOption[];
  selected: string | null;
  onSelect: (preset: string) => void;
  loading?: boolean;
  /** Name of the auto-recommended preset (gets the "Recommended" tag). */
  recommended?: string | null;
  /** One-line plain-language rationale shown only on the recommended row. */
  recommendedRationale?: string | null;
}

export interface PresetOption {
  name: string;
  description: string;
  estimated_time: string;
  n_models: number;
  icon: string;
}

export function PresetSelector({
  presets,
  selected,
  onSelect,
  loading,
  recommended,
  recommendedRationale,
}: PresetSelectorProps) {
  return (
    <div
      role="radiogroup"
      aria-label="How thorough should the search be?"
      className="flex flex-col divide-y divide-[var(--border)] rounded-lg border border-[var(--border)] overflow-hidden"
    >
      {presets.map((preset) => {
        const isSelected = selected === preset.name;
        const isRecommended = recommended === preset.name;

        return (
          <button
            key={preset.name}
            type="button"
            role="radio"
            aria-checked={isSelected}
            onClick={() => onSelect(preset.name)}
            disabled={loading}
            className={`
              group flex items-start gap-3 px-4 py-3 text-left
              focus:outline-none focus:ring-2 focus:ring-inset focus:ring-[var(--primary)]
              transition-colors duration-[var(--motion-fast)]
              ${
                isSelected
                  ? 'bg-[var(--state-hover)] ring-1 ring-inset ring-[var(--primary)]'
                  : 'bg-[var(--surface)] hover:bg-[var(--state-hover)]'
              }
              ${loading ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'}
            `}
            aria-label={`${preset.name.replace('_', ' ')} preset: ${preset.description}`}
          >
            {/* Radio dot */}
            <span
              aria-hidden="true"
              className={`
                mt-1 w-3.5 h-3.5 rounded-full border flex-shrink-0
                flex items-center justify-center
                ${isSelected ? 'border-[var(--primary)]' : 'border-[var(--border-strong)]'}
              `}
            >
              {isSelected && (
                <span className="w-1.5 h-1.5 rounded-full bg-[var(--primary)]" />
              )}
            </span>

            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-sm font-semibold text-[var(--on-surface)] capitalize">
                  {preset.name.replace('_', ' ')}
                </span>
                <span className="text-xs text-[var(--on-surface-muted)] tabular-nums">
                  {preset.n_models} models
                </span>
                <span className="text-[var(--border-strong)]" aria-hidden="true">
                  ·
                </span>
                <span className="text-xs text-[var(--on-surface-muted)] tabular-nums">
                  ~{preset.estimated_time}
                </span>
                {isRecommended && (
                  <span className="inline-flex items-center px-1.5 py-0.5 rounded text-xs font-medium uppercase tracking-wide text-[var(--on-surface-muted)] border border-[var(--border)]">
                    Recommended
                  </span>
                )}
              </div>
              <p className="text-xs text-[var(--on-surface-muted)] leading-relaxed mt-0.5">
                {isRecommended && recommendedRationale
                  ? recommendedRationale
                  : preset.description}
              </p>
            </div>
          </button>
        );
      })}
    </div>
  );
}
