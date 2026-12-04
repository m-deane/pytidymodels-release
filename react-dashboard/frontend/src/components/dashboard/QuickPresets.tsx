/**
 * Quick Presets Component
 * Provides preset filter configurations for common analysis scenarios
 */

import { useState, useRef, useEffect } from 'react';
import { clsx } from 'clsx';
import { Zap, ChevronDown, Check } from 'lucide-react';
import type { RankedModel } from '../../types/modelResults';

export interface PresetConfig {
  id: string;
  label: string;
  description: string;
  apply: (models: RankedModel[]) => string[];
}

const PRESETS: PresetConfig[] = [
  {
    id: 'top5_smape',
    label: 'Top 5 SMAPE',
    description: 'Top 5 models by lowest SMAPE',
    apply: (models) =>
      [...models]
        .sort((a, b) => (a.test_smape ?? Infinity) - (b.test_smape ?? Infinity))
        .slice(0, 5)
        .map((m) => m.model_id),
  },
  {
    id: 'top5_rsq',
    label: 'Top 5 R-squared',
    description: 'Top 5 models by highest R-squared',
    apply: (models) =>
      [...models]
        .sort((a, b) => (b.test_rsq ?? -Infinity) - (a.test_rsq ?? -Infinity))
        .slice(0, 5)
        .map((m) => m.model_id),
  },
  {
    id: 'top10_smape',
    label: 'Top 10 SMAPE',
    description: 'Top 10 models by lowest SMAPE',
    apply: (models) =>
      [...models]
        .sort((a, b) => (a.test_smape ?? Infinity) - (b.test_smape ?? Infinity))
        .slice(0, 10)
        .map((m) => m.model_id),
  },
  {
    id: 'best_dw',
    label: 'Best Durbin-Watson',
    description: 'Models with D-W closest to 2.0',
    apply: (models) =>
      [...models]
        .filter((m) => m.durbin_watson !== undefined)
        .sort((a, b) => Math.abs((a.durbin_watson ?? 2) - 2) - Math.abs((b.durbin_watson ?? 2) - 2))
        .slice(0, 5)
        .map((m) => m.model_id),
  },
  {
    id: 'low_pvalue',
    label: 'Low P-Value',
    description: 'Models where max p-value < 0.05',
    apply: (models) =>
      models
        .filter((m) => m.max_p_value !== undefined && m.max_p_value < 0.05)
        .map((m) => m.model_id),
  },
  {
    id: 'all',
    label: 'All Models',
    description: 'Show all available models',
    apply: (models) => models.map((m) => m.model_id),
  },
];

interface QuickPresetsProps {
  models: RankedModel[];
  onApplyPreset: (modelIds: string[] | null) => void;
  className?: string;
}

export function QuickPresets({ models, onApplyPreset, className }: QuickPresetsProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [activePreset, setActivePreset] = useState<string | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  // Close on outside click
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(event.target as Node)) {
        setIsOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const handleSelectPreset = (preset: PresetConfig) => {
    setActivePreset(preset.id);
    setIsOpen(false);

    if (preset.id === 'all') {
      onApplyPreset(null); // null means no filtering
    } else {
      const filteredIds = preset.apply(models);
      onApplyPreset(filteredIds);
    }
  };

  return (
    <div ref={containerRef} className={clsx('relative', className)}>
      <button
        type="button"
        onClick={() => setIsOpen(!isOpen)}
        className={clsx(
          'inline-flex items-center gap-2 rounded-md border px-3 py-1.5 text-sm',
          'bg-[var(--bg-tertiary)] text-[var(--text-primary)]',
          'border-[var(--border-primary)]',
          'hover:bg-[var(--bg-hover)] transition-colors',
          'focus:outline-none focus:ring-2 focus:ring-[var(--accent-text)]',
          isOpen && 'ring-2 ring-[var(--accent-text)]'
        )}
        aria-haspopup="listbox"
        aria-expanded={isOpen}
      >
        <Zap className="w-4 h-4 text-[var(--warning)]" />
        <span>{activePreset ? PRESETS.find((p) => p.id === activePreset)?.label : 'Quick Presets'}</span>
        <ChevronDown className={clsx('w-4 h-4 text-[var(--text-muted)] transition-transform', isOpen && 'rotate-180')} />
      </button>

      {isOpen && (
        <div
          role="listbox"
          className={clsx(
            'absolute z-[var(--z-dropdown)] w-64 mt-1 rounded-md border shadow-lg',
            'bg-[var(--bg-secondary)] border-[var(--border-primary)]',
            'max-h-80 overflow-auto'
          )}
        >
          {PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              role="option"
              aria-selected={activePreset === preset.id}
              onClick={() => handleSelectPreset(preset)}
              className={clsx(
                'w-full flex items-start gap-3 px-3 py-2.5 text-left text-sm transition-colors',
                activePreset === preset.id
                  ? 'bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] text-[var(--accent-text)]'
                  : 'text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)]'
              )}
            >
              <div className="flex-shrink-0 mt-0.5">
                {activePreset === preset.id ? (
                  <Check className="w-4 h-4 text-[var(--accent-text)]" />
                ) : (
                  <div className="w-4 h-4" />
                )}
              </div>
              <div>
                <div className="font-medium">{preset.label}</div>
                <div className="text-xs text-[var(--text-muted)]">{preset.description}</div>
              </div>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
