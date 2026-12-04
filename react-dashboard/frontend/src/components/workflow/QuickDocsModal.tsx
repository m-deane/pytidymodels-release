/**
 * Quick Docs Modal
 *
 * Renders structured reference documentation for a model or recipe step.
 * Triggered by the BookOpen icon in ModelManager and RecipeManager.
 *
 * Exports:
 *   QuickDocsModal       — Full modal with tabular docs
 *   DocsTriggerButton    — BookOpen icon button that opens the modal
 */

import { clsx } from 'clsx';
import { BookOpen } from 'lucide-react';
import { Modal } from '../ui/Modal';
import { Badge } from '../ui/Badge';
import { getModelDefinition } from '../../data/modelDefinitions';
import { getStepDefinition } from '../../data/recipeSteps';

// ============================================
// Public interfaces
// ============================================

export interface QuickDocsModalProps {
  type: 'model' | 'step';
  /** Model type string (e.g. 'linear_reg') or step type string (e.g. 'step_lag') */
  itemType: string;
  isOpen: boolean;
  onClose: () => void;
}

export interface DocsTriggerButtonProps {
  type: 'model' | 'step';
  itemType: string;
  itemName: string;
  onOpen: (type: 'model' | 'step', itemType: string) => void;
  className?: string;
}

// ============================================
// Internal helpers
// ============================================

function formatDefault(val: unknown): string {
  if (val === undefined || val === null) return '—';
  if (typeof val === 'boolean') return val ? 'true' : 'false';
  if (typeof val === 'string') return `"${val}"`;
  return String(val);
}

const MODE_BADGE: Record<string, { variant: 'info' | 'secondary' | 'outline'; label: string }> = {
  regression: { variant: 'info', label: 'Regression' },
  classification: { variant: 'secondary', label: 'Classification' },
  both: { variant: 'outline', label: 'Regression + Classification' },
};

const TH = [
  'px-3 py-2 text-left text-xs font-semibold uppercase tracking-wider',
  'text-[var(--text-muted)] bg-[var(--bg-tertiary)]',
  'border-b border-[var(--border-primary)]',
].join(' ');

const TD = 'px-3 py-2 text-xs text-[var(--text-secondary)] align-top';

// QW2: a one-line "When to use" tip derived from the step's category. The
// catalog (recipeSteps.ts) carries a one-line `description` for every step but
// no separate when/why field; these category-level cues add the missing
// when-to-use layer verbatim from the catalog's own category descriptions
// without inventing new per-step content.
const STEP_WHEN_BY_CATEGORY: Record<string, string> = {
  Imputation: 'Use when your data has missing values that a model cannot accept.',
  Normalization: 'Use when scale-sensitive models (linear, SVM, KNN, neural nets) need numeric predictors on a common scale.',
  Encoding: 'Use when categorical columns must become numeric before modelling.',
  'Feature Engineering': 'Use to derive new predictors from existing columns.',
  'Dimension Reduction': 'Use when you have many correlated predictors and want a compact representation.',
  'Time Series': 'Use to build time-based features (lags, rolling stats, calendar terms) for forecasting.',
  'Feature Selection': 'Use to keep only the most informative predictors and drop the rest.',
  'Causal Selection': 'Use to select predictors via causal-discovery rather than correlation alone.',
  Financial: 'Use to compute common financial / technical indicators from price-like series.',
  'Outlier Handling': 'Use when extreme values would distort fitting or scaling.',
  'Row Operations': 'Use to filter, drop, or sample rows before modelling.',
};

function deriveWhenToUse(category: string): string | undefined {
  return STEP_WHEN_BY_CATEGORY[category];
}

// ============================================
// ModelDocs
// ============================================

function ModelDocs({ itemType }: { itemType: string }) {
  const def = getModelDefinition(itemType);

  if (!def) {
    return (
      <div className="py-10 text-center text-sm text-[var(--text-muted)]">
        No documentation found for model{' '}
        <code className="font-mono bg-[var(--bg-tertiary)] px-1 rounded">{itemType}</code>.
      </div>
    );
  }

  const modeInfo = MODE_BADGE[def.mode] ?? MODE_BADGE.both;

  return (
    <div className="space-y-6">
      {/* Badges */}
      <div className="flex items-center flex-wrap gap-2">
        <Badge variant="info" size="sm">{def.category}</Badge>
        <Badge variant={modeInfo.variant} size="sm">{modeInfo.label}</Badge>
        {def.deprecated && <Badge variant="warning" size="sm">Deprecated</Badge>}
      </div>

      {/* Description */}
      <p className="text-sm text-[var(--text-secondary)] leading-relaxed">{def.description}</p>

      {def.deprecationMessage && (
        <p className="text-xs text-[var(--warning-text)] bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)] rounded-md px-3 py-2">
          {def.deprecationMessage}
        </p>
      )}

      {/* Engines */}
      <section aria-label="Available engines">
        <h4 className="text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider mb-2">
          Engines ({def.engines.length})
        </h4>
        <div className="overflow-x-auto rounded-md border border-[var(--border-primary)]">
          <table className="w-full border-collapse">
            <thead>
              <tr>
                <th className={TH}>Engine</th>
                <th className={TH}>Package</th>
                <th className={TH}>Label</th>
                <th className={TH}></th>
              </tr>
            </thead>
            <tbody>
              {def.engines.map((engine, i) => (
                <tr
                  key={engine.name}
                  className={clsx(
                    i % 2 === 0 ? 'bg-[var(--bg-secondary)]' : 'bg-[var(--bg-tertiary)]',
                    'border-b border-[var(--border-secondary)] last:border-0'
                  )}
                >
                  <td className={clsx(TD, 'font-mono text-[var(--text-primary)] font-medium')}>
                    {engine.name}
                  </td>
                  <td className={TD}>{engine.package}</td>
                  <td className={TD}>{engine.label}</td>
                  <td className={TD}>
                    {engine.name === def.defaultEngine && (
                      <Badge variant="success" size="sm">default</Badge>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Parameters */}
      <section aria-label="Model parameters">
        <h4 className="text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider mb-2">
          Parameters ({def.params.length})
        </h4>
        {def.params.length === 0 ? (
          <p className="text-xs text-[var(--text-muted)] italic">No configurable parameters.</p>
        ) : (
          <div className="overflow-x-auto rounded-md border border-[var(--border-primary)]">
            <table className="w-full border-collapse">
              <thead>
                <tr>
                  <th className={TH}>Parameter</th>
                  <th className={TH}>Type</th>
                  <th className={TH}>Default</th>
                  <th className={TH}>Tuning Range</th>
                  <th className={TH}>Description</th>
                </tr>
              </thead>
              <tbody>
                {def.params.map((param, i) => (
                  <tr
                    key={param.name}
                    className={clsx(
                      i % 2 === 0 ? 'bg-[var(--bg-secondary)]' : 'bg-[var(--bg-tertiary)]',
                      'border-b border-[var(--border-secondary)] last:border-0'
                    )}
                  >
                    <td className={clsx(TD, 'font-mono text-[var(--text-primary)]')}>
                      <div className="flex items-center gap-1.5 flex-wrap">
                        {param.name}
                        {param.tunable && (
                          <Badge variant="success" size="sm">tunable</Badge>
                        )}
                      </div>
                    </td>
                    <td className={TD}>{param.type}</td>
                    <td className={clsx(TD, 'font-mono')}>{formatDefault(param.default)}</td>
                    <td className={TD}>
                      {param.tunable && param.tuneRange ? (
                        <span className="font-mono text-[var(--accent-text)] text-xs">
                          [{param.tuneRange[0]}, {param.tuneRange[1]}]
                          {param.tuneScale === 'log' && (
                            <span className="ml-1 text-xs text-[var(--text-muted)]">(log)</span>
                          )}
                        </span>
                      ) : (
                        <span className="text-[var(--text-muted)]">—</span>
                      )}
                    </td>
                    <td className={TD}>
                      {param.description ? (
                        param.description
                      ) : (
                        <span className="text-[var(--text-muted)]">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

// ============================================
// StepDocs
// ============================================

function StepDocs({ itemType }: { itemType: string }) {
  const def = getStepDefinition(itemType);

  if (!def) {
    return (
      <div className="py-10 text-center text-sm text-[var(--text-muted)]">
        No documentation found for step{' '}
        <code className="font-mono bg-[var(--bg-tertiary)] px-1 rounded">{itemType}</code>.
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Badges */}
      <div className="flex items-center flex-wrap gap-2">
        <Badge variant="info" size="sm">{def.category}</Badge>
        {def.supervised && <Badge variant="warning" size="sm">Supervised</Badge>}
        {def.disabled && <Badge variant="error" size="sm">Not available</Badge>}
      </div>

      {/* Description */}
      <p className="text-sm text-[var(--text-secondary)] leading-relaxed">{def.description}</p>

      {/* QW2: When to use — a one-line guidance cue derived from the step
          category, surfacing the missing when/why layer without new content. */}
      {(() => {
        const when = deriveWhenToUse(def.category);
        if (!when) return null;
        return (
          <div
            className="rounded-md border border-[var(--border-secondary)] bg-[var(--bg-tertiary)] px-3 py-2"
            data-testid="step-when-to-use"
          >
            <p className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-1">
              When to use
            </p>
            <p className="text-xs text-[var(--text-secondary)] leading-relaxed">{when}</p>
          </div>
        );
      })()}

      {/* Parameters */}
      <section aria-label="Step parameters">
        <h4 className="text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider mb-2">
          Parameters ({def.params.length})
        </h4>
        {def.params.length === 0 ? (
          <p className="text-xs text-[var(--text-muted)] italic">No configurable parameters.</p>
        ) : (
          <div className="overflow-x-auto rounded-md border border-[var(--border-primary)]">
            <table className="w-full border-collapse">
              <thead>
                <tr>
                  <th className={TH}>Parameter</th>
                  <th className={TH}>Type</th>
                  <th className={TH}>Default</th>
                  <th className={TH}>Description</th>
                </tr>
              </thead>
              <tbody>
                {def.params.map((param, i) => (
                  <tr
                    key={param.name}
                    className={clsx(
                      i % 2 === 0 ? 'bg-[var(--bg-secondary)]' : 'bg-[var(--bg-tertiary)]',
                      'border-b border-[var(--border-secondary)] last:border-0'
                    )}
                  >
                    <td className={clsx(TD, 'font-mono text-[var(--text-primary)]')}>
                      <div className="flex items-center gap-1.5 flex-wrap">
                        {param.name}
                        {param.required && (
                          <Badge variant="error" size="sm">required</Badge>
                        )}
                      </div>
                    </td>
                    <td className={TD}>{param.type}</td>
                    <td className={clsx(TD, 'font-mono')}>{formatDefault(param.default)}</td>
                    <td className={TD}>
                      {param.description ? (
                        param.description
                      ) : (
                        <span className="text-[var(--text-muted)]">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Presets */}
      {def.presets && def.presets.length > 0 && (
        <section aria-label="Step presets">
          <h4 className="text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider mb-2">
            Presets ({def.presets.length})
          </h4>
          <div className="space-y-1.5">
            {def.presets.map(preset => (
              <div
                key={preset.name}
                className="flex items-start gap-3 px-3 py-2.5 rounded-md bg-[var(--bg-tertiary)] border border-[var(--border-secondary)]"
              >
                <span className="text-xs font-semibold text-[var(--accent-text)] min-w-[120px] pt-0.5">
                  {preset.name}
                </span>
                <span className="text-xs text-[var(--text-muted)] leading-relaxed">
                  {preset.description}
                </span>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}

// ============================================
// QuickDocsModal
// ============================================

export function QuickDocsModal({ type, itemType, isOpen, onClose }: QuickDocsModalProps) {
  const title =
    type === 'model'
      ? (getModelDefinition(itemType)?.name ?? itemType)
      : (getStepDefinition(itemType)?.name ?? itemType);

  return (
    <Modal isOpen={isOpen} onClose={onClose} title={title} size="lg">
      {/* Moniker sub-header */}
      <p className="text-xs text-[var(--text-muted)] font-mono -mt-2 mb-5">{itemType}</p>

      {/* Scrollable content */}
      <div
        className="max-h-[65vh] overflow-y-auto pr-1"
        style={{ scrollbarWidth: 'thin' }}
      >
        {type === 'model' ? (
          <ModelDocs itemType={itemType} />
        ) : (
          <StepDocs itemType={itemType} />
        )}
      </div>
    </Modal>
  );
}

// ============================================
// DocsTriggerButton
// ============================================

export function DocsTriggerButton({
  type,
  itemType,
  itemName,
  onOpen,
  className,
}: DocsTriggerButtonProps) {
  return (
    <button
      type="button"
      onClick={(e) => {
        e.stopPropagation();
        onOpen(type, itemType);
      }}
      className={clsx(
        'flex-shrink-0 p-1 rounded transition-colors',
        'text-[var(--text-muted)] hover:text-[var(--info-text)] hover:bg-[color-mix(in_srgb,var(--info)_10%,transparent)]',
        'focus:outline-none focus:ring-1 focus:ring-[var(--info)]',
        className
      )}
      aria-label={`View documentation for ${itemName}`}
      title={`Quick docs: ${itemName}`}
    >
      <BookOpen className="w-3.5 h-3.5" aria-hidden="true" />
    </button>
  );
}
