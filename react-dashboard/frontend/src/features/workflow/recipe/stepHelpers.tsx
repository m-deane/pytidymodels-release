/**
 * Shared recipe-step helpers.
 *
 * Extracted from UnifiedWorkflowBuilder.tsx (Phase 0 of the recipe-studio
 * carve-out) so that BOTH the classic RecipeManager AND the new RecipeStudio
 * zones import the exact same leak-safety predicate and column selector — one
 * source of truth, no duplicated markup or tooltip copy.
 *
 * DEPENDENCY DIRECTION: this module is a LEAF. It must NEVER import from
 * UnifiedWorkflowBuilder.tsx (that file imports from here). Keeping the arrow
 * one-way avoids an import cycle.
 */
import { Info } from 'lucide-react';
import { Select } from '../../../components/ui/Select';
import { HelpTooltip } from '../../../components/ui/Tooltip';
import type { StepConfig } from '../../../store/workflowStore';
import type { StepDefinition } from '../../../data/recipeSteps';
import { PatternRuleBuilder } from './PatternRuleBuilder';
import { emptyPatternCombo, isPatternCombo } from './patternCombo';

// ============================================
// QW1: leak-sensitive step detection
// ============================================
// Steps whose silent default (`all_numeric_predictors`, which excludes the
// outcome) is *leak-safe but frequently wrong-for-intent*: value-scaling steps
// can corrupt an out-of-sample evaluation if pointed at the target, while
// lag/rolling features on a hand-built multivariate recipe lag *nothing of the
// target* unless the user knows to switch to All Numeric. For these, the Columns
// selector + the leak tooltip are surfaced inline on the step card (visible
// without opening the Settings gear), per the recipe-config review (finding #2).
export const LEAK_SENSITIVE_STEP_TYPES = new Set<string>([
  'step_lag',
  'step_rolling',
  'step_normalize',
  'step_scale',
  'step_center',
  'step_range',
]);

// Autoregressive feature steps that benefit from the explicit "lag the target?
// switch to All Numeric" nudge — the default selector excludes the outcome, so
// a univariate series gets no autoregressive features without the switch.
export const LAG_HINT_STEP_TYPES = new Set<string>(['step_lag', 'step_rolling']);

/**
 * A step is leak-sensitive when it is in the explicit set OR its catalog default
 * selector is `all_numeric_predictors` (the outcome-excluding default that the
 * 2026-06-04 policy applies to every step). Either way the consequence of the
 * Columns choice is material, so the selector is forced to every depth.
 */
// eslint-disable-next-line react-refresh/only-export-components
export function isLeakSensitiveStep(stepDef: StepDefinition | undefined): boolean {
  if (!stepDef) return false;
  return (
    LEAK_SENSITIVE_STEP_TYPES.has(stepDef.type) ||
    stepDef.columnSelector === 'all_numeric_predictors'
  );
}

export interface StepColumnSelectorProps {
  stepType: string;
  /** Current column selection (string token or explicit column-name array). */
  columns: StepConfig['columns'];
  availableColumns: Array<{ name: string; dtype: string }>;
  onColumnsChange: (columns: StepConfig['columns']) => void;
  /** Compact variant used when rendered inline on the card (vs. param editor). */
  inline?: boolean;
}

/**
 * The Columns selector + leak HelpTooltip + custom-column chips, extracted so the
 * exact same controls render (a) inline on leak-sensitive cards and (b) inside the
 * expanded param editor — no duplicated markup, no duplicated tooltip copy.
 */
export function StepColumnSelector({
  stepType,
  columns,
  availableColumns,
  onColumnsChange,
  inline = false,
}: StepColumnSelectorProps) {
  const showLagHint = LAG_HINT_STEP_TYPES.has(stepType) && columns !== 'all_numeric';

  // Resolve the active selector MODE from the current value shape:
  //  - PatternCombo object → 'pattern_combo'
  //  - explicit column array → 'custom'
  //  - preset string token  → that token verbatim
  const patternSelected = isPatternCombo(columns);
  const selectMode = patternSelected
    ? 'pattern_combo'
    : typeof columns === 'string'
      ? columns
      : 'custom';

  // Switching MODE in the dropdown re-seeds the value:
  //  - 'custom'        → empty array (chip picker)
  //  - 'pattern_combo' → fresh empty PatternCombo (rule builder)
  //  - preset token    → the token string
  const handleModeChange = (value: string): void => {
    if (value === 'custom') {
      onColumnsChange([]);
    } else if (value === 'pattern_combo') {
      onColumnsChange(emptyPatternCombo());
    } else {
      onColumnsChange(value as Exclude<StepConfig['columns'], string[]>);
    }
  };

  return (
    <div className="flex flex-wrap items-start gap-x-2">
      <div className="w-24 shrink-0 mt-2 flex items-center gap-1">
        <label className="text-xs text-[var(--text-muted)]">Columns</label>
        {/* P1-1 / QW1: leak-prevention guidance on the column selector — the
            first option (all_numeric_predictors) excludes the outcome so
            scaling/transform steps cannot leak the target. */}
        <HelpTooltip
          content="Numeric predictors excludes the outcome so scaling/transform steps cannot leak the target. Use All Numeric only when you intend to lag/transform the target itself (univariate)."
          variant="info"
          size="sm"
        />
      </div>
      <div className="flex-1 min-w-[min(100%,14rem)]">
        <Select
          value={selectMode}
          onChange={handleModeChange}
          options={[
            { value: 'all_numeric_predictors', label: 'Numeric predictors (excludes target)' },
            { value: 'all_predictors', label: 'All Predictors' },
            { value: 'all_numeric', label: 'All Numeric' },
            { value: 'all_nominal', label: 'All Nominal' },
            { value: 'custom', label: 'Custom Selection' },
            { value: 'pattern_combo', label: 'Pattern rules' },
          ]}
          className="w-56 max-w-full text-xs"
        />
        {/* QW1: inline hint nudging the user to lag the target when intended. */}
        {showLagHint && (
          <p
            className="mt-1 text-xs text-[var(--text-muted)] flex items-start gap-1"
            data-testid="step-lag-target-hint"
          >
            <Info className="w-3 h-3 mt-0.5 flex-shrink-0 text-[var(--info)]" aria-hidden="true" />
            <span>Lagging the target? Switch Columns to All Numeric.</span>
          </p>
        )}
        {/* Feature-2: pattern-rule builder. Full editor when expanded; a compact
            count summary when inline (mirrors the custom-array inline behaviour,
            pointing the user to the gear for the full editor). */}
        {patternSelected && !inline && (
          <div className="mt-2">
            <PatternRuleBuilder
              value={columns}
              onChange={(next) => onColumnsChange(next)}
            />
          </div>
        )}
        {patternSelected && inline && (
          <p className="mt-1 text-xs text-[var(--text-muted)]">
            {(() => {
              const ruleCount =
                columns.include_contains.length +
                columns.include_starts_with.length +
                columns.include_ends_with.length +
                columns.exclude_contains.length +
                columns.exclude_starts_with.length +
                columns.exclude_ends_with.length;
              return ruleCount > 0
                ? `${ruleCount} pattern rule${ruleCount === 1 ? '' : 's'} — open settings to edit`
                : 'Open settings to add pattern rules';
            })()}
          </p>
        )}
        {Array.isArray(columns) && !inline && availableColumns.length > 0 && (
          <div className="mt-2 flex flex-wrap gap-1">
            {availableColumns.map(col => (
              <button
                key={col.name}
                onClick={() => {
                  const current = Array.isArray(columns) ? columns : [];
                  const updated = current.includes(col.name)
                    ? current.filter(c => c !== col.name)
                    : [...current, col.name];
                  onColumnsChange(updated);
                }}
                className={`
                  px-2 py-0.5 text-xs rounded transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]
                  ${Array.isArray(columns) && columns.includes(col.name)
                    ? 'bg-[color-mix(in_srgb,var(--primary)_30%,transparent)] text-[var(--accent-text)]'
                    : 'bg-[var(--bg-primary)] text-[var(--text-muted)] hover:bg-[var(--bg-hover)]'}
                `}
              >
                {col.name}
              </button>
            ))}
          </div>
        )}
        {/* When inline and a custom array is selected, point the user to the gear
            for the per-column chip picker rather than duplicating it on the card. */}
        {Array.isArray(columns) && inline && (
          <p className="mt-1 text-xs text-[var(--text-muted)]">
            {columns.length > 0
              ? `${columns.length} column${columns.length === 1 ? '' : 's'} selected — open settings to edit`
              : 'Open settings to pick specific columns'}
          </p>
        )}
      </div>
    </div>
  );
}
