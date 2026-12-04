/**
 * Shared recipe-step PRESENTATION helpers.
 *
 * Phase 0.6 of the recipe-studio carve-out: these pure derivations + the single
 * param-field renderer were module-private to
 * UnifiedWorkflowBuilder.tsx. The new RecipeStudio zones (Library ·
 * PipelineCanvas · Inspector) need the SAME collapsed-row chips, the SAME leak
 * verdict, the SAME stage labels, the SAME sub-group grouping and the SAME
 * param control as the classic RecipeManager — so they move here, into a LEAF
 * that both the classic builder and the studio import.
 *
 * DEPENDENCY DIRECTION (same rule as ./stepHelpers): this module is a LEAF — it
 * must NEVER import from UnifiedWorkflowBuilder.tsx. The builder imports from
 * here; the arrow is one-way; no cycle.
 *
 * Every fragment is preserved verbatim from the classic builder so the two
 * layouts render identically: the QW2 param-description line, the L-P3-3 inline
 * CSV-int validation, the QW1 leak verdict, the read-only column-token labels.
 *
 * This is a shared presentation LEAF, not a component module — it deliberately
 * co-locates pure helpers + the one `StepParamField` renderer so
 * both layouts import from a single source. Fast-refresh's "components only"
 * granularity is irrelevant for a utility leaf, so the rule is disabled file-wide.
 */
/* eslint-disable react-refresh/only-export-components */
import { Input } from '../../../components/ui/Input';
import { Select } from '../../../components/ui/Select';
import { Switch } from '../../../components/ui/Switch';
import type { StepConfig } from '../../../store/workflowStore';
import {
  SUBGROUP_OTHER,
  type StepDefinition,
  type StepParam,
} from '../../../data/recipeSteps';
import { STAGE_LABELS, type PipelineStage } from '../../../utils/stepOrderingHints';
import {
  validateCommaSeparatedInts,
  COMMA_SEPARATED_INT_PARAMS,
} from '../../../utils/commaSeparatedValidator';
import { isLeakSensitiveStep } from './stepHelpers';

// ============================================
// Collapsed-row read-only derivations
// ============================================
// A step that is NOT being edited collapses to a single dense row. To keep that
// row legible we derive three read-only fragments from the step config: a short
// columns chip, a 1-line param summary, and a leak ✓/⚠ glyph. All three are pure
// functions of (step, stepDef) so they are cheap to recompute per render and need
// no state.

/** Human labels for the string column-selector tokens (read-only chip text). */
export const COLUMN_TOKEN_LABELS: Record<string, string> = {
  all_numeric_predictors: 'numeric predictors',
  all_predictors: 'all predictors',
  all_numeric: 'all numeric',
  all_nominal: 'all nominal',
  all_outcomes: 'all outcomes',
};

/**
 * Read-only one-line summary of a step's column selection for the collapsed row.
 * String tokens map to a friendly label; explicit arrays show the first name plus
 * an overflow count (e.g. `x1 +2`). Empty custom arrays read as "no columns".
 */
export function formatColumnsChip(columns: StepConfig['columns']): string {
  if (typeof columns === 'string') {
    return COLUMN_TOKEN_LABELS[columns] ?? columns;
  }
  // Feature-2: a pattern_combo object summarises as its rule count.
  if (
    typeof columns === 'object' &&
    columns !== null &&
    !Array.isArray(columns) &&
    columns.type === 'pattern_combo'
  ) {
    const ruleCount =
      columns.include_contains.length +
      columns.include_starts_with.length +
      columns.include_ends_with.length +
      columns.exclude_contains.length +
      columns.exclude_starts_with.length +
      columns.exclude_ends_with.length;
    return ruleCount === 0
      ? 'pattern rules'
      : `${ruleCount} pattern rule${ruleCount === 1 ? '' : 's'}`;
  }
  if (!Array.isArray(columns) || columns.length === 0) {
    return 'no columns';
  }
  if (columns.length === 1) return columns[0];
  return `${columns[0]} +${columns.length - 1}`;
}

/** Format a single param value for the inline summary (select → option label). */
export function formatParamValue(param: StepParam, value: unknown): string {
  if (param.type === 'select' && param.options) {
    return param.options.find((o) => o.value === value)?.label ?? String(value);
  }
  if (param.type === 'boolean') {
    return value ? param.label : `no ${param.label.toLowerCase()}`;
  }
  return String(value);
}

/**
 * Derive a compact 1-line param summary for the collapsed row. Walks the catalog
 * params in order, taking up to two with a defined value (the step's own value, or
 * the catalog default), and renders them as `label value` fragments joined by ` · `.
 * Booleans only contribute when truthy (e.g. an enabled flag) so the line stays terse.
 */
export function summariseStepParams(
  stepDef: StepDefinition | undefined,
  step: StepConfig,
): string {
  if (!stepDef || stepDef.params.length === 0) return '';
  const fragments: string[] = [];
  for (const param of stepDef.params) {
    if (fragments.length >= 2) break;
    const raw = step.params[param.name] ?? param.default;
    if (raw === undefined || raw === null || raw === '') continue;
    if (param.type === 'boolean') {
      if (raw) fragments.push(param.label.toLowerCase());
      continue;
    }
    fragments.push(`${param.label.toLowerCase()} ${formatParamValue(param, raw)}`);
  }
  return fragments.join(' · ');
}

/**
 * Leak verdict for the collapsed-row glyph. A leak-sensitive step is "safe" when
 * its columns exclude the outcome (the predictors-only tokens or an explicit
 * custom list); it is "at risk" when pointed at the outcome via `all_numeric` /
 * `all_outcomes` (value-scaling the target corrupts an out-of-sample evaluation).
 * Non-leak-sensitive steps are always safe (they cannot touch the target by
 * construction), so they report `ok` with a neutral label.
 */
export function leakVerdictFor(
  step: StepConfig,
  stepDef: StepDefinition | undefined,
): { ok: boolean; label: string } {
  if (!isLeakSensitiveStep(stepDef)) {
    return { ok: true, label: 'Operates on predictors only — cannot leak the target.' };
  }
  const touchesOutcome = step.columns === 'all_numeric' || step.columns === 'all_outcomes';
  return touchesOutcome
    ? { ok: false, label: 'Includes the outcome — only intended when lagging/transforming the target itself.' }
    : { ok: true, label: 'Excludes the outcome — leak-safe for out-of-sample evaluation.' };
}

// ============================================
// Stage-band label
// ============================================
// `other` (no canonical stage) renders as "Other"; everything else reuses the
// shared STAGE_LABELS copy — single source of truth with the ordering hints.
export function bandLabel(bandKey: PipelineStage | 'other'): string {
  return bandKey === 'other' ? 'Other' : STAGE_LABELS[bandKey];
}

// ============================================
// Step-library facets (classic palette only)
/**
 * Group a list of steps by their `subgroup`, preserving catalog order both for
 * the sub-groups (first-seen) and the steps within each. Steps with no subgroup
 * fall into the SUBGROUP_OTHER bucket, which is always sorted last. Used by the
 * faceted palette to render thin sub-headers inside large categories.
 */
export function groupStepsBySubgroup(
  steps: StepDefinition[],
): Array<[string, StepDefinition[]]> {
  const order: string[] = [];
  const buckets = new Map<string, StepDefinition[]>();
  for (const step of steps) {
    const key = step.subgroup ?? SUBGROUP_OTHER;
    let bucket = buckets.get(key);
    if (!bucket) {
      bucket = [];
      buckets.set(key, bucket);
      order.push(key);
    }
    bucket.push(step);
  }
  // Keep "Other" last regardless of first-seen position.
  order.sort((a, b) => {
    if (a === SUBGROUP_OTHER) return 1;
    if (b === SUBGROUP_OTHER) return -1;
    return 0;
  });
  return order.map((key) => [key, buckets.get(key)!] as [string, StepDefinition[]]);
}

// ============================================
// Single param-field renderer
// ============================================
interface StepParamFieldProps {
  param: StepParam;
  step: StepConfig;
  recipeId: string;
  /** Outcome column name, used to placeholder/default the `outcome` text param. */
  outcomeColumn: string | null;
  /**
   * Columns of the loaded dataset. When provided, a `type: 'columns'` param
   * (step_lag Group By) renders as a column picker; when omitted it falls back
   * to the free-text field.
   */
  availableColumns?: Array<{ name: string }>;
  onUpdate: (recipeId: string, stepId: string, updates: Partial<StepConfig>) => void;
}

/** Selected names of a `columns`-type param (stored as '', 'a' or ['a','b']). */
function pickedColumns(value: unknown): string[] {
  if (Array.isArray(value)) return value.map(String);
  if (typeof value === 'string' && value.trim() !== '') {
    return value.split(',').map((v) => v.trim()).filter(Boolean);
  }
  return [];
}

/**
 * #6 (compact): one labelled param control for the expanded editor, extracted so
 * the same renderer feeds both the Core and Advanced param groups (no duplicated
 * number/boolean/select/text JSX). Preserves the L-P3-3 inline CSV-int validation
 * and the QW2 param-description line verbatim.
 */
export function StepParamField({
  param,
  step,
  recipeId,
  outcomeColumn,
  availableColumns,
  onUpdate,
}: StepParamFieldProps): React.JSX.Element {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center gap-2">
        <label className="text-xs text-[var(--text-muted)] w-24">{param.label}</label>
        {param.type === 'number' || param.type === 'integer' ? (
          <Input
            type="number"
            value={(step.params[param.name] as number) ?? param.default ?? ''}
            onChange={(e) =>
              onUpdate(recipeId, step.id, {
                params: {
                  ...step.params,
                  [param.name]:
                    param.type === 'integer'
                      ? parseInt(e.target.value, 10)
                      : parseFloat(e.target.value),
                },
              })
            }
            min={param.min}
            max={param.max}
            step={param.type === 'integer' ? (param.step ?? 1) : param.step}
            className="w-24 text-xs"
          />
        ) : param.type === 'columns' && availableColumns ? (
          (() => {
            const picked = pickedColumns(step.params[param.name]);
            const toggle = (name: string): void => {
              const next = picked.includes(name)
                ? picked.filter((c) => c !== name)
                : [...picked, name];
              onUpdate(recipeId, step.id, {
                params: {
                  ...step.params,
                  [param.name]: next.length === 0 ? '' : next.length === 1 ? next[0] : next,
                },
              });
            };
            return availableColumns.length === 0 ? (
              <p className="flex-1 text-xs text-[var(--text-muted)]">
                Load a dataset to pick columns.
              </p>
            ) : (
              <div
                className="flex flex-1 flex-wrap gap-1.5"
                role="group"
                aria-label={param.label}
                data-testid={`step-param-columns-${param.name}`}
              >
                {availableColumns.map((c) => {
                  const on = picked.includes(c.name);
                  return (
                    <button
                      key={c.name}
                      type="button"
                      aria-pressed={on}
                      onClick={() => toggle(c.name)}
                      className={`shell-hit rounded-md border px-2 py-1 text-xs focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] ${
                        on
                          ? 'border-[var(--primary)] bg-[color-mix(in_srgb,var(--primary)_16%,transparent)] text-[var(--text-primary)]'
                          : 'border-[var(--border-secondary)] text-[var(--text-muted)] hover:bg-[var(--bg-hover)]'
                      }`}
                    >
                      {c.name}
                    </button>
                  );
                })}
              </div>
            );
          })()
        ) : param.type === 'boolean' ? (
          <Switch
            checked={(step.params[param.name] as boolean) ?? param.default ?? false}
            onChange={(checked) =>
              onUpdate(recipeId, step.id, {
                params: { ...step.params, [param.name]: checked },
              })
            }
            size="sm"
          />
        ) : param.type === 'select' ? (
          <Select
            value={(step.params[param.name] as string) ?? param.default ?? ''}
            onChange={(value) =>
              onUpdate(recipeId, step.id, {
                params: { ...step.params, [param.name]: value },
              })
            }
            options={param.options || []}
            className="w-32 text-xs"
          />
        ) : (
          (() => {
            // L-P3-3: inline validation for comma-separated int lists
            // (step_lag.lags, step_lead.leads). The value still saves so
            // the user can keep editing, but the UI surfaces a clear
            // amber error instead of passing "1,3,abc" through to the
            // code generator.
            const paramValue = step.params[param.name];
            // Persisted configs (curated presets, backend-sent templates) can
            // store list params like lags/leads as a real number[] rather than
            // the CSV string this text field expects — coerce instead of
            // rendering/validating an array as if it were a string.
            const rawValue =
              (Array.isArray(paramValue) ? paramValue.join(',') : (paramValue as string)) ||
              (param.name === 'outcome' && outcomeColumn ? outcomeColumn : '') ||
              ((param.default as string) ?? '');
            const isCsvIntParam = COMMA_SEPARATED_INT_PARAMS.has(param.name);
            const csvValidation = isCsvIntParam
              ? validateCommaSeparatedInts(rawValue, param.label)
              : null;
            const showError = !!csvValidation && !csvValidation.valid;
            return (
              <div className="flex-1 flex flex-col gap-1">
                <Input
                  value={rawValue as string}
                  onChange={(e) =>
                    onUpdate(recipeId, step.id, {
                      params: { ...step.params, [param.name]: e.target.value },
                    })
                  }
                  placeholder={
                    param.name === 'outcome' && outcomeColumn ? outcomeColumn : undefined
                  }
                  className={`text-xs ${showError ? 'ring-1 ring-[var(--warning)]' : ''}`}
                  aria-invalid={showError || undefined}
                  aria-describedby={showError ? `${step.id}-${param.name}-error` : undefined}
                />
                {showError && (
                  <p
                    id={`${step.id}-${param.name}-error`}
                    className="text-xs text-[var(--warning-text)]"
                    role="alert"
                    data-testid={`step-param-error-${param.name}`}
                  >
                    {csvValidation!.error}
                  </p>
                )}
              </div>
            );
          })()
        )}
      </div>
      {/* QW2: surface the param description that already exists in
          recipeSteps.ts (most params carry one; previously unrendered). */}
      {param.description && (
        <p className="text-xs text-[var(--text-muted)] leading-relaxed pl-[6.5rem]">
          {param.description}
        </p>
      )}
    </div>
  );
}
