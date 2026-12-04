/**
 * GridAlternativeEditor
 * Card for a single GridAlternative in the Recipe Grid Builder.
 *
 * An alternative is either a concrete recipe step (a catalog `type` + its
 * params) or a "skip (None)" — the no-step option. For a step alternative,
 * every catalog param renders a row with a single↔multi toggle: flipping to
 * "Multiple values" turns that param into a grid dimension, and each value the
 * user adds spawns one more recipe. This is the headline affordance.
 */

import { useState } from 'react';
import { clsx } from 'clsx';
import { ChevronDown, ChevronRight, List, ListPlus, Plus, Trash2, X } from 'lucide-react';
import {
  ALL_STEPS,
  STEP_CATEGORIES,
  getStepDefinition,
  type StepParam,
} from '../../data/recipeSteps';
import { paramComboCount } from './recipeGridExpand';
import type { GridAlternative, GridParam, ParamValue } from './recipeGridTypes';
import { columnsForStep, defaultParamValue, seedGridParams } from './gridAlternativeSeed';

interface GridAlternativeEditorProps {
  alternative: GridAlternative;
  index: number;
  onChange: (updated: GridAlternative) => void;
  onDelete: () => void;
  canDelete: boolean;
}

// ------------------------------------------------------------------
// Param seeding — build a GridParam (single mode, default value) per catalog
// StepParam. The step's column selector default is read from the catalog.
// ------------------------------------------------------------------

function nextDistinctValue(param: StepParam, existing: ParamValue[]): ParamValue {
  if (param.type === 'number' || param.type === 'integer') {
    const step = param.step ?? 1;
    const nums = existing.map(Number).filter((n) => !Number.isNaN(n));
    let next = nums.length > 0 ? Math.max(...nums) + step : (defaultParamValue(param) as number);
    if (param.max !== undefined && next > param.max) next = param.max as number;
    return next;
  }
  return defaultParamValue(param);
}

// ------------------------------------------------------------------
// Component
// ------------------------------------------------------------------

export function GridAlternativeEditor({
  alternative,
  index,
  onChange,
  onDelete,
  canDelete,
}: GridAlternativeEditorProps) {
  const isSkip = alternative.kind === 'skip';
  const stepDef = alternative.stepType ? getStepDefinition(alternative.stepType) : undefined;
  const comboCount = paramComboCount(alternative);

  // Step params are COLLAPSED by default: the grid often holds many stages ×
  // alternatives, and rendering every step's full param editor at once clutters
  // the view. The body expands only when the user clicks the step's disclosure
  // (one open at a time is up to the user — this is per-alternative local state).
  const [expanded, setExpanded] = useState(false);

  // ---- Mutators ----

  function setKind(kind: GridAlternative['kind']) {
    if (kind === alternative.kind) return;
    if (kind === 'skip') {
      onChange({ ...alternative, kind: 'skip' });
    } else {
      // Re-enter step mode: keep prior stepType/params if present, else seed
      // from the first catalog step so the editor is never empty.
      const stepType = alternative.stepType ?? ALL_STEPS[0]?.type ?? 'step_normalize';
      onChange({
        ...alternative,
        kind: 'step',
        stepType,
        columns: alternative.columns ?? columnsForStep(stepType),
        params:
          alternative.params.length > 0 && alternative.stepType === stepType
            ? alternative.params
            : seedGridParams(stepType),
      });
    }
  }

  function setStepType(stepType: string) {
    onChange({
      ...alternative,
      kind: 'step',
      stepType,
      columns: columnsForStep(stepType),
      params: seedGridParams(stepType),
    });
  }

  function updateParam(name: string, updater: (p: GridParam) => GridParam) {
    onChange({
      ...alternative,
      params: alternative.params.map((p) => (p.name === name ? updater(p) : p)),
    });
  }

  // ---- Render ----

  return (
    <div
      data-testid="grid-alternative"
      className="border border-[var(--border)] rounded-lg bg-[var(--surface)] overflow-hidden"
    >
      {/* Header row: option index + kind toggle + combo badge + delete */}
      <div className="flex items-center gap-2 px-3 py-2 bg-[var(--surface-2)] border-b border-[var(--border)]">
        <span className="flex-shrink-0 w-5 h-5 rounded-full bg-[var(--surface)] text-[var(--on-surface-muted)] text-xs font-bold flex items-center justify-center tabular-nums border border-[var(--border)]">
          {index + 1}
        </span>

        {/* kind: step / skip radios */}
        <div className="flex items-center gap-3 text-xs">
          <label className="flex items-center gap-1 cursor-pointer text-[var(--on-surface-muted)] select-none">
            <input
              type="radio"
              name={`alt-kind-${alternative.id}`}
              checked={!isSkip}
              onChange={() => setKind('step')}
              className="accent-[var(--primary)]"
            />
            <span>Step</span>
          </label>
          <label className="flex items-center gap-1 cursor-pointer text-[var(--on-surface-muted)] select-none">
            <input
              type="radio"
              name={`alt-kind-${alternative.id}`}
              checked={isSkip}
              onChange={() => setKind('skip')}
              className="accent-[var(--primary)]"
            />
            <span>Skip (None)</span>
          </label>
        </div>

        {/* Disclosure — collapse the step body (picker + params) by default and
            expand on click. Shows the current step name as the click target so
            the step is identifiable while collapsed. Skip alternatives have a
            trivial one-line body, so they get no disclosure. */}
        {!isSkip && (
          <button
            type="button"
            data-testid={`grid-alternative-toggle-${alternative.stepType ?? 'step'}`}
            onClick={() => setExpanded((v) => !v)}
            aria-expanded={expanded}
            aria-label={expanded ? 'Collapse step parameters' : 'Expand step parameters'}
            title={expanded ? 'Collapse parameters' : 'Expand parameters'}
            className="
              flex items-center gap-1 min-w-0 flex-1 px-1.5 py-0.5 rounded text-xs
              text-[var(--on-surface-muted)] hover:text-[var(--on-surface)]
              hover:bg-[var(--state-hover)] transition-colors
            "
          >
            {expanded ? (
              <ChevronDown className="w-3.5 h-3.5 flex-shrink-0" />
            ) : (
              <ChevronRight className="w-3.5 h-3.5 flex-shrink-0" />
            )}
            <span className="truncate font-medium">{stepDef?.name ?? 'Step'}</span>
          </button>
        )}

        {/* Contribution badge */}
        <span
          data-testid="grid-alternative-count"
          className="ml-auto inline-flex items-center px-1.5 py-0.5 rounded text-xs font-semibold tabular-nums bg-[var(--surface)] text-[var(--accent-text)] border border-[var(--border)]"
          title="Number of recipes this alternative contributes"
        >
          × {comboCount}
        </span>

        <button
          onClick={onDelete}
          disabled={!canDelete}
          title={canDelete ? 'Remove alternative' : 'Cannot remove the only alternative'}
          className="
            flex-shrink-0 p-1 rounded text-[var(--muted)]
            hover:text-[var(--destructive-text)] hover:bg-[var(--state-hover)]
            disabled:opacity-30 disabled:cursor-not-allowed transition-colors
          "
        >
          <Trash2 className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Skip body */}
      {isSkip ? (
        <p className="px-3 py-2 text-xs text-[var(--muted)] italic">
          No step here — recipes through this option omit this stage entirely.
        </p>
      ) : expanded ? (
        <div className="px-3 py-2 space-y-2.5">
          {/* Step type picker */}
          <div className="flex items-center gap-2">
            <label className="text-xs font-medium text-[var(--on-surface-muted)] w-16 flex-shrink-0">
              Step
            </label>
            <select
              data-testid="grid-alternative-steptype"
              value={alternative.stepType ?? ''}
              onChange={(e) => setStepType(e.target.value)}
              className="
                flex-1 min-w-0 rounded-md border border-[var(--border)]
                bg-[var(--surface)] text-[var(--on-surface)]
                px-2 py-1 text-xs
                focus:outline-none focus:ring-2 focus:ring-[var(--primary)] focus:border-[var(--primary)]
              "
              aria-label="Step type"
            >
              {STEP_CATEGORIES.map((cat) => (
                <optgroup key={cat.name} label={cat.name}>
                  {cat.steps
                    .filter((s) => !s.disabled)
                    .map((s) => (
                      <option key={s.type} value={s.type}>
                        {s.name}
                      </option>
                    ))}
                </optgroup>
              ))}
            </select>
          </div>

          {stepDef && stepDef.params.length > 0 ? (
            <div className="space-y-2">
              {stepDef.params.map((param) => {
                const gridParam = alternative.params.find((p) => p.name === param.name);
                if (!gridParam) return null;
                return (
                  <ParamRow
                    key={param.name}
                    param={param}
                    gridParam={gridParam}
                    stepType={alternative.stepType ?? ''}
                    onChange={(updater) => updateParam(param.name, updater)}
                  />
                );
              })}
            </div>
          ) : (
            <p className="text-xs text-[var(--muted)] italic">No parameters for this step.</p>
          )}
        </div>
      ) : null}
    </div>
  );
}

// ------------------------------------------------------------------
// ParamRow — single param with the single↔multi toggle + value editor
// ------------------------------------------------------------------

interface ParamRowProps {
  param: StepParam;
  gridParam: GridParam;
  stepType: string;
  onChange: (updater: (p: GridParam) => GridParam) => void;
}

function coerce(param: StepParam, raw: string): ParamValue {
  if (param.type === 'integer') {
    const n = parseInt(raw, 10);
    return Number.isNaN(n) ? 0 : n;
  }
  if (param.type === 'number') {
    const n = parseFloat(raw);
    return Number.isNaN(n) ? 0 : n;
  }
  return raw;
}

function ParamRow({ param, gridParam, stepType, onChange }: ParamRowProps) {
  const isMulti = gridParam.mode === 'multi';

  function toggleMode() {
    onChange((p) => {
      if (p.mode === 'single') {
        // Seed the value-list from the current single value so flipping never
        // empties the param.
        return { ...p, mode: 'multi', values: p.values.length > 0 ? p.values : [p.value] };
      }
      // Collapse back to single — keep the first value as the active one.
      return { ...p, mode: 'single', value: p.values[0] ?? p.value };
    });
  }

  function setSingleValue(v: ParamValue) {
    onChange((p) => ({ ...p, value: v }));
  }

  function setValueAt(idx: number, v: ParamValue) {
    onChange((p) => ({ ...p, values: p.values.map((x, i) => (i === idx ? v : x)) }));
  }

  function addValue() {
    onChange((p) => ({ ...p, values: [...p.values, nextDistinctValue(param, p.values)] }));
  }

  function removeValueAt(idx: number) {
    onChange((p) => {
      const next = p.values.filter((_, i) => i !== idx);
      return { ...p, values: next.length > 0 ? next : [defaultParamValue(param)] };
    });
  }

  function toggleSelectValue(optionValue: string) {
    onChange((p) => {
      const has = p.values.includes(optionValue);
      const next = has ? p.values.filter((v) => v !== optionValue) : [...p.values, optionValue];
      return { ...p, values: next.length > 0 ? next : [optionValue] };
    });
  }

  // Boolean multi-mode: toggle a REAL boolean in/out of the value list (never
  // the string 'true'/'false' -- see toggleBooleanValue's own note below for
  // why that matters).
  function toggleBooleanValue(optionValue: boolean) {
    onChange((p) => {
      const has = p.values.includes(optionValue);
      const next = has ? p.values.filter((v) => v !== optionValue) : [...p.values, optionValue];
      return { ...p, values: next.length > 0 ? next : [optionValue] };
    });
  }

  return (
    <div className="rounded-md border border-[var(--border)] bg-[var(--surface-2)] px-2.5 py-2 space-y-1.5">
      {/* Param label + multi toggle */}
      <div className="flex items-center gap-2">
        <span className="text-xs font-medium text-[var(--on-surface-muted)] flex-1 min-w-0 truncate">
          {param.label}
        </span>
        <button
          type="button"
          data-testid={`grid-param-multi-toggle-${stepType}-${param.name}`}
          onClick={toggleMode}
          aria-pressed={isMulti}
          title={isMulti ? 'Use a single value' : 'Sweep multiple values (one grid dimension each)'}
          className={clsx(
            'inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-xs transition-colors flex-shrink-0',
            isMulti
              ? 'bg-[var(--primary)] text-[var(--on-primary)]'
              : 'bg-[var(--surface)] text-[var(--on-surface-muted)] border border-[var(--border)] hover:bg-[var(--state-hover)]',
          )}
        >
          {isMulti ? <ListPlus className="w-3 h-3" /> : <List className="w-3 h-3" />}
          Multiple values
        </button>
      </div>

      {/* Single mode control */}
      {!isMulti && (
        <SingleControl param={param} value={gridParam.value} onChange={setSingleValue} />
      )}

      {/* Multi mode editor */}
      {isMulti && (
        <div className="space-y-1.5">
          {param.type === 'boolean' ? (
            // Checkbox pair of REAL booleans -- previously this fell through
            // to the generic text ValueInput, which stringifies the value
            // (`String(true)` -> "true") and never converts it back, so the
            // literal STRING 'true'/'false' was sent to the backend. Python
            // treats any non-empty string (including the string 'false') as
            // truthy, so a swept "false" alternative silently behaved as if
            // it were true.
            <div className="rounded border border-[var(--border)] bg-[var(--surface)] p-1.5 space-y-0.5">
              {[true, false].map((optionValue) => (
                <label
                  key={String(optionValue)}
                  className="flex items-center gap-1.5 py-0.5 px-1 rounded cursor-pointer hover:bg-[var(--state-hover)] transition-colors"
                >
                  <input
                    type="checkbox"
                    checked={gridParam.values.includes(optionValue)}
                    onChange={() => toggleBooleanValue(optionValue)}
                    className="w-3 h-3 rounded accent-[var(--primary)] flex-shrink-0"
                  />
                  <span className="text-xs text-[var(--on-surface-muted)]">
                    {optionValue ? 'true' : 'false'}
                  </span>
                </label>
              ))}
            </div>
          ) : param.type === 'select' ? (
            // Checkbox list of options — each checked option is one value.
            <div className="rounded border border-[var(--border)] bg-[var(--surface)] p-1.5 space-y-0.5">
              {(param.options ?? []).map((opt) => (
                <label
                  key={opt.value}
                  className="flex items-center gap-1.5 py-0.5 px-1 rounded cursor-pointer hover:bg-[var(--state-hover)] transition-colors"
                >
                  <input
                    type="checkbox"
                    checked={gridParam.values.includes(opt.value)}
                    onChange={() => toggleSelectValue(opt.value)}
                    className="w-3 h-3 rounded accent-[var(--primary)] flex-shrink-0"
                  />
                  <span className="text-xs text-[var(--on-surface-muted)]">{opt.label}</span>
                </label>
              ))}
            </div>
          ) : (
            <>
              {gridParam.values.map((v, idx) => (
                <div key={idx} className="flex items-center gap-1.5">
                  <ValueInput
                    param={param}
                    value={v}
                    onChange={(nv) => setValueAt(idx, nv)}
                  />
                  <button
                    type="button"
                    onClick={() => removeValueAt(idx)}
                    title="Remove value"
                    className="p-0.5 rounded text-[var(--muted)] hover:text-[var(--destructive-text)] hover:bg-[var(--state-hover)] transition-colors flex-shrink-0"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              ))}
              <button
                type="button"
                data-testid={`grid-param-add-value-${stepType}-${param.name}`}
                onClick={addValue}
                className="
                  flex items-center gap-1 w-full px-2 py-1 rounded text-xs
                  border border-dashed border-[var(--border)]
                  text-[var(--on-surface-muted)]
                  hover:border-[var(--border-strong)] hover:bg-[var(--state-hover)]
                  transition-colors
                "
              >
                <Plus className="w-3 h-3" />
                Add value
              </button>
            </>
          )}

          <p className="text-xs text-[var(--accent-text)] tabular-nums">
            {gridParam.values.length} value{gridParam.values.length !== 1 ? 's' : ''} × this
            dimension
          </p>
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------
// Single-value control (matches catalog param.type)
// ------------------------------------------------------------------

interface SingleControlProps {
  param: StepParam;
  value: ParamValue;
  onChange: (v: ParamValue) => void;
}

function SingleControl({ param, value, onChange }: SingleControlProps) {
  if (param.type === 'boolean') {
    return (
      <label className="flex items-center gap-1.5 cursor-pointer text-xs text-[var(--on-surface-muted)] select-none">
        <input
          type="checkbox"
          checked={Boolean(value)}
          onChange={(e) => onChange(e.target.checked)}
          className="w-3.5 h-3.5 rounded accent-[var(--primary)]"
        />
        <span>{value ? 'true' : 'false'}</span>
      </label>
    );
  }
  if (param.type === 'select') {
    return (
      <select
        value={String(value)}
        onChange={(e) => onChange(e.target.value)}
        className="
          w-full rounded border border-[var(--border)] bg-[var(--surface)]
          text-[var(--on-surface)] px-2 py-1 text-xs
          focus:outline-none focus:ring-2 focus:ring-[var(--primary)]
        "
        aria-label={param.label}
      >
        {(param.options ?? []).map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
    );
  }
  return <ValueInput param={param} value={value} onChange={onChange} />;
}

// ------------------------------------------------------------------
// ValueInput — a single number/text input used in both single + multi modes
// ------------------------------------------------------------------

function ValueInput({ param, value, onChange }: SingleControlProps) {
  const numeric = param.type === 'number' || param.type === 'integer';
  return (
    <input
      type={numeric ? 'number' : 'text'}
      value={String(value)}
      onChange={(e) => onChange(coerce(param, e.target.value))}
      min={param.min}
      max={param.max}
      step={param.type === 'integer' ? (param.step ?? 1) : param.step}
      placeholder={param.type === 'string' ? 'e.g. 1,7,14' : undefined}
      className="
        flex-1 min-w-0 rounded border border-[var(--border)] bg-[var(--surface)]
        text-[var(--on-surface)] px-2 py-1 text-xs font-mono
        focus:outline-none focus:ring-2 focus:ring-[var(--primary)]
      "
      aria-label={param.label}
    />
  );
}
