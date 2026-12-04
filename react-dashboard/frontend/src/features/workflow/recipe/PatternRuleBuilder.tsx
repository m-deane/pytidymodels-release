/**
 * PatternRuleBuilder (Feature-2) — combinable include/exclude pattern-rule
 * column selector.
 *
 * Lets the user express column selection as a LIST of rules, each one:
 *   op    ∈ { include, exclude }
 *   match ∈ { contains, starts_with, ends_with }
 *   pattern (free text)
 *
 * plus an include-combine toggle (Any = UNION of include rules, the default;
 * All = INTERSECTION) and an ignore-case checkbox. The component is fully
 * controlled: it folds the editable rule rows + the two toggles into the flat
 * `PatternCombo` object (the backend `make_pattern_selector` contract) and emits
 * it through `onChange`. The parent stores that object verbatim in
 * `StepConfig.columns`, and the serializer ships it as-is to the backend (it
 * already carries `type: "pattern_combo"`).
 *
 * DEPENDENCY DIRECTION: a LEAF editor. It imports only shared UI primitives +
 * the `PatternCombo` type; nothing imports back into the builder.
 */
import { useState } from 'react';
import { Plus, Trash2, Info } from 'lucide-react';
import { Select } from '../../../components/ui/Select';
import { Switch } from '../../../components/ui/Switch';
import type { PatternCombo } from '../../../store/workflowStore';
import { emptyPatternCombo } from './patternCombo';

// ── Rule-row model ──────────────────────────────────────────────────────────
// The UI works in terms of editable ROWS; the PatternCombo is the flattened
// serialization. We never store rows in state — they are derived from the
// PatternCombo on every render and folded back on every edit, so the
// PatternCombo object remains the single source of truth.

type RuleOp = 'include' | 'exclude';
type RuleMatch = 'contains' | 'starts_with' | 'ends_with';

interface PatternRule {
  op: RuleOp;
  match: RuleMatch;
  pattern: string;
}

/** The six list fields of a PatternCombo, in (op, match) order. */
const FIELD_KEYS = [
  'include_contains',
  'include_starts_with',
  'include_ends_with',
  'exclude_contains',
  'exclude_starts_with',
  'exclude_ends_with',
] as const;

type FieldKey = (typeof FIELD_KEYS)[number];

const FIELD_FOR: Record<`${RuleOp}:${RuleMatch}`, FieldKey> = {
  'include:contains': 'include_contains',
  'include:starts_with': 'include_starts_with',
  'include:ends_with': 'include_ends_with',
  'exclude:contains': 'exclude_contains',
  'exclude:starts_with': 'exclude_starts_with',
  'exclude:ends_with': 'exclude_ends_with',
};

const OP_FOR_FIELD: Record<FieldKey, RuleOp> = {
  include_contains: 'include',
  include_starts_with: 'include',
  include_ends_with: 'include',
  exclude_contains: 'exclude',
  exclude_starts_with: 'exclude',
  exclude_ends_with: 'exclude',
};

const MATCH_FOR_FIELD: Record<FieldKey, RuleMatch> = {
  include_contains: 'contains',
  include_starts_with: 'starts_with',
  include_ends_with: 'ends_with',
  exclude_contains: 'contains',
  exclude_starts_with: 'starts_with',
  exclude_ends_with: 'ends_with',
};

/** Flatten a PatternCombo's six list fields into ordered, editable rule rows. */
function comboToRules(combo: PatternCombo): PatternRule[] {
  const rules: PatternRule[] = [];
  for (const key of FIELD_KEYS) {
    const list = combo[key] ?? [];
    for (const pattern of list) {
      rules.push({ op: OP_FOR_FIELD[key], match: MATCH_FOR_FIELD[key], pattern });
    }
  }
  return rules;
}

/**
 * Fold the editable rule rows back into a PatternCombo, preserving the two
 * toggles. Rows with an empty/whitespace pattern are dropped from the
 * serialization (they would never match a column) but stay visible in the UI —
 * the UI rows are derived from `rules`, not from the emitted combo.
 */
function rulesToCombo(rules: PatternRule[], combine: 'any' | 'all', ignoreCase: boolean): PatternCombo {
  const next = emptyPatternCombo();
  next.include_combine = combine;
  next.ignore_case = ignoreCase;
  for (const rule of rules) {
    const trimmed = rule.pattern.trim();
    if (!trimmed) continue;
    const field = FIELD_FOR[`${rule.op}:${rule.match}`];
    next[field].push(trimmed);
  }
  return next;
}

export interface PatternRuleBuilderProps {
  /** Current pattern-combo selection (the controlled value). */
  value: PatternCombo;
  /** Emit the next PatternCombo when any rule / toggle changes. */
  onChange: (next: PatternCombo) => void;
}

const OP_OPTIONS = [
  { value: 'include', label: 'Include' },
  { value: 'exclude', label: 'Exclude' },
];

const MATCH_OPTIONS = [
  { value: 'contains', label: 'contains' },
  { value: 'starts_with', label: 'starts with' },
  { value: 'ends_with', label: 'ends with' },
];

/**
 * The pattern-rule editor.
 *
 * The editable ROWS are held in local state (seeded once from `value`) — this is
 * deliberate: a freshly-added rule has an empty pattern, and an empty pattern is
 * dropped from the serialized PatternCombo, so a purely-derived row list would
 * make new rows vanish on the controlled round-trip. Local rows let an
 * in-progress (empty) row stay visible while the user types; only non-empty
 * patterns reach the emitted combo. The two toggles read from `value` (they are
 * always serialized, so no local-state divergence is possible there).
 */
export function PatternRuleBuilder({ value, onChange }: PatternRuleBuilderProps): React.JSX.Element {
  const [rules, setRules] = useState<PatternRule[]>(() => comboToRules(value));
  // The last combo THIS component emitted. A `value` that differs from it is a
  // genuine EXTERNAL change (parent reset the selection) and re-seeds the rows;
  // a `value` equal to it is just the controlled echo of our own emit and must
  // NOT clobber an in-progress (empty-pattern) row.
  const [lastEmitted, setLastEmitted] = useState<PatternCombo>(value);
  if (value !== lastEmitted) {
    setLastEmitted(value);
    setRules(comboToRules(value));
  }

  const combine = value.include_combine ?? 'any';
  const ignoreCase = value.ignore_case ?? false;

  const emit = (nextRules: PatternRule[], nextCombine = combine, nextIgnore = ignoreCase): void => {
    setRules(nextRules);
    const combo = rulesToCombo(nextRules, nextCombine, nextIgnore);
    setLastEmitted(combo);
    onChange(combo);
  };

  const addRule = (): void => {
    emit([...rules, { op: 'include', match: 'contains', pattern: '' }]);
  };

  const removeRule = (index: number): void => {
    emit(rules.filter((_, i) => i !== index));
  };

  const updateRule = (index: number, patch: Partial<PatternRule>): void => {
    emit(rules.map((rule, i) => (i === index ? { ...rule, ...patch } : rule)));
  };

  return (
    <div className="space-y-3" data-testid="pattern-rule-builder">
      {/* Rule rows. A row that is mid-typing (empty pattern) stays visible even
          though it is omitted from the emitted combo. */}
      {rules.length === 0 ? (
        <p className="text-xs text-[var(--text-muted)] flex items-start gap-1">
          <Info className="w-3 h-3 mt-0.5 flex-shrink-0 text-[var(--info)]" aria-hidden="true" />
          <span>No rules yet — add a rule to match columns by name pattern. With no include rules, every column is selected (then excludes subtract).</span>
        </p>
      ) : (
        <ul className="space-y-2" data-testid="pattern-rule-rows">
          {rules.map((rule, index) => (
            // Index key is correct here: the row list is positional and edits
            // mutate-in-place (no reorder), so a stable derived id is unneeded.
            <li key={index} className="flex items-center gap-2" data-testid="pattern-rule-row">
              <Select
                aria-label={`Rule ${index + 1} operation`}
                value={rule.op}
                onChange={(v) => updateRule(index, { op: v as RuleOp })}
                options={OP_OPTIONS}
                className="w-24 text-xs"
              />
              <Select
                aria-label={`Rule ${index + 1} match`}
                value={rule.match}
                onChange={(v) => updateRule(index, { match: v as RuleMatch })}
                options={MATCH_OPTIONS}
                className="w-28 text-xs"
              />
              <input
                type="text"
                aria-label={`Rule ${index + 1} pattern`}
                placeholder="pattern (e.g. lag)"
                value={rule.pattern}
                onChange={(e) => updateRule(index, { pattern: e.target.value })}
                className="flex-1 min-w-0 rounded border border-[var(--border)] bg-[var(--bg-primary)] px-2 py-1 text-xs text-[var(--text-secondary)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
              />
              <button
                type="button"
                onClick={() => removeRule(index)}
                aria-label={`Remove rule ${index + 1}`}
                className="p-1 rounded text-[var(--text-muted)] hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] hover:text-[var(--destructive-text)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </li>
          ))}
        </ul>
      )}

      <button
        type="button"
        onClick={addRule}
        data-testid="pattern-rule-add"
        className="inline-flex items-center gap-1 rounded px-2 py-1 text-xs text-[var(--accent-text)] hover:bg-[color-mix(in_srgb,var(--primary)_10%,transparent)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
      >
        <Plus className="w-3.5 h-3.5" />
        Add rule
      </button>

      {/* Include-combine toggle (Any = UNION default, All = INTERSECTION) +
          ignore-case. The combine toggle only affects how MULTIPLE include rules
          merge; it never changes exclude behaviour. */}
      <div className="flex flex-wrap items-center gap-4 pt-1">
        <div className="flex items-center gap-2">
          <span className="text-xs text-[var(--text-muted)]">Combine include rules</span>
          <Select
            aria-label="Combine include rules"
            value={combine}
            onChange={(v) => emit(rules, v as 'any' | 'all')}
            options={[
              { value: 'any', label: 'Any (union)' },
              { value: 'all', label: 'All (intersection)' },
            ]}
            className="w-36 text-xs"
          />
        </div>
        <label className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
          <Switch
            checked={ignoreCase}
            onChange={(checked) => emit(rules, combine, checked)}
            size="sm"
            aria-label="Ignore case"
          />
          <span>Ignore case</span>
        </label>
      </div>
    </div>
  );
}
