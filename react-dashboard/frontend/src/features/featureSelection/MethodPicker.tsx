/**
 * Method catalogue: searchable list grouped by family, driven by GET /steps.
 * Each method shows a plain-language name beside its step name. The families
 * are collapsible sections in the page's own scroll (no inner scroll box):
 * the first is open, a search opens every family with a match, and a chip row
 * jumps to a family. A "common starting set" preset ticks a short first pass.
 * Every row has a Parameters disclosure built from the introspected ParamInfo:
 * each parameter with its type, default, description and, where the step states
 * them, its allowed values. Object parameters (an estimator, a CV splitter,
 * nested selection steps) are chosen from the server's allowlist.
 */

import { useEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import type {
  NestedStepValue,
  ObjectSetting,
  ParamInfo,
  StepInfo,
} from '../../api/featureSelection';
import { getFeatureSelectionSteps } from '../../api/featureSelection';
import { useFeatureSelectionStore } from './featureSelectionStore';
import {
  MAX_METHODS,
  MAX_NESTED_STEPS,
  coerceParamValue,
  coerceSetting,
  currentEntry,
  currentNestedStep,
  currentNestedSteps,
  editableParams,
  entryKey,
  familyNote,
  filterSteps,
  formatDefault,
  groupSteps,
  hasChoices,
  isOverridden,
  kindLabel,
  methodDisplayName,
  namedValues,
  nestedStepParams,
  openFamilies,
  overrideOrUndefined,
  overrideText,
  paramDisplayValue,
  paramErrorKey,
  starterMethodNames,
  starterMethodsToAdd,
} from './helpers';

const INPUT_CLASS =
  'form-control form-hit w-full rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-2 py-1 text-xs text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)] disabled:opacity-50';

const LINK_CLASS = 'shell-hit inline-flex items-center text-xs text-[var(--accent-text)] hover:underline';

interface FieldProps {
  /** The method the field belongs to. */
  step: string;
  /** Path of the field inside the method's parameters: `threshold`, `first.threshold`. */
  path: string;
  info: ParamInfo;
  /** The override, or undefined when the default applies. */
  value: unknown;
  /** Called with the new override, or undefined to drop it. */
  onChange: (value: unknown | undefined) => void;
  disabled: boolean;
}

/** Records or clears the page-level error of one input, so an invalid value blocks the run. */
function useFieldError(step: string, path: string): [string | null, (message: string | null) => void] {
  const key = paramErrorKey(step, path);
  const error = useFeatureSelectionStore((s) => s.paramErrors[key] ?? null);
  const setParamError = useFeatureSelectionStore((s) => s.setParamError);
  return [error, (message) => setParamError(key, message)];
}

function FieldError({ message }: { message: string | null }) {
  if (!message) return null;
  return (
    <p role="alert" className="text-[0.6875rem] text-[var(--destructive-text)]">
      {message}; not sent until fixed
    </p>
  );
}

/** Name, type, default, description and the overridden mark of one parameter. */
function FieldHeading({ info, overridden }: { info: ParamInfo; overridden: boolean }) {
  return (
    <div className="space-y-0.5">
      <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5 text-xs">
        <span className="font-medium text-[var(--text-secondary)] [overflow-wrap:anywhere]">
          {info.name}
          {info.required && <span className="text-[var(--destructive-text)]"> *</span>}
        </span>
        <span className="text-[var(--text-faint)]">
          {kindLabel(info)} · default {formatDefault(info)}
        </span>
        {overridden && (
          <span
            data-testid="fs-param-overridden"
            className="rounded border border-[var(--accent-text)] px-1 text-[0.625rem] font-semibold text-[var(--accent-text)]"
          >
            changed
          </span>
        )}
      </div>
      {info.description && (
        <p className="text-[0.6875rem] leading-snug text-[var(--text-muted)]">{info.description}</p>
      )}
    </div>
  );
}

/** What a text field shows when empty: what to enter, never a bare "default". */
function textPlaceholder(info: ParamInfo): string {
  if (info.required) return 'required: enter a value';
  if (info.default === null || info.default === undefined) {
    const named = namedValues(info);
    return named.length > 0 ? named.join(' / ') : 'none (leave empty)';
  }
  return String(info.default);
}

function TextControl({ step, path, info, value, onChange, disabled }: FieldProps) {
  const [draft, setDraft] = useState<string>(() => paramDisplayValue(info, value));
  const [error, setError] = useFieldError(step, path);
  const handleChange = (raw: string) => {
    setDraft(raw);
    const result = coerceParamValue(info, raw);
    if (result.ok) {
      setError(null);
      onChange(overrideOrUndefined(info, result.value));
    } else {
      // An input that does not parse is never sent: the override is dropped
      // and the error blocks the run until the input is fixed.
      setError(result.error);
      onChange(undefined);
    }
  };
  return (
    <>
      <input
        type="text"
        aria-label={`${step} ${path}`}
        aria-invalid={error ? true : undefined}
        className={INPUT_CLASS}
        value={draft}
        disabled={disabled}
        placeholder={textPlaceholder(info)}
        onChange={(e) => handleChange(e.target.value)}
      />
      <FieldError message={error} />
    </>
  );
}

function ChoiceControl({ step, path, info, value, onChange, disabled }: FieldProps) {
  const choices = info.choices ?? [];
  const fallback = typeof info.default === 'string' ? info.default : '';
  const current = typeof value === 'string' ? value : fallback;
  return (
    <select
      aria-label={`${step} ${path}`}
      className={INPUT_CLASS}
      value={current}
      disabled={disabled}
      onChange={(e) => onChange(e.target.value === '' ? undefined : overrideOrUndefined(info, e.target.value))}
    >
      {fallback === '' && <option value="">{info.required ? 'Choose...' : 'default (none)'}</option>}
      {choices.map((choice) => (
        <option key={choice} value={choice}>
          {choice}
          {choice === info.default ? ' (default)' : ''}
        </option>
      ))}
    </select>
  );
}

function BoolControl({ step, path, info, value, onChange, disabled }: FieldProps) {
  const checked = value !== undefined ? Boolean(value) : Boolean(info.default);
  return (
    <label className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
      <input
        type="checkbox"
        aria-label={`${step} ${path}`}
        checked={checked}
        disabled={disabled}
        onChange={(e) => onChange(overrideOrUndefined(info, e.target.checked))}
      />
      {checked ? 'yes' : 'no'}
    </label>
  );
}

interface SettingProps {
  step: string;
  path: string;
  setting: ObjectSetting;
  value: number | null | undefined;
  onChange: (value: number | null | undefined) => void;
  disabled: boolean;
}

function SettingControl({ step, path, setting, value, onChange, disabled }: SettingProps) {
  const shown = value !== undefined ? value : setting.default;
  const [draft, setDraft] = useState<string>(shown === null ? '' : String(shown));
  const [error, setError] = useFieldError(step, path);
  const handleChange = (raw: string) => {
    setDraft(raw);
    const result = coerceSetting(setting, raw);
    if (result.ok) {
      setError(null);
      onChange(result.value as number | null | undefined);
    } else {
      setError(result.error);
      onChange(undefined);
    }
  };
  return (
    <div className="space-y-1">
      <label className="block text-[0.6875rem] text-[var(--text-muted)]">
        {setting.name}
        <span className="ml-1 text-[var(--text-faint)]">
          {setting.description ? `${setting.description} · ` : ''}default {setting.default ?? 'none'}
        </span>
      </label>
      <input
        type="text"
        inputMode="decimal"
        aria-label={`${step} ${path}`}
        aria-invalid={error ? true : undefined}
        className={INPUT_CLASS}
        value={draft}
        disabled={disabled}
        placeholder={setting.default === null ? 'none' : String(setting.default)}
        onChange={(e) => handleChange(e.target.value)}
      />
      <FieldError message={error} />
    </div>
  );
}

/** An estimator or CV splitter: one of the server's allowlisted entries and its numeric settings. */
function EntryControl({ step, path, info, value, onChange, disabled }: FieldProps) {
  const clearParamErrorsUnder = useFeatureSelectionStore((s) => s.clearParamErrorsUnder);
  const key = entryKey(info.kind as 'estimator' | 'cv');
  const { id, params, option } = currentEntry(info, value);
  const emit = (nextId: string, nextParams: Record<string, number | null>) =>
    onChange(overrideOrUndefined(info, { [key]: nextId, params: nextParams }));
  return (
    <div className="space-y-2">
      <select
        aria-label={`${step} ${path}`}
        className={INPUT_CLASS}
        value={id}
        disabled={disabled}
        onChange={(e) => {
          clearParamErrorsUnder(paramErrorKey(step, path));
          emit(e.target.value, {});
        }}
      >
        {(info.options ?? []).map((o) => (
          <option key={o.id} value={o.id}>
            {o.label}
          </option>
        ))}
      </select>
      {option && option.params.length > 0 && (
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {option.params.map((setting) => (
            <SettingControl
              key={`${id}:${setting.name}`}
              step={step}
              path={`${path}.${setting.name}`}
              setting={setting}
              value={params[setting.name]}
              disabled={disabled}
              onChange={(next) => {
                const nextParams = { ...params };
                if (next === undefined) delete nextParams[setting.name];
                else nextParams[setting.name] = next;
                emit(id, nextParams);
              }}
            />
          ))}
        </div>
      )}
    </div>
  );
}

interface NestedStepProps {
  step: string;
  path: string;
  /** Step names the parameter accepts. */
  options: string[];
  /** Parameters the parameter's default sets for a nested step, by step name. */
  presets: Record<string, Record<string, unknown>>;
  value: NestedStepValue;
  onChange: (value: NestedStepValue) => void;
  disabled: boolean;
  label: string;
}

/** One nested selection step: which step, and its own parameters. */
function NestedStepEditor({ step, path, options, presets, value, onChange, disabled, label }: NestedStepProps) {
  const catalogue = useFeatureSelectionStore((s) => s.steps);
  const clearParamErrorsUnder = useFeatureSelectionStore((s) => s.clearParamErrorsUnder);
  const params = nestedStepParams(catalogue, value.step);
  return (
    <div className="space-y-2 rounded-md border border-[var(--border-primary)] p-2">
      <select
        aria-label={label}
        className={INPUT_CLASS}
        value={value.step}
        disabled={disabled}
        onChange={(e) => {
          clearParamErrorsUnder(paramErrorKey(step, path));
          onChange({ step: e.target.value, params: { ...(presets[e.target.value] ?? {}) } });
        }}
      >
        {options.map((name) => (
          <option key={name} value={name}>
            {name}
          </option>
        ))}
      </select>
      {params.length > 0 && (
        <details>
          <summary className="shell-hit inline-flex cursor-pointer select-none items-center text-[0.6875rem] text-[var(--accent-text)]">
            {value.step} parameters ({params.length})
          </summary>
          <div className="mt-2 grid grid-cols-1 gap-3 sm:grid-cols-2">
            {params.map((p) => (
              <ParamField
                key={`${value.step}:${p.name}`}
                step={step}
                path={`${path}.${p.name}`}
                info={p}
                value={value.params[p.name]}
                disabled={disabled}
                onChange={(next) => {
                  const nextParams = { ...value.params };
                  if (next === undefined) delete nextParams[p.name];
                  else nextParams[p.name] = next;
                  onChange({ step: value.step, params: nextParams });
                }}
              />
            ))}
          </div>
        </details>
      )}
    </div>
  );
}

function presetsOf(info: ParamInfo): Record<string, Record<string, unknown>> {
  const defaults = info.kind === 'step' ? [info.default] : (info.default as unknown[] | null) ?? [];
  const presets: Record<string, Record<string, unknown>> = {};
  for (const entry of defaults as Array<NestedStepValue | null>) {
    if (entry && typeof entry.step === 'string') presets[entry.step] = entry.params ?? {};
  }
  return presets;
}

function StepControl({ step, path, info, value, onChange, disabled }: FieldProps) {
  const options = (info.options ?? []).map((o) => o.id);
  return (
    <NestedStepEditor
      step={step}
      path={path}
      options={options}
      presets={presetsOf(info)}
      value={currentNestedStep(info, value)}
      disabled={disabled}
      label={`${step} ${path}`}
      onChange={(next) => onChange(overrideOrUndefined(info, next))}
    />
  );
}

function StepsControl({ step, path, info, value, onChange, disabled }: FieldProps) {
  const clearParamErrorsUnder = useFeatureSelectionStore((s) => s.clearParamErrorsUnder);
  const options = (info.options ?? []).map((o) => o.id);
  const presets = presetsOf(info);
  const list = currentNestedSteps(info, value);
  const emit = (next: NestedStepValue[]) => onChange(overrideOrUndefined(info, next));
  const unused = options.find((name) => !list.some((v) => v.step === name)) ?? options[0];
  return (
    <div className="space-y-2">
      {list.map((entry, index) => (
        // The list is edited in place, so the index is the entry's identity.
        <div key={`${index}:${list.length}`} className="space-y-1">
          <NestedStepEditor
            step={step}
            path={`${path}.${index}`}
            options={options}
            presets={presets}
            value={entry}
            disabled={disabled}
            label={`${step} ${path} ${index + 1}`}
            onChange={(next) => emit(list.map((v, i) => (i === index ? next : v)))}
          />
          {list.length > 1 && (
            <button
              type="button"
              disabled={disabled}
              className={LINK_CLASS}
              aria-label={`Remove ${path} ${index + 1} of ${step}`}
              onClick={() => {
                clearParamErrorsUnder(paramErrorKey(step, path));
                emit(list.filter((_, i) => i !== index));
              }}
            >
              Remove
            </button>
          )}
        </div>
      ))}
      {list.length < MAX_NESTED_STEPS && unused && (
        <button
          type="button"
          disabled={disabled}
          className={LINK_CLASS}
          aria-label={`Add a step to ${path} of ${step}`}
          onClick={() => emit([...list, { step: unused, params: { ...(presets[unused] ?? {}) } }])}
        >
          Add step
        </button>
      )}
    </div>
  );
}

/** One parameter: its heading and the control that fits its kind. */
function ParamField(props: FieldProps) {
  const { info, value } = props;
  let control: ReactNode;
  if (info.kind === 'bool') control = <BoolControl {...props} />;
  else if (info.kind === 'estimator' || info.kind === 'cv') control = <EntryControl {...props} />;
  else if (info.kind === 'step') control = <StepControl {...props} />;
  else if (info.kind === 'steps') control = <StepsControl {...props} />;
  else if (hasChoices(info)) control = <ChoiceControl {...props} />;
  else control = <TextControl {...props} />;
  const wide = info.kind === 'step' || info.kind === 'steps' || info.kind === 'estimator' || info.kind === 'cv';
  return (
    <div className={`min-w-0 space-y-1 ${wide ? 'sm:col-span-2' : ''}`} data-testid={`fs-param-${props.path}`}>
      <FieldHeading info={info} overridden={isOverridden(info, value)} />
      {control}
    </div>
  );
}

function ParamPanel({ step, params, disabled }: { step: string; params: ParamInfo[]; disabled: boolean }) {
  const selected = useFeatureSelectionStore((s) => s.selectedMethods.find((m) => m.step === step));
  const setMethodParam = useFeatureSelectionStore((s) => s.setMethodParam);
  const resetMethodParams = useFeatureSelectionStore((s) => s.resetMethodParams);
  // The epoch moves when the method's overrides are dropped; remounting the
  // fields makes their drafts re-read the defaults.
  const epoch = useFeatureSelectionStore((s) => s.paramEpochs[step] ?? 0);
  if (params.length === 0) {
    return <p className="text-xs text-[var(--text-muted)]">No parameters.</p>;
  }
  const overrides = selected ? Object.keys(selected.params).length : 0;
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {params.map((p) => (
          <ParamField
            key={`${step}:${p.name}:${epoch}`}
            step={step}
            path={p.name}
            info={p}
            value={selected?.params[p.name]}
            disabled={disabled}
            onChange={(value) => setMethodParam(step, p.name, value)}
          />
        ))}
      </div>
      {!selected && !disabled && (
        <p className="text-[0.6875rem] text-[var(--text-muted)]">Changing a parameter selects this method.</p>
      )}
      {overrides > 0 && (
        <button type="button" onClick={() => resetMethodParams(step)} className={LINK_CLASS}>
          Reset to defaults
        </button>
      )}
    </div>
  );
}

export function MethodPicker() {
  const steps = useFeatureSelectionStore((s) => s.steps);
  const stepsLoading = useFeatureSelectionStore((s) => s.stepsLoading);
  const stepsError = useFeatureSelectionStore((s) => s.stepsError);
  const selectedMethods = useFeatureSelectionStore((s) => s.selectedMethods);
  const toggleMethod = useFeatureSelectionStore((s) => s.toggleMethod);
  const removeMethod = useFeatureSelectionStore((s) => s.removeMethod);
  const clearMethods = useFeatureSelectionStore((s) => s.clearMethods);
  const groupColumn = useFeatureSelectionStore((s) => s.groupColumn);
  const setSteps = useFeatureSelectionStore((s) => s.setSteps);
  const setStepsLoading = useFeatureSelectionStore((s) => s.setStepsLoading);
  const setStepsError = useFeatureSelectionStore((s) => s.setStepsError);

  const [query, setQuery] = useState('');
  const [openParams, setOpenParams] = useState<ReadonlySet<string>>(new Set());
  // null until the user opens or closes a family: the first family is open then.
  const [chosenFamilies, setChosenFamilies] = useState<ReadonlySet<string> | null>(null);
  const familyRefs = useRef(new Map<string, HTMLElement>());

  useEffect(() => {
    if (steps.length > 0) return;
    let cancelled = false;
    setStepsLoading(true);
    getFeatureSelectionSteps()
      .then((rows) => {
        if (!cancelled) setSteps(rows);
      })
      .catch((err: unknown) => {
        if (!cancelled) setStepsError(err instanceof Error ? err.message : 'Could not load methods');
      });
    return () => {
      cancelled = true;
    };
    // Steps are fetched once; the store keeps them for the session.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const stepByName = useMemo(() => new Map(steps.map((s) => [s.step, s])), [steps]);
  const groups = useMemo(() => groupSteps(filterSteps(steps, query)), [steps, query]);
  const allGroups = useMemo(() => groupSteps(steps), [steps]);
  const atCap = selectedMethods.length >= MAX_METHODS;
  const selectedByStep = new Map(selectedMethods.map((m) => [m.step, m]));
  const open = openFamilies(groups, query, chosenFamilies);
  const starterNames = starterMethodNames(steps);
  const starterToAdd = starterMethodsToAdd(
    steps,
    selectedMethods.map((m) => m.step),
  );

  const setFamilyOpen = (family: string, isOpen: boolean) => {
    const next = new Set(openFamilies(groups, '', chosenFamilies));
    if (isOpen) next.add(family);
    else next.delete(family);
    setChosenFamilies(next);
  };

  /** Open a family and bring its heading into view (the chip row above the list). */
  const jumpToFamily = (family: string) => {
    setQuery('');
    const next = new Set(openFamilies(allGroups, '', chosenFamilies));
    next.add(family);
    setChosenFamilies(next);
    // After the render that opens it; scrollIntoView is absent in some test DOMs.
    requestAnimationFrame(() => familyRefs.current.get(family)?.scrollIntoView?.({ block: 'start', behavior: 'smooth' }));
  };

  const toggleParams = (step: string) =>
    setOpenParams((current) => {
      const next = new Set(current);
      if (next.has(step)) next.delete(step);
      else next.add(step);
      return next;
    });

  const renderRow = (s: StepInfo) => {
    const selected = selectedByStep.get(s.step);
    const isSelected = selected !== undefined;
    // A step that reads the group column runs once one is chosen under Column roles.
    const runnable = s.runnable || (Boolean(s.runnable_with_group_column) && Boolean(groupColumn));
    const disabled = !runnable || (!isSelected && atCap);
    const paramsOpen = openParams.has(s.step);
    const overrides = selected ? Object.keys(selected.params).length : 0;
    const checkboxId = `fs-method-${s.step}`;
    const params = editableParams(s.params);
    const panelId = `fs-params-${s.step}`;
    return (
      <li key={s.step} className="py-1.5">
        <div data-method-row className="flex items-start gap-2">
          <input
            id={checkboxId}
            type="checkbox"
            aria-label={`Select ${s.step}`}
            // A box that cannot be ticked must look it in both themes: the
            // dark theme draws an enabled and a disabled box alike.
            className="mt-0.5 disabled:cursor-not-allowed disabled:opacity-40"
            checked={isSelected}
            disabled={disabled}
            onChange={() => toggleMethod(s.step)}
          />
          <div className="min-w-0 flex-1">
            {/* The name and description toggle the method too: the label
                forwards its click to the checkbox, which stays the control. */}
            <label
              htmlFor={checkboxId}
              data-testid={`fs-method-label-${s.step}`}
              className={`flex flex-wrap items-center gap-2 ${disabled ? '' : 'cursor-pointer'}`}
            >
              <span
                data-testid={`fs-method-name-${s.step}`}
                className="min-w-0 text-xs font-medium text-[var(--text-primary)] [overflow-wrap:anywhere]"
              >
                {methodDisplayName(s.step)}
              </span>
              <code className="min-w-0 text-[0.6875rem] text-[var(--text-secondary)] [overflow-wrap:anywhere]">{s.step}</code>
              {s.role && <span className="text-[0.6875rem] text-[var(--text-muted)]">{s.role}</span>}
              {s.heavy && (
                <span className="rounded border border-[color-mix(in_srgb,var(--warning)_45%,transparent)] bg-[color-mix(in_srgb,var(--warning)_20%,transparent)] px-1.5 py-0.5 text-xs font-semibold text-[var(--on-surface)]">
                  heavy
                </span>
              )}
              {s.allowlist && (
                <span className="rounded border border-[var(--border-primary)] px-1.5 py-0.5 text-[0.625rem] text-[var(--text-muted)]">
                  allowlist
                </span>
              )}
            </label>
            {!runnable && (
              <p className="text-[0.6875rem] text-[var(--destructive-text)]">
                Not runnable{s.not_runnable_reason ? `: ${s.not_runnable_reason}` : ''}
              </p>
            )}
            {params.length > 0 && (
              <button
                type="button"
                aria-expanded={paramsOpen}
                aria-controls={panelId}
                aria-label={`Parameters of ${s.step}`}
                onClick={() => toggleParams(s.step)}
                className={LINK_CLASS}
              >
                {paramsOpen ? 'Hide parameters' : `Parameters (${params.length})`}
                {overrides > 0 && <span className="ml-1 font-semibold">· {overrides} changed</span>}
              </button>
            )}
          </div>
        </div>
        {paramsOpen && (
          <div
            id={panelId}
            className="ml-5 mt-2 rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] p-3"
          >
            <ParamPanel step={s.step} params={params} disabled={disabled} />
          </div>
        )}
      </li>
    );
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <input
          type="search"
          placeholder="Search methods, groups, roles..."
          aria-label="Search methods"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          className={`${INPUT_CLASS} max-w-sm`}
        />
        <span
          className={`text-xs ${atCap ? 'text-[var(--warning-text)]' : 'text-[var(--text-muted)]'}`}
        >
          {selectedMethods.length} / {MAX_METHODS} selected
        </span>
        {selectedMethods.length > 0 && (
          <button type="button" onClick={clearMethods} className={LINK_CLASS}>
            Clear selection
          </button>
        )}
      </div>

      {starterNames.length > 0 && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[var(--text-muted)]">
          <button
            type="button"
            data-testid="fs-starter-set"
            disabled={starterToAdd.length === 0}
            onClick={() => starterToAdd.forEach((step) => toggleMethod(step))}
            className="shell-btn-sm rounded-md border border-[var(--border-primary)] bg-[var(--bg-secondary)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] disabled:cursor-not-allowed disabled:opacity-50"
          >
            Select a common starting set
          </button>
          <span data-testid="fs-starter-set-note">
            {starterToAdd.length === 0 && !atCap ? 'Already selected: ' : 'Ticks '}
            {starterNames.join(', ')}. A quick first pass; none is a heavy method.
          </span>
        </div>
      )}

      {allGroups.length > 1 && (
        <nav aria-label="Method families" className="flex flex-wrap items-center gap-2">
          {allGroups.map((g) => (
            <button
              key={g.group}
              type="button"
              data-testid={`fs-family-chip-${g.group}`}
              onClick={() => jumpToFamily(g.group)}
              className="shell-hit rounded-full border border-[var(--border-primary)] px-2.5 py-1 text-[0.6875rem] text-[var(--text-secondary)] hover:border-[var(--accent-text)] hover:text-[var(--accent-text)]"
            >
              {g.group} <span className="text-[var(--text-muted)]">{g.steps.length}</span>
            </button>
          ))}
          <button type="button" onClick={() => setChosenFamilies(new Set(allGroups.map((g) => g.group)))} className={LINK_CLASS}>
            Expand all
          </button>
          <button type="button" onClick={() => setChosenFamilies(new Set())} className={LINK_CLASS}>
            Collapse all
          </button>
        </nav>
      )}

      {stepsLoading && <p className="text-sm text-[var(--text-muted)]">Loading methods...</p>}
      {stepsError && (
        <p className="text-sm text-[var(--destructive-text)]">Could not load methods: {stepsError}</p>
      )}

      {selectedMethods.length > 0 && (
        <section className="space-y-2 rounded-lg border border-[var(--border-primary)] bg-[var(--bg-secondary)] p-3">
          <h4 className="text-xs font-semibold uppercase tracking-wide text-[var(--text-muted)]">
            Selected
          </h4>
          {selectedMethods.map((m) => {
            const info = stepByName.get(m.step);
            const overrides = Object.entries(m.params);
            return (
              <div key={m.step} className="rounded-md border border-[var(--border-primary)] p-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex min-w-0 flex-wrap items-center gap-2">
                    <code className="min-w-0 text-xs text-[var(--text-primary)] [overflow-wrap:anywhere]">{m.step}</code>
                    {overrides.length > 0 && (
                      <span className="text-[0.625rem] text-[var(--accent-text)]">
                        {overrides.length} override{overrides.length === 1 ? '' : 's'}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-3">
                    {info && editableParams(info.params).length > 0 && (
                      <button
                        type="button"
                        onClick={() => {
                          // Show the method's row, with its parameters open.
                          setQuery(m.step);
                          setOpenParams((current) => new Set(current).add(m.step));
                        }}
                        className={LINK_CLASS}
                        aria-label={`Edit parameters of ${m.step}`}
                      >
                        Edit parameters
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => removeMethod(m.step)}
                      className="shell-hit inline-flex items-center text-xs text-[var(--text-muted)] hover:text-[var(--destructive-text)]"
                      aria-label={`Remove ${m.step}`}
                    >
                      Remove
                    </button>
                  </div>
                </div>
                {overrides.length > 0 && (
                  <p className="mt-1 text-[0.6875rem] text-[var(--text-muted)] [overflow-wrap:anywhere]">
                    {overrides.map(([name, value]) => overrideText(name, value)).join(', ')}
                  </p>
                )}
              </div>
            );
          })}
        </section>
      )}

      {/* No inner scroll box: the families sit in the page's own scroll. */}
      <div data-testid="fs-method-catalogue" className="space-y-2">
        {!stepsLoading && groups.length === 0 && steps.length > 0 && (
          <p className="text-sm text-[var(--text-muted)]">No methods match "{query}".</p>
        )}
        {groups.map((g) => {
          const isOpen = open.has(g.group);
          const note = familyNote(g.group);
          const nSelected = g.steps.filter((s) => selectedByStep.has(s.step)).length;
          const listId = `fs-family-${g.group.replace(/[^A-Za-z0-9]+/g, '-')}`;
          return (
            <section
              key={g.group}
              ref={(el) => {
                if (el) familyRefs.current.set(g.group, el);
                else familyRefs.current.delete(g.group);
              }}
              data-testid={`fs-family-${g.group}`}
              className="scroll-mt-4 rounded-lg border border-[var(--border-primary)]"
            >
              <button
                type="button"
                aria-expanded={isOpen}
                aria-controls={listId}
                onClick={() => setFamilyOpen(g.group, !isOpen)}
                className="shell-hit flex w-full flex-wrap items-baseline gap-x-2 gap-y-0.5 px-3 py-2 text-left"
              >
                <span aria-hidden="true" className="text-xs text-[var(--text-muted)]">
                  {isOpen ? '\u25be' : '\u25b8'}
                </span>
                <span className="text-xs font-semibold uppercase tracking-wide text-[var(--text-secondary)]">
                  {g.group}
                </span>
                <span className="text-xs text-[var(--text-muted)]">
                  ({g.steps.length}
                  {nSelected > 0 ? `, ${nSelected} selected` : ''})
                </span>
                {note && <span className="text-[0.6875rem] text-[var(--text-muted)]">{note}</span>}
              </button>
              {isOpen && (
                <ul id={listId} className="divide-y divide-[var(--border-primary)] px-3 pb-2">
                  {g.steps.map(renderRow)}
                </ul>
              )}
            </section>
          );
        })}
      </div>
    </div>
  );
}

export default MethodPicker;
