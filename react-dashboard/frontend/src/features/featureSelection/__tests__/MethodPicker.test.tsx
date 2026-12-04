import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { ParamInfo, StepInfo } from '../../../api/featureSelection';
import { MethodPicker } from '../MethodPicker';
import { useFeatureSelectionStore } from '../featureSelectionStore';
import {
  MAX_METHODS,
  STARTER_METHODS,
  buildRunRequest,
  coerceParamValue,
  coerceSetting,
  editableParams,
  formatDefault,
  isOverridden,
  kindLabel,
  methodDisplayName,
  openFamilies,
  overrideText,
  starterMethodsToAdd,
  validateRunInput,
} from '../helpers';

function param(partial: Partial<ParamInfo> & Pick<ParamInfo, 'name' | 'kind'>): ParamInfo {
  return { default: null, required: false, description: null, choices: null, options: null, ...partial };
}

function step(name: string, params: ParamInfo[], extra: Partial<StepInfo> = {}): StepInfo {
  return {
    step: name,
    group: 'filters',
    role: `what ${name} does`,
    needs_outcome: true,
    allowlist: false,
    runnable: true,
    not_runnable_reason: null,
    params,
    heavy: false,
    ...extra,
  };
}

const FOREST_SETTINGS = [
  { name: 'n_estimators', kind: 'int' as const, default: 100, minimum: 1, exclusive_minimum: false, maximum: 5000, nullable: false, description: 'Trees' },
  { name: 'max_depth', kind: 'int' as const, default: null, minimum: 1, exclusive_minimum: false, maximum: null, nullable: true, description: 'Tree depth' },
];
const RIDGE_SETTINGS = [
  { name: 'alpha', kind: 'float' as const, default: 1, minimum: 0, exclusive_minimum: false, maximum: null, nullable: false, description: 'L2 penalty' },
];
const SPLIT_SETTINGS = [
  { name: 'n_splits', kind: 'int' as const, default: 5, minimum: 2, exclusive_minimum: false, maximum: 50, nullable: false, description: 'Folds' },
];

const CORR = step('step_select_corr', [
  param({ name: 'threshold', kind: 'float', default: 0.9, description: 'Correlation threshold.' }),
  param({ name: 'method', kind: 'str', default: 'multicollinearity', choices: ['multicollinearity', 'outcome'], description: 'Selection method' }),
  param({ name: 'label', kind: 'str', default: null, description: 'Free text.' }),
  param({ name: 'id', kind: 'str', default: null }),
  param({ name: 'skip', kind: 'bool', default: false }),
]);
const VIF = step('step_vif', [param({ name: 'threshold', kind: 'float', default: 10, description: 'VIF threshold.' })]);
const LASSO = step('step_select_lasso', [param({ name: 'top_n', kind: 'int', default: null })]);
const PERMUTATION = step('step_select_permutation', [
  param({
    name: 'model',
    kind: 'estimator',
    default: { estimator: 'random_forest', params: {} },
    description: 'Regressor whose permutation importance ranks the columns.',
    options: [
      { id: 'random_forest', label: 'Random forest', params: FOREST_SETTINGS },
      { id: 'ridge', label: 'Ridge', params: RIDGE_SETTINGS },
    ],
  }),
  param({ name: 'n_repeats', kind: 'int', default: 10 }),
]);
const TS_CV = step('step_select_ts_cv', [
  param({
    name: 'cv',
    kind: 'cv',
    default: { splitter: 'time_series_split', params: {} },
    options: [
      { id: 'time_series_split', label: 'Time-series split', params: SPLIT_SETTINGS },
      { id: 'k_fold', label: 'K-fold', params: SPLIT_SETTINGS },
    ],
  }),
]);
const NESTED_OPTIONS = ['step_vif', 'step_select_corr', 'step_select_lasso'].map((id) => ({ id, label: id, params: [] }));
const TWO_STAGE = step('step_select_two_stage', [
  param({ name: 'first', kind: 'step', default: { step: 'step_vif', params: {} }, options: NESTED_OPTIONS }),
  param({ name: 'second', kind: 'step', default: { step: 'step_select_lasso', params: {} }, options: NESTED_OPTIONS }),
]);
const AGGREGATOR = step('step_select_aggregator', [
  param({
    name: 'steps',
    kind: 'steps',
    default: [
      { step: 'step_select_lasso', params: {} },
      { step: 'step_vif', params: {} },
    ],
    options: NESTED_OPTIONS,
  }),
]);
const BLOCKED = step('step_select_knockoff', [param({ name: 'fdr', kind: 'float', default: 0.1 })], {
  runnable: false,
  not_runnable_reason: "needs the optional package 'knockpy', which is not installed",
});
const CATALOGUE = [CORR, VIF, LASSO, PERMUTATION, TS_CV, TWO_STAGE, AGGREGATOR, BLOCKED];

const store = useFeatureSelectionStore;
const selected = () => store.getState().selectedMethods;
const openParams = (name: string) => fireEvent.click(screen.getByRole('button', { name: `Parameters of ${name}` }));
const field = (path: string) => screen.getByTestId(`fs-param-${path}`);
const input = (label: string) => screen.getByLabelText(label) as HTMLInputElement | HTMLSelectElement;

function runRequest() {
  const s = store.getState();
  const runInput = {
    fileId: 'f1',
    outcome: 'y',
    dateColumn: null,
    groupColumn: null,
    methods: s.selectedMethods,
    steps: s.steps,
    paramErrors: s.paramErrors,
  };
  return { errors: validateRunInput(runInput), request: buildRunRequest(runInput) };
}

describe('MethodPicker parameters', () => {
  beforeEach(() => {
    store.getState().resetAll();
    store.setState({ steps: CATALOGUE, stepsLoading: false, stepsError: null, paramErrors: {}, paramEpochs: {} });
  });
  afterEach(cleanup);

  it('offers a Parameters disclosure on every catalogue row that has parameters, selected or not', () => {
    render(<MethodPicker />);
    for (const s of CATALOGUE) {
      const button = screen.getByRole('button', { name: `Parameters of ${s.step}` });
      expect(button).toHaveAttribute('aria-expanded', 'false');
      // skip and id are recipe bookkeeping and are not offered.
      expect(button).toHaveTextContent(`Parameters (${editableParams(s.params).length})`);
    }
    expect(selected()).toEqual([]);
  });

  it('shows each parameter with its type, default, description and choices on an unselected row', () => {
    render(<MethodPicker />);
    openParams('step_select_corr');
    expect(selected()).toEqual([]);
    const threshold = field('threshold');
    expect(threshold).toHaveTextContent('threshold');
    expect(threshold).toHaveTextContent('number · default 0.9');
    expect(threshold).toHaveTextContent('Correlation threshold.');
    const method = field('method');
    expect(method).toHaveTextContent('choice · default "multicollinearity"');
    expect(method).toHaveTextContent('Selection method');
    expect(field('label')).toHaveTextContent('text · default none');
    // skip would make the method fail (a skipped step is never baked) and id is a label.
    expect(screen.queryByTestId('fs-param-id')).toBeNull();
    expect(screen.queryByTestId('fs-param-skip')).toBeNull();
    expect(screen.getByText('Changing a parameter selects this method.')).toBeInTheDocument();
  });

  it('renders an enumerated string as a select of its values, and a free string as text', () => {
    render(<MethodPicker />);
    openParams('step_select_corr');
    const method = input('step_select_corr method') as HTMLSelectElement;
    expect(method.tagName).toBe('SELECT');
    expect(Array.from(method.options).map((o) => o.value)).toEqual(['multicollinearity', 'outcome']);
    expect(method.value).toBe('multicollinearity');
    expect(Array.from(method.options)[0]).toHaveTextContent('multicollinearity (default)');
    const label = input('step_select_corr label');
    expect(label.tagName).toBe('INPUT');
    expect(label).toHaveAttribute('type', 'text');
    expect(label).toHaveAttribute('placeholder', 'none (leave empty)');
  });

  it('selects an unselected method when one of its parameters is edited, marks the override and sends it', () => {
    render(<MethodPicker />);
    openParams('step_select_corr');
    expect(within(field('method')).queryByTestId('fs-param-overridden')).toBeNull();
    fireEvent.change(input('step_select_corr method'), { target: { value: 'outcome' } });
    expect(selected()).toEqual([{ step: 'step_select_corr', params: { method: 'outcome' } }]);
    expect(screen.getByLabelText('Select step_select_corr')).toBeChecked();
    expect(within(field('method')).getByTestId('fs-param-overridden')).toHaveTextContent('changed');
    expect(within(field('threshold')).queryByTestId('fs-param-overridden')).toBeNull();

    fireEvent.change(input('step_select_corr threshold'), { target: { value: '0.5' } });
    expect(within(field('threshold')).getByTestId('fs-param-overridden')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Parameters of step_select_corr' })).toHaveTextContent('2 changed');
    // The selected list names the overrides.
    expect(screen.getByText('method="outcome", threshold=0.5')).toBeInTheDocument();

    const { errors, request } = runRequest();
    expect(errors).toEqual([]);
    expect(request.methods).toEqual([{ step: 'step_select_corr', params: { method: 'outcome', threshold: 0.5 } }]);
  });

  it('drops the override when a value is set back to its default', () => {
    render(<MethodPicker />);
    openParams('step_select_corr');
    fireEvent.change(input('step_select_corr method'), { target: { value: 'outcome' } });
    fireEvent.change(input('step_select_corr method'), { target: { value: 'multicollinearity' } });
    expect(selected()).toEqual([{ step: 'step_select_corr', params: {} }]);
    expect(within(field('method')).queryByTestId('fs-param-overridden')).toBeNull();
    fireEvent.change(input('step_select_corr threshold'), { target: { value: '0.9' } });
    expect(selected()[0].params).toEqual({});
  });

  it('shows a message for invalid input, does not send it and refuses the run until it is fixed', () => {
    render(<MethodPicker />);
    openParams('step_select_corr');
    fireEvent.change(input('step_select_corr threshold'), { target: { value: '0.5' } });
    fireEvent.change(input('step_select_corr threshold'), { target: { value: 'abc' } });
    expect(within(field('threshold')).getByRole('alert')).toHaveTextContent('threshold must be a number');
    expect(input('step_select_corr threshold')).toHaveAttribute('aria-invalid', 'true');
    // Neither the invalid text nor the earlier valid value is sent.
    expect(selected()[0].params).toEqual({});
    let run = runRequest();
    expect(run.errors).toEqual(['step_select_corr: threshold must be a number.']);
    expect(run.request.methods[0].params).toEqual({});

    fireEvent.change(input('step_select_corr threshold'), { target: { value: '0.4' } });
    expect(within(field('threshold')).queryByRole('alert')).toBeNull();
    run = runRequest();
    expect(run.errors).toEqual([]);
    expect(run.request.methods[0].params).toEqual({ threshold: 0.4 });
  });

  it('forgets the errors and overrides of a method that is deselected', () => {
    render(<MethodPicker />);
    openParams('step_select_corr');
    fireEvent.change(input('step_select_corr method'), { target: { value: 'outcome' } });
    fireEvent.change(input('step_select_corr threshold'), { target: { value: 'x' } });
    expect(Object.keys(store.getState().paramErrors)).toEqual(['step_select_corr:threshold']);
    fireEvent.click(screen.getByLabelText('Select step_select_corr'));
    expect(selected()).toEqual([]);
    expect(store.getState().paramErrors).toEqual({});
    // The open panel re-reads the defaults.
    expect((input('step_select_corr threshold') as HTMLInputElement).value).toBe('0.9');
    expect((input('step_select_corr method') as HTMLSelectElement).value).toBe('multicollinearity');
  });

  it('toggles a method from its name and from its description, with the checkbox as the control', () => {
    render(<MethodPicker />);
    const checkbox = screen.getByLabelText('Select step_vif') as HTMLInputElement;
    const label = screen.getByTestId('fs-method-label-step_vif');
    expect(label.tagName).toBe('LABEL');
    expect(label).toHaveAttribute('for', checkbox.id);
    fireEvent.click(within(label).getByText('step_vif'));
    expect(checkbox).toBeChecked();
    expect(selected().map((m) => m.step)).toEqual(['step_vif']);
    fireEvent.click(within(label).getByText('what step_vif does'));
    expect(checkbox).not.toBeChecked();
    expect(selected()).toEqual([]);
    fireEvent.click(checkbox);
    expect(selected().map((m) => m.step)).toEqual(['step_vif']);
  });

  it('keeps a step that cannot run unselectable from its name and its parameters', () => {
    render(<MethodPicker />);
    fireEvent.click(within(screen.getByTestId('fs-method-label-step_select_knockoff')).getByText('step_select_knockoff'));
    expect(selected()).toEqual([]);
    expect(screen.getByText(/Not runnable: needs the optional package 'knockpy'/)).toBeInTheDocument();
    openParams('step_select_knockoff');
    expect(input('step_select_knockoff fdr')).toBeDisabled();
  });

  it('offers a step that reads the group column only once a group column is chosen', () => {
    const grouped = step('step_select_grouped', [], {
      runnable: false,
      not_runnable_reason: 'needs a group column: choose one under Column roles',
      runnable_with_group_column: true,
    });
    store.setState({ steps: [...CATALOGUE, grouped] });
    const { unmount } = render(<MethodPicker />);
    const name = () =>
      within(screen.getByTestId('fs-method-label-step_select_grouped')).getByText('step_select_grouped');
    expect(screen.getByText(/Not runnable: needs a group column/)).toBeInTheDocument();
    fireEvent.click(name());
    expect(selected()).toEqual([]);
    unmount();

    store.setState({ groupColumn: 'region' });
    render(<MethodPicker />);
    expect(screen.queryByText(/Not runnable: needs a group column/)).not.toBeInTheDocument();
    fireEvent.click(name());
    expect(selected().map((m) => m.step)).toEqual(['step_select_grouped']);
  });

  it('does not select a 26th method by editing its parameter', () => {
    const many = Array.from({ length: MAX_METHODS }, (_, i) => ({ step: `step_filler_${i}`, params: {} }));
    store.setState({ selectedMethods: many });
    render(<MethodPicker />);
    openParams('step_vif');
    expect(input('step_vif threshold')).toBeDisabled();
    store.getState().setMethodParam('step_vif', 'threshold', 5);
    expect(selected()).toHaveLength(MAX_METHODS);
  });
});

describe('MethodPicker object parameters', () => {
  beforeEach(() => {
    store.getState().resetAll();
    store.setState({ steps: CATALOGUE, stepsLoading: false, stepsError: null, paramErrors: {}, paramEpochs: {} });
  });
  afterEach(cleanup);

  it('renders an estimator as a select of the allowlisted entries with their numeric settings', () => {
    render(<MethodPicker />);
    openParams('step_select_permutation');
    expect(field('model')).toHaveTextContent('estimator · default random_forest');
    const model = input('step_select_permutation model') as HTMLSelectElement;
    expect(Array.from(model.options).map((o) => [o.value, o.textContent])).toEqual([
      ['random_forest', 'Random forest'],
      ['ridge', 'Ridge'],
    ]);
    expect((input('step_select_permutation model.n_estimators') as HTMLInputElement).value).toBe('100');
    expect((input('step_select_permutation model.max_depth') as HTMLInputElement).value).toBe('');
    expect(selected()).toEqual([]);
  });

  it('serialises a changed estimator setting, another estimator and an invalid setting', () => {
    render(<MethodPicker />);
    openParams('step_select_permutation');
    fireEvent.change(input('step_select_permutation model.n_estimators'), { target: { value: '40' } });
    expect(selected()).toEqual([
      { step: 'step_select_permutation', params: { model: { estimator: 'random_forest', params: { n_estimators: 40 } } } },
    ]);
    expect(within(field('model')).getByTestId('fs-param-overridden')).toBeInTheDocument();

    fireEvent.change(input('step_select_permutation model.n_estimators'), { target: { value: '0' } });
    expect(within(field('model')).getByRole('alert')).toHaveTextContent('n_estimators must be at least 1');
    expect(selected()[0].params).toEqual({});
    expect(runRequest().errors).toEqual(['step_select_permutation: n_estimators must be at least 1.']);

    fireEvent.change(input('step_select_permutation model'), { target: { value: 'ridge' } });
    expect(runRequest().errors).toEqual([]);
    expect((input('step_select_permutation model.alpha') as HTMLInputElement).value).toBe('1');
    fireEvent.change(input('step_select_permutation model.alpha'), { target: { value: '0.25' } });
    expect(runRequest().request.methods).toEqual([
      { step: 'step_select_permutation', params: { model: { estimator: 'ridge', params: { alpha: 0.25 } } } },
    ]);
    expect(screen.getByText('model=ridge')).toBeInTheDocument();
  });

  it('renders and serialises a CV splitter', () => {
    render(<MethodPicker />);
    openParams('step_select_ts_cv');
    expect(field('cv')).toHaveTextContent('CV splitter · default time_series_split');
    fireEvent.change(input('step_select_ts_cv cv'), { target: { value: 'k_fold' } });
    fireEvent.change(input('step_select_ts_cv cv.n_splits'), { target: { value: '3' } });
    expect(runRequest().request.methods).toEqual([
      { step: 'step_select_ts_cv', params: { cv: { splitter: 'k_fold', params: { n_splits: 3 } } } },
    ]);
    fireEvent.change(input('step_select_ts_cv cv.n_splits'), { target: { value: '1' } });
    expect(runRequest().errors).toEqual(['step_select_ts_cv: n_splits must be at least 2.']);
  });

  it('renders a nested step with its own parameters and serialises both', () => {
    render(<MethodPicker />);
    openParams('step_select_two_stage');
    expect(field('first')).toHaveTextContent('selection step · default step_vif');
    const first = input('step_select_two_stage first') as HTMLSelectElement;
    expect(Array.from(first.options).map((o) => o.value)).toEqual(['step_vif', 'step_select_corr', 'step_select_lasso']);
    expect(first.value).toBe('step_vif');
    // The nested step's own parameters, from the catalogue.
    fireEvent.change(input('step_select_two_stage first.threshold'), { target: { value: '5' } });
    expect(selected()).toEqual([
      { step: 'step_select_two_stage', params: { first: { step: 'step_vif', params: { threshold: 5 } } } },
    ]);
    fireEvent.change(first, { target: { value: 'step_select_corr' } });
    fireEvent.change(input('step_select_two_stage first.method'), { target: { value: 'outcome' } });
    fireEvent.change(input('step_select_two_stage second.top_n'), { target: { value: '3' } });
    const { errors, request } = runRequest();
    expect(errors).toEqual([]);
    expect(request.methods).toEqual([
      {
        step: 'step_select_two_stage',
        params: {
          first: { step: 'step_select_corr', params: { method: 'outcome' } },
          second: { step: 'step_select_lasso', params: { top_n: 3 } },
        },
      },
    ]);
  });

  it('renders a list of nested steps that can grow, shrink and be edited', () => {
    render(<MethodPicker />);
    openParams('step_select_aggregator');
    expect(field('steps')).toHaveTextContent('selection steps · default step_select_lasso, step_vif');
    expect((input('step_select_aggregator steps 1') as HTMLSelectElement).value).toBe('step_select_lasso');
    expect((input('step_select_aggregator steps 2') as HTMLSelectElement).value).toBe('step_vif');
    fireEvent.click(screen.getByRole('button', { name: 'Add a step to steps of step_select_aggregator' }));
    expect((input('step_select_aggregator steps 3') as HTMLSelectElement).value).toBe('step_select_corr');
    fireEvent.change(input('step_select_aggregator steps.2.threshold'), { target: { value: '0.5' } });
    fireEvent.click(screen.getByRole('button', { name: 'Remove steps 1 of step_select_aggregator' }));
    expect(runRequest().request.methods).toEqual([
      {
        step: 'step_select_aggregator',
        params: {
          steps: [
            { step: 'step_vif', params: {} },
            { step: 'step_select_corr', params: { threshold: 0.5 } },
          ],
        },
      },
    ]);
    expect(screen.getByText('steps=[step_vif, step_select_corr]')).toBeInTheDocument();
  });
});

describe('parameter helpers', () => {
  it('names kinds and defaults', () => {
    expect(kindLabel(param({ name: 'a', kind: 'int' }))).toBe('whole number');
    expect(kindLabel(param({ name: 'a', kind: 'str', choices: ['x', 'y'] }))).toBe('choice');
    expect(kindLabel(param({ name: 'a', kind: 'str' }))).toBe('text');
    expect(formatDefault(param({ name: 'a', kind: 'int', required: true }))).toBe('required');
    expect(formatDefault(param({ name: 'a', kind: 'list', default: [1, 2] }))).toBe('[1,2]');
    expect(formatDefault(param({ name: 'a', kind: 'cv', default: { splitter: 'k_fold', params: {} } }))).toBe('k_fold');
  });

  it('treats a value equal to the default as not overridden, whatever the key order', () => {
    const info = param({ name: 'model', kind: 'estimator', default: { estimator: 'ridge', params: {} } });
    expect(isOverridden(info, undefined)).toBe(false);
    expect(isOverridden(info, { params: {}, estimator: 'ridge' })).toBe(false);
    expect(isOverridden(info, { estimator: 'ridge', params: { alpha: 2 } })).toBe(true);
    expect(isOverridden(param({ name: 'n', kind: 'int', default: null }), null)).toBe(false);
  });

  it('checks numeric settings against their bounds', () => {
    const [trees, depth] = FOREST_SETTINGS;
    expect(coerceSetting(trees, '50')).toEqual({ ok: true, value: 50 });
    expect(coerceSetting(trees, '100')).toEqual({ ok: true, value: undefined });
    expect(coerceSetting(trees, '')).toEqual({ ok: true, value: undefined });
    expect(coerceSetting(trees, '2.5')).toEqual({ ok: false, error: 'n_estimators must be a whole number' });
    expect(coerceSetting(trees, '9000')).toEqual({ ok: false, error: 'n_estimators must be at most 5000' });
    expect(coerceSetting(trees, 'ten')).toEqual({ ok: false, error: 'n_estimators must be a number' });
    expect(coerceSetting(depth, '')).toEqual({ ok: true, value: undefined });
    expect(coerceSetting(depth, '4')).toEqual({ ok: true, value: 4 });
    const rate = { ...RIDGE_SETTINGS[0], name: 'learning_rate', exclusive_minimum: true };
    expect(coerceSetting(rate, '0')).toEqual({ ok: false, error: 'learning_rate must be above 0' });
  });

  it('summarises overrides', () => {
    expect(overrideText('threshold', 5)).toBe('threshold=5');
    expect(overrideText('method', 'ts')).toBe('method="ts"');
    expect(overrideText('columns', ['a', 'b'])).toBe('columns=["a","b"]');
    expect(overrideText('first', { step: 'step_vif', params: {} })).toBe('first=step_vif');
  });
});

describe('parameter editor details', () => {
  beforeEach(() => {
    useFeatureSelectionStore.getState().resetAll();
  });
  afterEach(cleanup);

  it('says what to enter in a required text parameter instead of "default"', () => {
    const forModel = step('step_select_for_model', [
      param({ name: 'model_type', kind: 'str', default: null, required: true }),
    ]);
    useFeatureSelectionStore.setState({ steps: [forModel], stepsLoading: false, stepsError: null });
    render(<MethodPicker />);
    fireEvent.click(screen.getByRole('button', { name: 'Parameters of step_select_for_model' }));
    expect(screen.getByLabelText('step_select_for_model model_type')).toHaveAttribute(
      'placeholder',
      'required: enter a value',
    );
  });

  it('greys out the checkbox of a method that cannot run', () => {
    useFeatureSelectionStore.setState({ steps: [BLOCKED], stepsLoading: false, stepsError: null });
    render(<MethodPicker />);
    const box = screen.getByLabelText('Select step_select_knockoff');
    expect(box).toBeDisabled();
    expect(box.className).toContain('disabled:opacity-40');
  });

  it('accepts the named values of a number parameter as text, and numbers as numbers', () => {
    const threshold = param({ name: 'threshold', kind: 'float', default: 'mean', choices: ['mean', 'median'] });
    expect(coerceParamValue(threshold, 'median')).toEqual({ ok: true, value: 'median' });
    expect(coerceParamValue(threshold, 'mean')).toEqual({ ok: true, value: 'mean' });
    expect(coerceParamValue(threshold, '0.5')).toEqual({ ok: true, value: 0.5 });
    expect(coerceParamValue(threshold, 'max')).toEqual({
      ok: false,
      error: 'threshold must be a number or one of "mean", "median"',
    });
    const blockSize = param({ name: 'block_size', kind: 'int', default: 'auto' });
    expect(coerceParamValue(blockSize, 'auto')).toEqual({ ok: true, value: 'auto' });
    expect(coerceParamValue(blockSize, '12')).toEqual({ ok: true, value: 12 });
    expect(coerceParamValue(blockSize, 'x')).toEqual({ ok: false, error: 'block_size must be an integer or one of "auto"' });
  });
});

describe('MethodPicker catalogue', () => {
  const ZV = step('step_zv', [], { group: 'Unsupervised filters' });
  const VIF_U = { ...VIF, group: 'Unsupervised filters' };
  const CORR_S = { ...CORR, group: 'Supervised filters' };
  const LASSO_E = { ...LASSO, group: 'Embedded and search' };
  const RF = step('step_filter_rf_importance', [], { group: 'Supervised filters' });
  const GRANGER = step('step_select_granger', [], { group: 'Time series and causal' });
  const FAMILIES = [ZV, VIF_U, CORR_S, RF, LASSO_E, GRANGER, { ...BLOCKED, group: 'Importance and wrappers' }];

  beforeEach(() => {
    store.getState().resetAll();
    store.setState({ steps: FAMILIES, stepsLoading: false, stepsError: null, paramErrors: {}, paramEpochs: {} });
  });
  afterEach(cleanup);

  it('has no inner scroll box: the families sit in the page scroll', () => {
    render(<MethodPicker />);
    const catalogue = screen.getByTestId('fs-method-catalogue');
    expect(catalogue.className).not.toMatch(/max-h-|overflow-y-auto/);
    expect(catalogue.querySelector('[class*="max-h-"]')).toBeNull();
  });

  it('opens the first family only, and lets a family be opened and closed', () => {
    render(<MethodPicker />);
    // Families sort by name: "Embedded and search" comes first.
    expect(screen.getByLabelText('Select step_select_lasso')).toBeInTheDocument();
    expect(screen.queryByLabelText('Select step_zv')).toBeNull();
    const heading = within(screen.getByTestId('fs-family-Unsupervised filters')).getByRole('button', { expanded: false });
    expect(heading).toHaveTextContent('Unsupervised filters');
    expect(heading).toHaveTextContent('(2)');
    expect(heading).toHaveTextContent('no outcome needed');
    fireEvent.click(heading);
    expect(screen.getByLabelText('Select step_zv')).toBeInTheDocument();
    fireEvent.click(heading);
    expect(screen.queryByLabelText('Select step_zv')).toBeNull();
  });

  it('opens every family with a match while searching, by step name or plain name', () => {
    render(<MethodPicker />);
    fireEvent.change(screen.getByLabelText('Search methods'), { target: { value: 'granger' } });
    expect(screen.getByLabelText('Select step_select_granger')).toBeInTheDocument();
    // "Random forest importance" is the plain name of step_filter_rf_importance.
    fireEvent.change(screen.getByLabelText('Search methods'), { target: { value: 'random forest' } });
    expect(screen.getByLabelText('Select step_filter_rf_importance')).toBeInTheDocument();
    expect(screen.queryByLabelText('Select step_select_granger')).toBeNull();
  });

  it('shows a plain-language name beside each step name', () => {
    render(<MethodPicker />);
    expect(screen.getByTestId('fs-method-name-step_select_lasso')).toHaveTextContent('Lasso');
    const label = screen.getByTestId('fs-method-label-step_select_lasso');
    expect(within(label).getByText('step_select_lasso')).toBeInTheDocument();
    expect(methodDisplayName('step_vif')).toBe('Variance inflation factor (VIF)');
    // A step with no curated name still reads as words.
    expect(methodDisplayName('step_select_new_thing')).toBe('New thing');
    expect(methodDisplayName('step_filter_odd')).toBe('Odd');
  });

  it('a family chip opens that family; Expand all and Collapse all do what they say', () => {
    render(<MethodPicker />);
    fireEvent.click(screen.getByTestId('fs-family-chip-Time series and causal'));
    expect(screen.getByLabelText('Select step_select_granger')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Collapse all' }));
    expect(screen.queryByLabelText('Select step_select_granger')).toBeNull();
    expect(screen.queryByLabelText('Select step_select_lasso')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Expand all' }));
    expect(screen.getByLabelText('Select step_zv')).toBeInTheDocument();
  });

  it('the starting set ticks the short runnable list once and says what it ticks', () => {
    render(<MethodPicker />);
    expect(screen.getByTestId('fs-starter-set-note')).toHaveTextContent(
      'Ticks Zero-variance filter, Variance inflation factor (VIF), Correlation filter, Lasso, Random forest importance.',
    );
    fireEvent.click(screen.getByTestId('fs-starter-set'));
    expect(selected().map((m) => m.step)).toEqual([...STARTER_METHODS]);
    expect(screen.getByTestId('fs-starter-set')).toBeDisabled();
    // The family headings count what is selected inside them.
    expect(screen.getByTestId('fs-family-Unsupervised filters')).toHaveTextContent('2 selected');
  });

  it('the starting set skips methods that cannot run, are selected already, or do not fit under the cap', () => {
    const blockedLasso = { ...LASSO_E, runnable: false };
    const catalogue = [ZV, VIF_U, CORR_S, RF, blockedLasso];
    expect(starterMethodsToAdd(catalogue, ['step_vif'])).toEqual(['step_zv', 'step_select_corr', 'step_filter_rf_importance']);
    expect(starterMethodsToAdd(catalogue, [], 2)).toEqual(['step_zv', 'step_vif']);
    const full = Array.from({ length: MAX_METHODS }, (_, i) => `m${i}`);
    expect(starterMethodsToAdd(catalogue, full)).toEqual([]);
  });

  it('family helpers: default, user set and search', () => {
    const groups = [
      { group: 'A', steps: [] },
      { group: 'B', steps: [] },
    ];
    expect([...openFamilies(groups, '', null)]).toEqual(['A']);
    expect([...openFamilies(groups, '', new Set(['B']))]).toEqual(['B']);
    expect([...openFamilies(groups, 'x', new Set())]).toEqual(['A', 'B']);
  });
});
