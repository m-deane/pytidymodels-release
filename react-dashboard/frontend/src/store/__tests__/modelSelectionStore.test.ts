import { beforeEach, describe, expect, it } from 'vitest';

import {
  readSelectionParams,
  selectedKeyFor,
  selectionSearch,
  useModelSelectionStore,
  viewFor,
  writeSelectionToUrl,
} from '../modelSelectionStore';

const DETAILS_VIEWS = ['forecast', 'residuals', 'coefficients'] as const;
const EXPLAIN_VIEWS = ['shap', 'relationships', 'story'] as const;

beforeEach(() => {
  useModelSelectionStore.setState({ byRun: {}, views: {}, url: { modelKey: null, view: null } });
  window.history.replaceState(null, '', '/dashboard/details');
});

describe('query string', () => {
  it('reads model, group and view', () => {
    expect(readSelectionParams('?model=formula_1_arima_reg&view=residuals')).toEqual({
      modelKey: 'formula_1_arima_reg',
      view: 'residuals',
    });
    expect(readSelectionParams('?model=m&group=Norway')).toEqual({ modelKey: 'm::Norway', view: null });
    expect(readSelectionParams('')).toEqual({ modelKey: null, view: null });
    // A group without a model names nothing.
    expect(readSelectionParams('?group=Norway').modelKey).toBeNull();
  });

  it('writes the selection and keeps every other parameter', () => {
    expect(selectionSearch('?section=details', { modelKey: 'm::Norway', view: 'residuals' })).toBe(
      '?section=details&model=m&group=Norway&view=residuals',
    );
    expect(selectionSearch('?model=old&group=G&view=acf', { modelKey: 'new' })).toBe('?model=new');
  });

  it('round-trips a key with characters that need encoding', () => {
    const key = 'formula 1 | linear_reg::São Paulo & Rio';
    expect(readSelectionParams(selectionSearch('', { modelKey: key, view: 'shap' }))).toEqual({
      modelKey: key,
      view: 'shap',
    });
  });

  it('removes the selection for null and leaves the rest', () => {
    expect(selectionSearch('?section=explain&model=m&view=shap', null)).toBe('?section=explain');
    expect(selectionSearch('?model=m', null)).toBe('');
  });

  it('mirrors the selection in the address bar without a new history entry', () => {
    const entries = window.history.length;
    writeSelectionToUrl({ modelKey: 'formula_1_arima_reg', view: 'residuals' });
    expect(window.location.pathname).toBe('/dashboard/details');
    expect(window.location.search).toBe('?model=formula_1_arima_reg&view=residuals');
    expect(window.history.length).toBe(entries);
    writeSelectionToUrl(null);
    expect(window.location.search).toBe('');
  });
});

describe('a selection stays on its own tab', () => {
  it('is not written onto another tab\'s address', () => {
    window.history.replaceState(null, '', '/dashboard/optimise');
    writeSelectionToUrl({ modelKey: 'formula_1_arima_reg', view: 'shap' }, 'explain');
    expect(window.location.search).toBe('');
    window.history.replaceState(null, '', '/dashboard/explain');
    writeSelectionToUrl({ modelKey: 'formula_1_arima_reg', view: 'shap' }, 'explain');
    expect(window.location.search).toBe('?model=formula_1_arima_reg&view=shap');
  });

  it('is written on the Spatial Hub section of its tab only', () => {
    window.history.replaceState(null, '', '/?section=optimise');
    writeSelectionToUrl({ modelKey: 'm', view: 'shap' }, 'explain');
    expect(window.location.search).toBe('?section=optimise');
    window.history.replaceState(null, '', '/?section=explain');
    writeSelectionToUrl({ modelKey: 'm', view: 'shap' }, 'explain');
    expect(window.location.search).toBe('?section=explain&model=m&view=shap');
  });
});

describe('selection shared by Model Details and Explain', () => {
  it('keeps one key per run', () => {
    const { setSelectedKey } = useModelSelectionStore.getState();
    setSelectedKey('run-a', 'formula_1_arima_reg');
    setSelectedKey('run-b', 'm::Norway');
    const state = useModelSelectionStore.getState();
    expect(selectedKeyFor(state, 'run-a')).toBe('formula_1_arima_reg');
    expect(selectedKeyFor(state, 'run-b')).toBe('m::Norway');
    expect(selectedKeyFor(state, 'run-c')).toBe('');
  });

  it('opens on the model of the link until the user picks another', () => {
    useModelSelectionStore.setState({ url: { modelKey: 'formula_1_arima_reg', view: 'residuals' } });
    expect(selectedKeyFor(useModelSelectionStore.getState(), 'run-a')).toBe('formula_1_arima_reg');
    useModelSelectionStore.getState().setSelectedKey('run-a', 'formula_1_linear_reg');
    expect(selectedKeyFor(useModelSelectionStore.getState(), 'run-a')).toBe('formula_1_linear_reg');
  });

  it('remembers each tab view, and gives a link view to the tab that has it', () => {
    useModelSelectionStore.setState({ url: { modelKey: null, view: 'residuals' } });
    let state = useModelSelectionStore.getState();
    expect(viewFor(state, 'details', DETAILS_VIEWS, 'forecast')).toBe('residuals');
    // "residuals" is not an Explain view: Explain keeps its default.
    expect(viewFor(state, 'explain', EXPLAIN_VIEWS, 'shap')).toBe('shap');

    state.setView('explain', 'story');
    state.setView('details', 'coefficients');
    state = useModelSelectionStore.getState();
    expect(viewFor(state, 'explain', EXPLAIN_VIEWS, 'shap')).toBe('story');
    expect(viewFor(state, 'details', DETAILS_VIEWS, 'forecast')).toBe('coefficients');
  });

  it('ignores a view the tab does not have', () => {
    useModelSelectionStore.setState({ views: { details: 'gone' }, url: { modelKey: null, view: 'nope' } });
    expect(viewFor(useModelSelectionStore.getState(), 'details', DETAILS_VIEWS, 'forecast')).toBe(
      'forecast',
    );
  });
});
