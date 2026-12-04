import { describe, expect, it } from 'vitest';

import {
  formulaPredictors,
  isParameterTerm,
  relationshipErrorText,
  relationshipFeatureOptions,
} from '../relationshipHelpers';

const row = (variable: string) => ({ variable });

describe('isParameterTerm', () => {
  it.each([
    'Intercept', 'intercept', '(Intercept)', 'const', 'drift', 'sigma2', 'ar.L1', 'ma.L2',
    'ar.S.L12', 'ma.S.L12', 'smoothing_level', 'damping_trend', 'initial_level', 'alpha[1]',
    'omega', 'hyperparam_seasonal_period',
  ])('%s is a model parameter', (name) => {
    expect(isParameterTerm(name)).toBe(true);
  });

  it.each(['brent', 'brent_cracking_nw_europe', 'ar_spread', 'sigma_index', 'margin', 'alpha'])(
    '%s is an input column',
    (name) => {
      expect(isParameterTerm(name)).toBe(false);
    },
  );
});

describe('relationshipFeatureOptions', () => {
  it('offers the inputs of an ARIMA model and none of its parameters', () => {
    const options = relationshipFeatureOptions(
      ['intercept', 'brent', 'dubai', 'wti', 'brent_cracking_nw_europe', 'ar.L1', 'sigma2'].map(row),
    );
    expect(options.map((o) => o.value)).toEqual(['brent', 'dubai', 'wti', 'brent_cracking_nw_europe']);
  });

  it('drops the intercept whatever its case', () => {
    expect(relationshipFeatureOptions([row('Intercept'), row('price')]).map((o) => o.value)).toEqual([
      'price',
    ]);
    expect(relationshipFeatureOptions([row('intercept'), row('price')])[0].value).toBe('price');
  });

  it('lists a repeated name once', () => {
    expect(relationshipFeatureOptions([row('x'), row('x'), row('z')]).map((o) => o.value)).toEqual([
      'x',
      'z',
    ]);
  });

  it('falls back to the formula for a model with no coefficient rows', () => {
    expect(relationshipFeatureOptions([], 'y ~ price + promo').map((o) => o.value)).toEqual([
      'price',
      'promo',
    ]);
    // Only parameter rows: the formula still names the inputs.
    expect(relationshipFeatureOptions([row('sigma2')], 'y ~ price').map((o) => o.value)).toEqual([
      'price',
    ]);
  });

  it('is empty when nothing names an input column', () => {
    expect(relationshipFeatureOptions([], 'y ~ .')).toEqual([]);
    expect(relationshipFeatureOptions([], undefined)).toEqual([]);
  });
});

describe('formulaPredictors', () => {
  it('keeps plain columns and skips calls, interactions and constants', () => {
    expect(formulaPredictors('y ~ a + I(b**2) + c:d + 1 + e')).toEqual(['a', 'e']);
    expect(formulaPredictors('no tilde')).toEqual([]);
  });
});

describe('relationshipErrorText', () => {
  const serverText =
    "Cannot compute partial dependence for variable 'intercept' on model 'formula_1_arima_reg'. Available output variables: ['actuals', 'cooks_d']. Available coefficient terms: ['ar.L1', 'sigma2'].";

  it('says a parameter is not an input column', () => {
    expect(relationshipErrorText('sigma2', 'PDP', new Error(serverText))).toBe(
      'No curve for sigma2: it is a parameter of the model, not an input column.',
    );
  });

  it('never repeats the server text', () => {
    const text = relationshipErrorText('price_lag_1', 'ALE', new Error(serverText));
    expect(text).toMatch(/^No ALE curve could be computed for price_lag_1\./);
    expect(text).not.toMatch(/Available|cooks_d|\[/);
  });

  it('names a group that has no model or rows', () => {
    const text = relationshipErrorText(
      'price',
      'PDP',
      new Error("Group 'Norway' has no fit and no test rows for model 'm'."),
    );
    expect(text).toMatch(/^No PDP curve for this group/);
  });

  it('reads a 404 status as no curve and anything else as a load failure', () => {
    const notFound = Object.assign(new Error('x'), { status: 404 });
    expect(relationshipErrorText('price', 'ICE', notFound)).toMatch(/^No ICE curve could be computed/);
    expect(relationshipErrorText('price', 'PDP', new TypeError('Failed to fetch'))).toBe(
      'The PDP curve for price could not be loaded. Check that the server is running, then choose Generate again.',
    );
  });
});
