import { describe, expect, test } from 'vitest';

import { sectionForReason } from '../sectionForReason';

// Recipe formula errors block the run and are prefixed with the user's recipe
// name; a name containing CV/split words must still route to Recipe.
describe('sectionForReason with recipe-named errors', () => {
  test.each([
    'Recipe "CV lags": Outcome variable \'z\' not found in data columns',
    'Recipe "Train split": No predictors specified after \'~\'',
    'Recipe "Fold A": Formula is empty',
  ])('%s routes to recipe', (reason) => {
    expect(sectionForReason(reason)).toBe('recipe');
  });
});
