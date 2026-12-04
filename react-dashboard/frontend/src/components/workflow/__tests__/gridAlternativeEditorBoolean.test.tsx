/**
 * Regression: a boolean step param (e.g. step_dummy's `one_hot`) swept via the
 * Recipe Grid's "Multiple values" toggle used to fall through to the generic
 * text ValueInput, which stringifies the value (`String(true)` -> "true") and
 * never converts it back on edit -- so the literal STRING 'true'/'false' was
 * stored in GridParam.values, not a real boolean. Python treats ANY non-empty
 * string (including the string 'false') as truthy, so a swept "false"
 * alternative would silently behave as if it were true once it reached the
 * backend.
 *
 * Fixed by giving boolean params their own multi-mode editor: a fixed
 * true/false checkbox pair that stores real booleans, mirroring the existing
 * checkbox-list pattern already used for `select` params.
 */
import { describe, it, expect } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { GridAlternativeEditor } from '../GridAlternativeEditor';
import { columnsForStep, seedGridParams } from '../gridAlternativeSeed';
import type { GridAlternative, GridParam } from '../recipeGridTypes';

function dummyAlternative(): GridAlternative {
  return {
    id: 'alt-1',
    kind: 'step',
    stepType: 'step_dummy',
    columns: columnsForStep('step_dummy'),
    params: seedGridParams('step_dummy'),
  };
}

function oneHotParam(alt: GridAlternative): GridParam {
  return alt.params.find((p) => p.name === 'one_hot')!;
}

describe('GridAlternativeEditor — boolean param multi-mode stores real booleans', () => {
  it('seeds a real boolean (not a string) for a boolean param', () => {
    const alt = dummyAlternative();
    expect(oneHotParam(alt).value).toBe(false);
    expect(typeof oneHotParam(alt).value).toBe('boolean');
  });

  it('flipping to Multiple values seeds `values` with the real boolean, and the true/false checkboxes toggle real booleans', () => {
    let current = dummyAlternative();
    const onChange = (updated: GridAlternative) => {
      current = updated;
    };
    const { rerender } = render(
      <GridAlternativeEditor
        alternative={current}
        index={0}
        onChange={onChange}
        onDelete={() => {}}
        canDelete={false}
      />,
    );

    // Expand the step body.
    fireEvent.click(screen.getByTestId('grid-alternative-toggle-step_dummy'));
    rerender(
      <GridAlternativeEditor
        alternative={current}
        index={0}
        onChange={onChange}
        onDelete={() => {}}
        canDelete={false}
      />,
    );

    // Flip one_hot to multi mode.
    fireEvent.click(screen.getByTestId('grid-param-multi-toggle-step_dummy-one_hot'));
    rerender(
      <GridAlternativeEditor
        alternative={current}
        index={0}
        onChange={onChange}
        onDelete={() => {}}
        canDelete={false}
      />,
    );

    // Seeded from the single value (false) -- a real boolean, not "false".
    expect(oneHotParam(current).values).toEqual([false]);
    expect(typeof oneHotParam(current).values[0]).toBe('boolean');

    // Tick the "true" checkbox to add it to the swept values.
    const trueCheckbox = screen.getByRole('checkbox', { name: 'true' });
    fireEvent.click(trueCheckbox);
    rerender(
      <GridAlternativeEditor
        alternative={current}
        index={0}
        onChange={onChange}
        onDelete={() => {}}
        canDelete={false}
      />,
    );

    // Both real booleans, no stringified 'true'/'false'.
    expect(oneHotParam(current).values).toEqual(
      expect.arrayContaining([true, false]),
    );
    for (const v of oneHotParam(current).values) {
      expect(typeof v).toBe('boolean');
    }
  });
});
