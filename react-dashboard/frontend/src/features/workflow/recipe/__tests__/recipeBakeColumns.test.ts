/**
 * Bake preview keeps `is_new` columns so the shortlist picker can offer
 * recipe-created names without baking on every render.
 */
import { describe, it, expect, vi, afterEach } from 'vitest';
import { bakeCreatedColumns, bakeRecipe, type BakePreviewData } from '../recipeBake';

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('bakeCreatedColumns', () => {
  it('prefers explicit new_columns, else subtracts original_columns', () => {
    const withNew: BakePreviewData = {
      columns: ['x1', 'x1_lag_1'],
      rows: [],
      original_columns: ['x1'],
      row_count_before: 10,
      row_count_after: 10,
      new_columns: ['x1_lag_1'],
    };
    expect(bakeCreatedColumns(withNew)).toEqual(['x1_lag_1']);
    expect(
      bakeCreatedColumns({
        ...withNew,
        new_columns: undefined,
      }),
    ).toEqual(['x1_lag_1']);
  });
});

describe('bakeRecipe mapping', () => {
  it('maps backend is_new flags onto new_columns', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: async () => ({
          columns: [
            { name: 'sales', dtype: 'float64', is_new: false },
            { name: 'sales_lag_1', dtype: 'float64', is_new: true },
          ],
          rows: [],
          row_count_before: 20,
          row_count_after: 20,
        }),
      }),
    );

    const result = await bakeRecipe({
      fileId: 'f1',
      formula: 'sales ~ promo',
      steps: [],
    });
    expect(result.status).toBe('ok');
    if (result.status !== 'ok') return;
    expect(result.data.new_columns).toEqual(['sales_lag_1']);
    expect(result.data.original_columns).toEqual(['sales']);
    expect(bakeCreatedColumns(result.data)).toEqual(['sales_lag_1']);
  });
});
