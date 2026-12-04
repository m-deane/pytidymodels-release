/**
 * Regression: the backend bakes only the first 500 rows of the dataset for
 * preview speed (api/routes/recipes.py: `data_subset = df.head(500)`), so
 * row_count_before/row_count_after describe that CAPPED sample, not the
 * dataset's true size. The modal previously presented "Rows: 500 -> 480" (or
 * similar) as if 500 were the dataset's real row count -- misleading for any
 * dataset larger than the cap. It must now disclose that the preview is
 * sampled whenever row_count_before hits the cap, and stay silent (no
 * disclosure) for a genuinely small dataset that fits entirely under the cap.
 */
import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { RecipePreviewModal } from '../RecipePreview';
import type { BakePreviewData } from '../recipeBake';

function makeData(overrides: Partial<BakePreviewData>): BakePreviewData {
  return {
    columns: ['x1'],
    rows: [{ x1: 1 }],
    original_columns: ['x1'],
    row_count_before: 10,
    row_count_after: 10,
    ...overrides,
  };
}

describe('RecipePreviewModal — sampled-preview disclosure', () => {
  it('discloses sampling when row_count_before hits the 500-row backend cap', () => {
    render(
      <RecipePreviewModal
        isOpen
        onClose={() => {}}
        data={makeData({ row_count_before: 500, row_count_after: 480 })}
      />,
    );
    expect(screen.getByText(/sampled: first 500 rows only/i)).toBeInTheDocument();
    expect(
      screen.getByText(/from a 500-row sample of the dataset, not the full dataset/i),
    ).toBeInTheDocument();
  });

  it('does not claim sampling for a small dataset entirely under the cap', () => {
    render(
      <RecipePreviewModal
        isOpen
        onClose={() => {}}
        data={makeData({ row_count_before: 42, row_count_after: 40 })}
      />,
    );
    expect(screen.queryByText(/sampled: first/i)).not.toBeInTheDocument();
    expect(screen.getByText(/Showing first/)).not.toHaveTextContent(/sample of the dataset/i);
  });
});
