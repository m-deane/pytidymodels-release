/**
 * F3: the Feature Selection page has no row cap and no per-method timeout.
 *
 * Before: the run card showed "Row cap" and "Timeout per method (s)" inputs,
 * validateRunInput rejected a run without them, and buildRunRequest sent
 * max_rows / timeout_seconds to POST /api/feature-selection/run.
 */
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import FeatureSelectionPage from '../../../../features/featureSelection/FeatureSelectionPage';
import { buildRunRequest, validateRunInput } from '../../../../features/featureSelection/helpers';

const INPUT = {
  fileId: 'uploaded-file',
  outcome: 'target',
  dateColumn: 'date',
  groupColumn: null,
  methods: [{ step: 'step_vif', params: {} }],
};

describe('Feature Selection run settings', () => {
  it('renders no row cap or per-method timeout control', () => {
    render(<FeatureSelectionPage />);
    expect(screen.queryByLabelText(/row cap/i)).toBeNull();
    expect(screen.queryByLabelText(/timeout/i)).toBeNull();
  });

  it('accepts a run without a row cap or timeout', () => {
    // The input no longer has maxRows / timeoutSeconds fields.
    const errors = validateRunInput(INPUT as unknown as Parameters<typeof validateRunInput>[0]);
    expect(errors).toEqual([]);
  });

  it('sends neither max_rows nor timeout_seconds', () => {
    const request = buildRunRequest(INPUT as unknown as Parameters<typeof buildRunRequest>[0]);
    expect(Object.keys(request)).not.toContain('max_rows');
    expect(Object.keys(request)).not.toContain('timeout_seconds');
  });
});
