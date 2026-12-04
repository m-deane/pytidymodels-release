import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { CoefficientRow } from '../../../types/modelResults';

const checkExpectedSigns = vi.fn();
vi.mock('../../../api/signs', () => ({
  checkExpectedSigns: (request: unknown) => checkExpectedSigns(request),
}));

import { SignViolationBanner } from '../SignViolationBanner';

function row(partial: Partial<CoefficientRow> & { variable: string }): CoefficientRow {
  return {
    coefficient: 1,
    model_id: 'linear',
    model: 'linear_reg',
    wflow_id: 'linear',
    ...partial,
  };
}

describe('SignViolationBanner', () => {
  beforeEach(() => {
    checkExpectedSigns.mockReset();
  });

  it('asks the sign-check route and lists violating variables', async () => {
    checkExpectedSigns.mockResolvedValue({
      rows: [
        { variable: 'x', expected_sign: -1, estimate: 2, consistent: false },
        { variable: 'z', expected_sign: 1, estimate: 0.4, consistent: true },
      ],
      n_violations: 1,
    });
    render(
      <SignViolationBanner
        coefficients={[
          row({ variable: 'x', coefficient: 2, expected_sign: -1, sign_consistent: false }),
          row({ variable: 'z', coefficient: 0.4, expected_sign: 1, sign_consistent: true }),
          row({ variable: 'Intercept', coefficient: 0.1 }),
        ]}
      />,
    );
    expect(await screen.findByTestId('sign-violation-banner')).toHaveTextContent('x');
    expect(screen.getByRole('alert')).not.toHaveTextContent('z');
    await waitFor(() => {
      expect(checkExpectedSigns).toHaveBeenCalledWith({
        expected_signs: { x: -1, z: 1 },
        coefficients: [
          { variable: 'x', coefficient: 2 },
          { variable: 'z', coefficient: 0.4 },
        ],
      });
    });
  });

  it('stays quiet when no expected signs were declared', async () => {
    render(<SignViolationBanner coefficients={[row({ variable: 'x', coefficient: 2 })]} />);
    await waitFor(() => {
      expect(checkExpectedSigns).not.toHaveBeenCalled();
    });
    expect(screen.queryByTestId('sign-violation-banner')).not.toBeInTheDocument();
  });
});
