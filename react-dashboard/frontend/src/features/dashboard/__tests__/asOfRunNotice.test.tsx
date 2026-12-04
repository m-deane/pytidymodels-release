import { describe, expect, it } from 'vitest';
import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { AsOfRunNotice } from '../AsOfRunNotice';

describe('AsOfRunNotice', () => {
  it('labels each run and warns when the snapshots differ', () => {
    render(
      <AsOfRunNotice
        runs={[
          { id: 'a', name: 'June', asOf: { asOfDate: '2024-06-30' } },
          { id: 'b', name: 'September', asOf: { asOfDate: '2024-09-30' } },
        ]}
      />,
    );
    expect(screen.getByText('June: As of 2024-06-30')).toBeInTheDocument();
    expect(screen.getByText('September: As of 2024-09-30')).toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent(
      'Compared runs used different as-of snapshots.',
    );
  });

  it('stays quiet when every run used the same snapshot', () => {
    render(
      <AsOfRunNotice
        runs={[
          { id: 'a', name: 'June', asOf: { asOfDate: '2024-06-30' } },
          { id: 'b', name: 'June again', asOf: { asOfDate: '2024-06-30' } },
        ]}
      />,
    );
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });
});
