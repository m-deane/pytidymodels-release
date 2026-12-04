import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { DataTable } from '../DataTable';

const columns = [
  { key: 'a', header: 'A' },
  { key: 'b', header: 'B' },
  { key: 'c', header: 'C' },
  { key: 'd', header: 'D' },
  { key: 'e', header: 'E' },
];

describe('DataTable portrait cards', () => {
  it('marks wide tables for the portrait card layout and labels each cell', () => {
    const { container } = render(
      <DataTable
        columns={columns}
        data={[{ a: 1, b: 2, c: 3, d: 4, e: 5 }]}
        keyField="a"
        stickyHeader
      />,
    );
    const root = container.firstElementChild as HTMLElement;
    expect(root.className).toContain('data-table-cards');
    expect(root.querySelector('thead')?.className).toContain('data-table-sticky');
    expect(screen.getByRole('cell', { name: /1/ }).getAttribute('data-label')).toBe('A');
  });

  it('labels cards and sort buttons with the plain label of a rich header', () => {
    const rich = [
      { key: 'variable', header: 'Variable' },
      { key: 'coefficient', header: <span>Coef <i aria-hidden>?</i></span>, label: 'Coef' },
      { key: 'std_error', header: <span>Std Err</span>, label: 'Std Err' },
      { key: 'p_value', header: <span>P-Val</span>, label: 'P-Val' },
      { key: 'vif', header: <span>VIF</span> },
    ];
    render(
      <DataTable
        columns={rich}
        data={[{ variable: 'brent', coefficient: 1.5, std_error: 0.2, p_value: 0.01, vif: 2 }]}
        keyField="variable"
      />,
    );
    const labels = screen.getAllByRole('cell').map((cell) => cell.getAttribute('data-label'));
    expect(labels).toEqual(['Variable', 'Coef', 'Std Err', 'P-Val', 'vif']);
    expect(screen.getByRole('button', { name: 'Sort by Std Err' })).toBeTruthy();
  });

  it('keeps a narrow table as a table', () => {
    const { container } = render(
      <DataTable
        columns={columns.slice(0, 3)}
        data={[{ a: 1, b: 2, c: 3 }]}
        keyField="a"
      />,
    );
    expect(container.firstElementChild?.className).not.toContain('data-table-cards');
  });
});
