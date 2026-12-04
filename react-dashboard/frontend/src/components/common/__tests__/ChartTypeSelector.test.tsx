/**
 * Tests for ChartTypeSelector component.
 * Verifies rendering, selection state, and click handling.
 */

import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ChartTypeSelector, type ChartType } from '../ChartTypeSelector';

describe('ChartTypeSelector', () => {
  const defaultProps = {
    options: ['line', 'bar', 'scatter', 'area'] as ChartType[],
    selected: 'line' as ChartType,
    onChange: vi.fn(),
  };

  it('should render all option buttons', () => {
    render(<ChartTypeSelector {...defaultProps} />);
    expect(screen.getByRole('radio', { name: 'Line' })).toBeTruthy();
    expect(screen.getByRole('radio', { name: 'Bar' })).toBeTruthy();
    expect(screen.getByRole('radio', { name: 'Scatter' })).toBeTruthy();
    expect(screen.getByRole('radio', { name: 'Area' })).toBeTruthy();
  });

  it('should mark the selected option as checked', () => {
    render(<ChartTypeSelector {...defaultProps} selected="bar" />);
    const bar = screen.getByRole('radio', { name: 'Bar' });
    const line = screen.getByRole('radio', { name: 'Line' });
    expect(bar.getAttribute('aria-checked')).toBe('true');
    expect(line.getAttribute('aria-checked')).toBe('false');
  });

  it('should call onChange when a different option is clicked', () => {
    const onChange = vi.fn();
    render(<ChartTypeSelector {...defaultProps} onChange={onChange} />);

    fireEvent.click(screen.getByRole('radio', { name: 'Scatter' }));
    expect(onChange).toHaveBeenCalledWith('scatter');
  });

  it('should render only specified options', () => {
    render(
      <ChartTypeSelector
        options={['line', 'bar']}
        selected="line"
        onChange={vi.fn()}
      />
    );
    expect(screen.getByRole('radio', { name: 'Line' })).toBeTruthy();
    expect(screen.getByRole('radio', { name: 'Bar' })).toBeTruthy();
    expect(screen.queryByRole('radio', { name: 'Scatter' })).toBeNull();
    expect(screen.queryByRole('radio', { name: 'Area' })).toBeNull();
  });

  it('should have a radiogroup role', () => {
    render(<ChartTypeSelector {...defaultProps} />);
    expect(screen.getByRole('radiogroup')).toBeTruthy();
  });

  it('should apply custom className', () => {
    const { container } = render(
      <ChartTypeSelector {...defaultProps} className="my-custom-class" />
    );
    expect(container.firstChild?.toString()).toBeTruthy();
    // Verify the class is present in the DOM element
    const el = container.firstChild as HTMLElement;
    expect(el.className).toContain('my-custom-class');
  });
});
