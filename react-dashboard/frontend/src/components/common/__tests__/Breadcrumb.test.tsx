/**
 * Tests for the Breadcrumb component.
 */

import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { Breadcrumb, type BreadcrumbSegment } from '../Breadcrumb';

describe('Breadcrumb', () => {
  const segments: BreadcrumbSegment[] = [
    { label: 'Region', key: 'region' },
    { label: 'US', key: 'us' },
    { label: 'East', key: 'east' },
  ];

  it('should render root button when no segments', () => {
    const onNavigate = vi.fn();
    render(<Breadcrumb segments={[]} onNavigate={onNavigate} />);

    const rootButton = screen.getByTitle('Back to All');
    expect(rootButton).toBeDefined();
    expect(rootButton.textContent).toContain('All');
  });

  it('should render custom root label', () => {
    const onNavigate = vi.fn();
    render(<Breadcrumb segments={[]} onNavigate={onNavigate} rootLabel="Overview" />);

    expect(screen.getByTitle('Back to Overview').textContent).toContain('Overview');
  });

  it('should render all segments', () => {
    const onNavigate = vi.fn();
    render(<Breadcrumb segments={segments} onNavigate={onNavigate} />);

    expect(screen.getByText('Region')).toBeDefined();
    expect(screen.getByText('US')).toBeDefined();
    expect(screen.getByText('East')).toBeDefined();
  });

  it('should make last segment non-clickable', () => {
    const onNavigate = vi.fn();
    render(<Breadcrumb segments={segments} onNavigate={onNavigate} />);

    // Last segment ("East") should be a span, not a button
    const eastElement = screen.getByText('East');
    expect(eastElement.tagName).toBe('SPAN');
  });

  it('should make intermediate segments clickable', () => {
    const onNavigate = vi.fn();
    render(<Breadcrumb segments={segments} onNavigate={onNavigate} />);

    // "Region" and "US" should be buttons
    const regionButton = screen.getByText('Region');
    expect(regionButton.tagName).toBe('BUTTON');

    const usButton = screen.getByText('US');
    expect(usButton.tagName).toBe('BUTTON');
  });

  it('should call onNavigate(-1) when root is clicked', () => {
    const onNavigate = vi.fn();
    render(<Breadcrumb segments={segments} onNavigate={onNavigate} />);

    fireEvent.click(screen.getByTitle('Back to All'));
    expect(onNavigate).toHaveBeenCalledWith(-1);
  });

  it('should call onNavigate with correct index when segment is clicked', () => {
    const onNavigate = vi.fn();
    render(<Breadcrumb segments={segments} onNavigate={onNavigate} />);

    // Click "Region" (index 0)
    fireEvent.click(screen.getByText('Region'));
    expect(onNavigate).toHaveBeenCalledWith(0);

    // Click "US" (index 1)
    fireEvent.click(screen.getByText('US'));
    expect(onNavigate).toHaveBeenCalledWith(1);
  });

  it('should have correct aria label', () => {
    const onNavigate = vi.fn();
    render(<Breadcrumb segments={[]} onNavigate={onNavigate} />);

    const nav = screen.getByLabelText('Breadcrumb navigation');
    expect(nav).toBeDefined();
  });

  it('should apply custom className', () => {
    const onNavigate = vi.fn();
    const { container } = render(
      <Breadcrumb segments={[]} onNavigate={onNavigate} className="custom-class" />
    );

    const nav = container.querySelector('nav');
    expect(nav?.className).toContain('custom-class');
  });

  it('should handle single segment', () => {
    const onNavigate = vi.fn();
    const singleSegment: BreadcrumbSegment[] = [{ label: 'First', key: 'first' }];
    render(<Breadcrumb segments={singleSegment} onNavigate={onNavigate} />);

    // Single segment should be non-clickable (it's the last one)
    const firstElement = screen.getByText('First');
    expect(firstElement.tagName).toBe('SPAN');
  });
});
