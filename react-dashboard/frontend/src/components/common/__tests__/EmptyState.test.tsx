/**
 * Tests for EmptyState component.
 * Verifies rendering, action button, and custom icon.
 */

import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { AlertCircle } from 'lucide-react';
import { EmptyState } from '../EmptyState';

describe('EmptyState', () => {
  it('should render title and description', () => {
    render(
      <EmptyState
        title="No Data Available"
        description="Upload a dataset to get started."
      />
    );
    expect(screen.getByText('No Data Available')).toBeTruthy();
    expect(screen.getByText('Upload a dataset to get started.')).toBeTruthy();
  });

  it('should render action button when actionLabel and onAction are provided', () => {
    const onAction = vi.fn();
    render(
      <EmptyState
        title="Empty"
        description="Nothing here"
        actionLabel="Get Started"
        onAction={onAction}
      />
    );
    const button = screen.getByText('Get Started');
    expect(button).toBeTruthy();
    fireEvent.click(button);
    expect(onAction).toHaveBeenCalledTimes(1);
  });

  it('should not render action button when actionLabel is missing', () => {
    render(
      <EmptyState
        title="Empty"
        description="Nothing here"
      />
    );
    expect(screen.queryByRole('button')).toBeNull();
  });

  it('should not render action button when onAction is missing', () => {
    render(
      <EmptyState
        title="Empty"
        description="Nothing here"
        actionLabel="Click Me"
      />
    );
    expect(screen.queryByRole('button')).toBeNull();
  });

  it('should apply custom className', () => {
    const { container } = render(
      <EmptyState
        title="Test"
        description="Test description"
        className="my-custom-class"
      />
    );
    const el = container.firstChild as HTMLElement;
    expect(el.className).toContain('my-custom-class');
  });

  it('should render with custom icon', () => {
    const { container } = render(
      <EmptyState
        title="Error"
        description="Something went wrong"
        icon={AlertCircle}
      />
    );
    // SVG icon should be present
    const svg = container.querySelector('svg');
    expect(svg).toBeTruthy();
  });
});
