/**
 * Tests for ErrorBoundary component.
 * Verifies error catching, fallback UI, reset behavior, and convenience wrappers.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ErrorBoundary, SectionErrorBoundary, ComponentErrorBoundary } from '../ErrorBoundary';

// Component that throws an error when rendered
function ThrowingComponent({ shouldThrow = true }: { shouldThrow?: boolean }) {
  if (shouldThrow) {
    throw new Error('Test error message');
  }
  return <div>Rendered successfully</div>;
}

// Suppress console.error for cleaner test output
const originalError = console.error;
beforeEach(() => {
  console.error = vi.fn();
  return () => {
    console.error = originalError;
  };
});

describe('ErrorBoundary', () => {
  it('should render children when no error occurs', () => {
    render(
      <ErrorBoundary>
        <div>Child content</div>
      </ErrorBoundary>
    );
    expect(screen.getByText('Child content')).toBeTruthy();
  });

  it('should render fallback UI when an error occurs', () => {
    render(
      <ErrorBoundary>
        <ThrowingComponent />
      </ErrorBoundary>
    );
    expect(screen.getByText('Something Went Wrong')).toBeTruthy();
    expect(screen.getByText(/Test error message/)).toBeTruthy();
  });

  it('should render custom fallback when provided', () => {
    render(
      <ErrorBoundary fallback={<div>Custom error UI</div>}>
        <ThrowingComponent />
      </ErrorBoundary>
    );
    expect(screen.getByText('Custom error UI')).toBeTruthy();
  });

  it('should render app-level error message', () => {
    render(
      <ErrorBoundary level="app">
        <ThrowingComponent />
      </ErrorBoundary>
    );
    expect(screen.getByText('Application Error')).toBeTruthy();
  });

  it('should have alert role for accessibility', () => {
    render(
      <ErrorBoundary>
        <ThrowingComponent />
      </ErrorBoundary>
    );
    expect(screen.getByRole('alert')).toBeTruthy();
  });

  it('should reset when Try Again is clicked', () => {
    const onReset = vi.fn();
    render(
      <ErrorBoundary onReset={onReset}>
        <ThrowingComponent shouldThrow={true} />
      </ErrorBoundary>
    );

    expect(screen.getByText('Something Went Wrong')).toBeTruthy();

    // Click Try Again - this resets the boundary, but ThrowingComponent will throw again
    fireEvent.click(screen.getByText('Try Again'));
    expect(onReset).toHaveBeenCalledTimes(1);
  });

  it('should show Reload Page button at app level', () => {
    render(
      <ErrorBoundary level="app">
        <ThrowingComponent />
      </ErrorBoundary>
    );
    expect(screen.getByText('Reload Page')).toBeTruthy();
    expect(screen.getByText('Try Again')).toBeTruthy();
  });
});

describe('SectionErrorBoundary', () => {
  it('should render children when no error occurs', () => {
    render(
      <SectionErrorBoundary>
        <div>Section content</div>
      </SectionErrorBoundary>
    );
    expect(screen.getByText('Section content')).toBeTruthy();
  });

  it('should catch errors at section level', () => {
    render(
      <SectionErrorBoundary>
        <ThrowingComponent />
      </SectionErrorBoundary>
    );
    expect(screen.getByText('Something Went Wrong')).toBeTruthy();
  });
});

describe('ComponentErrorBoundary', () => {
  it('should render children when no error occurs', () => {
    render(
      <ComponentErrorBoundary>
        <div>Component content</div>
      </ComponentErrorBoundary>
    );
    expect(screen.getByText('Component content')).toBeTruthy();
  });

  it('should catch errors at component level', () => {
    render(
      <ComponentErrorBoundary>
        <ThrowingComponent />
      </ComponentErrorBoundary>
    );
    expect(screen.getByText('Something Went Wrong')).toBeTruthy();
  });
});
