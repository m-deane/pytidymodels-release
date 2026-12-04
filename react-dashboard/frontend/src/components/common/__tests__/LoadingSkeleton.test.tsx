/**
 * Tests for LoadingSkeleton components.
 * Verifies rendering, accessibility attributes, and structure.
 */

import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import {
  Skeleton,
  SkeletonText,
  SkeletonChart,
  SkeletonMetricCard,
  SkeletonTable,
  SectionLoadingSkeleton,
  ShapLoadingSkeleton,
  RelationshipLoadingSkeleton,
} from '../LoadingSkeleton';

describe('LoadingSkeleton', () => {
  describe('Skeleton', () => {
    it('should render with aria-hidden', () => {
      const { container } = render(<Skeleton />);
      const el = container.firstChild as HTMLElement;
      expect(el.getAttribute('aria-hidden')).toBe('true');
    });

    it('should apply custom className', () => {
      const { container } = render(<Skeleton className="h-8 w-32" />);
      const el = container.firstChild as HTMLElement;
      expect(el.className).toContain('h-8');
      expect(el.className).toContain('w-32');
    });

    it('should include shimmer animation class', () => {
      const { container } = render(<Skeleton />);
      const el = container.firstChild as HTMLElement;
      expect(el.className).toContain('animate-shimmer');
    });
  });

  describe('SkeletonText', () => {
    it('should render a text-height skeleton', () => {
      const { container } = render(<SkeletonText />);
      const el = container.firstChild as HTMLElement;
      expect(el.className).toContain('h-4');
    });
  });

  describe('SkeletonChart', () => {
    it('should render title and chart area skeletons', () => {
      const { container } = render(<SkeletonChart />);
      // Should have a title skeleton and a chart area skeleton
      const skeletons = container.querySelectorAll('[aria-hidden="true"]');
      expect(skeletons.length).toBeGreaterThanOrEqual(2);
    });
  });

  describe('SkeletonMetricCard', () => {
    it('should render with border and padding', () => {
      const { container } = render(<SkeletonMetricCard />);
      const el = container.firstChild as HTMLElement;
      expect(el.className).toContain('rounded-lg');
      expect(el.className).toContain('border');
    });

    it('should contain 3 skeleton lines', () => {
      const { container } = render(<SkeletonMetricCard />);
      const skeletons = container.querySelectorAll('[aria-hidden="true"]');
      expect(skeletons.length).toBe(3);
    });
  });

  describe('SkeletonTable', () => {
    it('should render default 5 rows plus header', () => {
      const { container } = render(<SkeletonTable />);
      // header (4 skeletons) + 5 rows (4 skeletons each) = 24 skeleton elements
      const skeletons = container.querySelectorAll('[aria-hidden="true"]');
      expect(skeletons.length).toBe(24);
    });

    it('should render custom number of rows', () => {
      const { container } = render(<SkeletonTable rows={3} />);
      // header (4 skeletons) + 3 rows (4 skeletons each) = 16 skeleton elements
      const skeletons = container.querySelectorAll('[aria-hidden="true"]');
      expect(skeletons.length).toBe(16);
    });
  });

  describe('SectionLoadingSkeleton', () => {
    it('should render with role=status', () => {
      render(<SectionLoadingSkeleton />);
      const el = screen.getByRole('status');
      expect(el).toBeTruthy();
    });

    it('should display default loading message', () => {
      render(<SectionLoadingSkeleton />);
      expect(screen.getByText('Loading...')).toBeTruthy();
    });

    it('should display custom message', () => {
      render(<SectionLoadingSkeleton message="Computing values..." />);
      expect(screen.getByText('Computing values...')).toBeTruthy();
    });

    it('should display description when provided', () => {
      render(
        <SectionLoadingSkeleton
          message="Loading"
          description="This may take a moment"
        />
      );
      expect(screen.getByText('This may take a moment')).toBeTruthy();
    });

    it('should set aria-label to the message', () => {
      render(<SectionLoadingSkeleton message="Custom label" />);
      const el = screen.getByRole('status');
      expect(el.getAttribute('aria-label')).toBe('Custom label');
    });
  });

  describe('ShapLoadingSkeleton', () => {
    it('should render with role=status', () => {
      render(<ShapLoadingSkeleton />);
      const el = screen.getByRole('status');
      expect(el).toBeTruthy();
    });

    it('should display computing message', () => {
      render(<ShapLoadingSkeleton />);
      expect(screen.getByText('Computing SHAP values...')).toBeTruthy();
    });

    it('should render bar-like skeletons', () => {
      const { container } = render(<ShapLoadingSkeleton />);
      // 8 feature rows, each with 2 skeletons (label + bar) = 16, plus title skeleton and spinner
      const skeletons = container.querySelectorAll('[aria-hidden="true"]');
      expect(skeletons.length).toBeGreaterThanOrEqual(8);
    });
  });

  describe('RelationshipLoadingSkeleton', () => {
    it('should render with role=status', () => {
      render(<RelationshipLoadingSkeleton />);
      const el = screen.getByRole('status');
      expect(el).toBeTruthy();
    });

    it('should display computing message', () => {
      render(<RelationshipLoadingSkeleton />);
      expect(screen.getByText('Computing plot data...')).toBeTruthy();
    });
  });
});
