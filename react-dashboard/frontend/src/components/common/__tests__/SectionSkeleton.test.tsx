/**
 * E8skeletons regression — layout-shaped Suspense fallbacks.
 *
 * Previously every lazy-loaded main section (App.tsx) shared one bare
 * spinner fallback that blanked out the whole content pane. `SectionSkeleton`
 * renders a coarse, layout-shaped placeholder per section instead; this pins
 * that every variant renders a non-empty, accessible `status` region with at
 * least one skeleton block, and that `sectionSkeletonVariant` (App.tsx) maps
 * every mainSection/workflowTab/dashboardTab combination to a valid variant.
 */
import { describe, it, expect } from 'vitest';
import { render } from '@testing-library/react';
import '@testing-library/jest-dom';
import { SectionSkeleton, type SectionSkeletonVariant } from '../SectionSkeleton';
import { sectionSkeletonLabel, sectionSkeletonVariant } from '../../../sectionSkeleton';

const ALL_VARIANTS: SectionSkeletonVariant[] = [
  'data',
  'build',
  'exploration',
  'details',
  'comparison',
  'leaderboard',
  'tuning',
  'forecast',
  'whatif',
  'reconcile',
  'reports',
  'generic',
];

describe('SectionSkeleton', () => {
  it.each(ALL_VARIANTS)('renders a non-empty accessible status region for variant "%s"', (variant) => {
    const { container } = render(<SectionSkeleton variant={variant} label={`Loading ${variant}`} />);
    const status = container.querySelector('[role="status"]');
    expect(status).toBeInTheDocument();
    expect(status).toHaveAttribute('aria-busy', 'true');
    expect(status).toHaveAttribute('aria-label', `Loading ${variant}`);
    // At least one skeleton placeholder block renders inside.
    expect(status!.querySelectorAll('[aria-hidden="true"]').length).toBeGreaterThan(0);
  });

  it('falls back to the generic skeleton for an unrecognised variant', () => {
    const { container } = render(
      <SectionSkeleton variant={'not-a-real-variant' as SectionSkeletonVariant} />
    );
    expect(container.querySelector('[role="status"]')).toBeInTheDocument();
  });
});

describe('sectionSkeletonVariant', () => {
  it('maps the workflow section to data/build by workflowTab', () => {
    expect(sectionSkeletonVariant('workflow', 'data', 'details')).toBe('data');
    expect(sectionSkeletonVariant('workflow', 'build', 'details')).toBe('build');
  });

  it('maps the exploration section unconditionally', () => {
    expect(sectionSkeletonVariant('exploration', 'data', 'details')).toBe('exploration');
  });

  it('names every dashboard tab, including the ones that used to say Loading...', () => {
    const tabs = ['details', 'comparison', 'leaderboard', 'tuning', 'forecast', 'whatif', 'reconcile', 'reports', 'signals'] as const;
    for (const tab of tabs) {
      const label = sectionSkeletonLabel('dashboard', 'data', tab);
      expect(label).not.toBe('Loading...');
      expect(label.startsWith('Loading ')).toBe(true);
    }
    expect(sectionSkeletonLabel('featureSelection', 'data', 'details')).toBe('Loading Feature Selection...');
  });

  it('maps the dashboard section straight through to its dashboardTab', () => {
    const dashboardTabs: Array<
      'details' | 'comparison' | 'leaderboard' | 'tuning' | 'forecast' | 'whatif' | 'reconcile' | 'reports'
    > = ['details', 'comparison', 'leaderboard', 'tuning', 'forecast', 'whatif', 'reconcile', 'reports'];
    for (const tab of dashboardTabs) {
      expect(sectionSkeletonVariant('dashboard', 'data', tab)).toBe(tab);
    }
  });
});
