/**
 * L2: the Leaderboard lives inside the Compare tab.
 *
 * - The dashboard tab list has no separate 'leaderboard' tab.
 * - An old `/dashboard/leaderboard` link resolves to the Compare tab rather
 *   than falling through to the default (Model Details) landing.
 * - The left sidebar offers no Leaderboard destination.
 */
import { describe, expect, it } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';

import { DASHBOARD_TABS } from '../../../../store/navigationStore';
import { pathToLocation } from '../../../../navigation/routes';
import { Sidebar } from '../../../../components/layout/Sidebar';

describe('L2 leaderboard merged into compare', () => {
  it('has no standalone leaderboard dashboard tab', () => {
    expect(DASHBOARD_TABS as readonly string[]).not.toContain('leaderboard');
    expect(DASHBOARD_TABS).toContain('comparison');
  });

  it('routes an old /dashboard/leaderboard link to the compare tab', () => {
    expect(pathToLocation('/dashboard/leaderboard')).toEqual({
      mainSection: 'dashboard',
      dashboardTab: 'comparison',
    });
  });

  it('shows no Leaderboard entry in the sidebar', () => {
    render(<Sidebar collapsed={false} onToggleCollapsed={() => {}} />);
    const nav = screen.getByRole('navigation', { name: 'Primary' });
    expect(within(nav).queryAllByText('Leaderboard')).toHaveLength(0);
    expect(within(nav).getAllByText('Model Comparison').length).toBeGreaterThan(0);
  });
});
