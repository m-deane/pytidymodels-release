/**
 * URL <-> navigation-store mapping contract (UI redesign Phase 1b).
 *
 * Locks the deep-linking / breadcrumb behaviour: every Section -> Tab location
 * round-trips through the URL, unknown paths fall back safely, and the
 * breadcrumb labels match the canonical sections/tabs.
 */

import { describe, it, expect } from 'vitest';

import {
  locationToPath,
  pathToLocation,
  locationToBreadcrumb,
  type NavLocation,
} from '../routes';
import { WORKFLOW_TABS, DASHBOARD_TABS } from '../../store/navigationStore';

const base: NavLocation = {
  mainSection: 'workflow',
  workflowTab: 'data',
  dashboardTab: 'details',
};

describe('locationToPath', () => {
  it('maps workflow tabs', () => {
    expect(locationToPath({ ...base, mainSection: 'workflow', workflowTab: 'data' })).toBe('/workflow/data');
    expect(locationToPath({ ...base, mainSection: 'workflow', workflowTab: 'build' })).toBe('/workflow/build');
  });

  it('maps exploration', () => {
    expect(locationToPath({ ...base, mainSection: 'exploration' })).toBe('/exploration');
  });

  it('maps every dashboard tab', () => {
    for (const tab of DASHBOARD_TABS) {
      expect(locationToPath({ ...base, mainSection: 'dashboard', dashboardTab: tab })).toBe(`/dashboard/${tab}`);
    }
  });
});

describe('pathToLocation', () => {
  it('parses workflow paths', () => {
    expect(pathToLocation('/workflow/data')).toEqual({ mainSection: 'workflow', workflowTab: 'data' });
    expect(pathToLocation('/workflow/build')).toEqual({ mainSection: 'workflow', workflowTab: 'build' });
  });

  it('parses exploration', () => {
    expect(pathToLocation('/exploration')).toEqual({ mainSection: 'exploration' });
  });

  it('parses feature selection once', () => {
    expect(pathToLocation('/feature-selection')).toEqual({ mainSection: 'featureSelection' });
    expect(locationToPath({ ...base, mainSection: 'featureSelection' })).toBe('/feature-selection');
  });

  it('parses recipes', () => {
    expect(pathToLocation('/recipes')).toEqual({ mainSection: 'recipes' });
    expect(locationToPath({ ...base, mainSection: 'recipes' })).toBe('/recipes');
  });

  it('parses every dashboard tab', () => {
    for (const tab of DASHBOARD_TABS) {
      expect(pathToLocation(`/dashboard/${tab}`)).toEqual({ mainSection: 'dashboard', dashboardTab: tab });
    }
  });

  it('falls back safely on unknown / malformed paths', () => {
    expect(pathToLocation('/')).toEqual({ mainSection: 'workflow', workflowTab: 'data' });
    expect(pathToLocation('/nope')).toEqual({ mainSection: 'workflow', workflowTab: 'data' });
    expect(pathToLocation('/workflow/bogus')).toEqual({ mainSection: 'workflow', workflowTab: 'data' });
    expect(pathToLocation('/dashboard/bogus')).toEqual({ mainSection: 'dashboard', dashboardTab: 'details' });
    expect(pathToLocation('/dashboard')).toEqual({ mainSection: 'dashboard', dashboardTab: 'details' });
  });
});

describe('round-trip', () => {
  it('path -> location -> path is stable for all real destinations', () => {
    const paths = [
      ...WORKFLOW_TABS.map((t) => `/workflow/${t}`),
      '/exploration',
      '/feature-selection',
      '/recipes',
      ...DASHBOARD_TABS.map((t) => `/dashboard/${t}`),
    ];
    for (const path of paths) {
      const loc = { ...base, ...pathToLocation(path) };
      expect(locationToPath(loc)).toBe(path);
    }
  });
});

describe('locationToBreadcrumb', () => {
  it('shows Section › Tab for workflow + dashboard', () => {
    expect(locationToBreadcrumb({ ...base, mainSection: 'workflow', workflowTab: 'build' })).toEqual({
      section: 'Workflow',
      tab: 'Build & Execute',
    });
    expect(locationToBreadcrumb({ ...base, mainSection: 'dashboard', dashboardTab: 'comparison' })).toEqual({
      section: 'Dashboard',
      tab: 'Model Comparison',
    });
  });

  it('shows a section-only crumb for exploration (no sub-tab)', () => {
    expect(locationToBreadcrumb({ ...base, mainSection: 'exploration' })).toEqual({
      section: 'Data Exploration',
      tab: null,
    });
  });
});
