/**
 * Dashboard tabs that were promoted out of another tab (or added as a new
 * destination): each has an id, a URL, a breadcrumb label, a loading label, a
 * Classic sidebar entry under Dashboard and a Spatial Hub station, and a link
 * that named the panel under its old home lands on the new tab.
 */

import { describe, it, expect, beforeEach } from 'vitest';
import { act, cleanup, fireEvent, render, renderHook } from '@testing-library/react';
import '@testing-library/jest-dom';

import { Sidebar } from '../../components/layout/Sidebar';
import { SECTIONS } from '../../preview-orbital/sections';
import { navToSectionId } from '../../preview-orbital/useOrbitalNav';
import { GROUP_ORDER, STATION_META, isResultDependent } from '../../preview-orbital/variations/hub/stationMeta';
import { useHubMode } from '../../preview-orbital/variations/hub/useHubMode';
import { sectionSkeletonLabel, sectionSkeletonVariant } from '../../sectionSkeleton';
import { DASHBOARD_TABS, useNavigationStore, type DashboardTab } from '../../store/navigationStore';
import { locationToBreadcrumb, locationToPath, pathToLocation, type NavLocation } from '../routes';

interface PromotedTab {
  id: DashboardTab;
  label: string;
  /** Paths that named the panel at its old home (or under an old id). */
  oldPaths: string[];
  /** Old `?section=` values the hub resolves to this tab. */
  oldSections: string[];
  /** False for a tab that works with no run loaded. */
  needsRun: boolean;
}

const TABS: PromotedTab[] = [
  {
    id: 'backtest',
    label: 'Backtest',
    oldPaths: ['/dashboard/comparison/backtest', '/dashboard/comparison/Backtest'],
    oldSections: [],
    needsRun: true,
  },
  {
    id: 'explain',
    label: 'Explain',
    oldPaths: ['/dashboard/details/shap', '/dashboard/details/relationships', '/dashboard/details/story'],
    oldSections: ['shap', 'relationships', 'story'],
    needsRun: true,
  },
  {
    id: 'optimise',
    label: 'Optimise',
    oldPaths: ['/dashboard/whatif/optimise', '/dashboard/whatif/optimize', '/dashboard/optimize'],
    oldSections: ['optimize'],
    needsRun: true,
  },
  {
    id: 'experiments',
    label: 'Experiments',
    oldPaths: [],
    oldSections: [],
    needsRun: false,
  },
];

const base: NavLocation = { mainSection: 'workflow', workflowTab: 'data', dashboardTab: 'details' };

beforeEach(() => {
  cleanup();
  window.history.replaceState(null, '', '/');
  useNavigationStore.setState({ mainSection: 'workflow', workflowTab: 'data', dashboardTab: 'details' });
});

describe.each(TABS)('dashboard tab $id', (tab) => {
  it('is a dashboard tab id with its own URL that round-trips', () => {
    expect(DASHBOARD_TABS).toContain(tab.id);
    const path = locationToPath({ ...base, mainSection: 'dashboard', dashboardTab: tab.id });
    expect(path).toBe(`/dashboard/${tab.id}`);
    expect(pathToLocation(path)).toEqual({ mainSection: 'dashboard', dashboardTab: tab.id });
  });

  it('has a breadcrumb and a loading label', () => {
    expect(locationToBreadcrumb({ ...base, mainSection: 'dashboard', dashboardTab: tab.id })).toEqual({
      section: 'Dashboard',
      tab: tab.label,
    });
    expect(sectionSkeletonLabel('dashboard', 'data', tab.id)).toBe(`Loading ${tab.label}...`);
    expect(sectionSkeletonVariant('dashboard', 'data', tab.id)).toBe(tab.id);
  });

  it('lands on the new tab from a link that named its old home', () => {
    for (const path of tab.oldPaths) {
      expect(pathToLocation(path), path).toEqual({ mainSection: 'dashboard', dashboardTab: tab.id });
    }
  });

  it('is listed in the Classic sidebar under Dashboard and navigates', () => {
    render(<Sidebar collapsed={false} onToggleCollapsed={() => {}} />);
    const item = document.querySelector(`[data-nav-id="${tab.id}"]`) as HTMLElement;
    expect(item).toBeInTheDocument();
    // The row carries its label (jsdom has no CSS, so the compact-rail short label reads too).
    expect(item).toHaveTextContent(tab.label);
    const group = item.closest('[data-nav-group]');
    expect(group).toHaveAttribute('data-nav-group', 'dashboard');
    fireEvent.click(item);
    expect(useNavigationStore.getState().mainSection).toBe('dashboard');
    expect(useNavigationStore.getState().dashboardTab).toBe(tab.id);
    expect(item).toHaveAttribute('aria-current', 'page');
  });

  it('is a lazy Spatial Hub station with a card', () => {
    const section = SECTIONS.find((s) => s.id === tab.id);
    expect(section?.label).toBe(tab.label);
    expect(GROUP_ORDER).toContain(section!.group);
    // React.lazy components carry the lazy element type.
    expect((section!.Component as unknown as { $$typeof: symbol }).$$typeof).toBe(Symbol.for('react.lazy'));
    expect(STATION_META[tab.id].blurb.length).toBeGreaterThan(10);
    expect(isResultDependent(section!.group, tab.id)).toBe(tab.needsRun);
    expect(navToSectionId('dashboard', 'data', tab.id)).toBe(tab.id);
  });

  it('opens from the hub deep link and writes its own ?section=', () => {
    window.history.replaceState(null, '', `/?section=${tab.id}`);
    const { result, unmount } = renderHook(() => useHubMode());
    expect(result.current.mode).toBe('focus');
    expect(result.current.activeSectionId).toBe(tab.id);
    expect(useNavigationStore.getState().dashboardTab).toBe(tab.id);
    unmount();

    window.history.replaceState(null, '', '/');
    const fresh = renderHook(() => useHubMode());
    act(() => fresh.result.current.launch(tab.id));
    expect(window.location.search).toBe(`?section=${tab.id}`);
  });

  it('opens from an old hub ?section= value', () => {
    for (const old of tab.oldSections) {
      window.history.replaceState(null, '', `/?section=${old}`);
      const { result, unmount } = renderHook(() => useHubMode());
      expect(result.current.activeSectionId, old).toBe(tab.id);
      expect(window.location.search, old).toBe(`?section=${tab.id}`);
      unmount();
    }
  });
});

describe('hub station order', () => {
  it('keeps SECTIONS contiguous per group', () => {
    const rank = SECTIONS.map((s) => GROUP_ORDER.indexOf(s.group));
    expect(rank).toEqual([...rank].sort((a, b) => a - b));
  });

  it('lists every dashboard tab as a station', () => {
    for (const id of DASHBOARD_TABS) {
      expect(SECTIONS.some((s) => s.id === id), id).toBe(true);
    }
  });
});
