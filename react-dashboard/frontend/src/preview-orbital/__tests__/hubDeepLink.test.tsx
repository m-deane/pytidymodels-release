import { act, renderHook, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';

import { useNavigationStore } from '../../store/navigationStore';
import { useToastStore } from '../../components/ui/toastStore';
import { SECTIONS } from '../sections';
import { navToSectionId } from '../useOrbitalNav';
import { GROUP_ORDER } from '../variations/hub/stationMeta';
import { useHubMode } from '../variations/hub/useHubMode';

describe('hub Feature Selection plumbing', () => {
  beforeEach(() => {
    window.history.replaceState(null, '', '/');
    useNavigationStore.getState().setMainSection('workflow');
  });

  it('keeps SECTIONS contiguous per group in GROUP_ORDER (monotonic ordinals)', () => {
    const rank = SECTIONS.map((s) => GROUP_ORDER.indexOf(s.group));
    expect(rank).toEqual([...rank].sort((a, b) => a - b));
    expect(SECTIONS.findIndex((s) => s.id === 'featureSelection')).toBe(
      SECTIONS.findIndex((s) => s.id === 'exploration') + 1,
    );
  });

  it('registers forecast as a Models-group section', () => {
    const f = SECTIONS.find((s) => s.id === 'forecast');
    expect(f?.group).toBe('Models');
    expect(f?.label).toBe('Forecast');
  });

  it('round-trips dashboardTab forecast without falling back to details', () => {
    expect(navToSectionId('dashboard', 'data', 'forecast')).toBe('forecast');
    expect(navToSectionId('dashboard', 'data', 'bogus')).toBe('details');
  });

  it('maps navigation state to the featureSelection section', () => {
    expect(navToSectionId('featureSelection', 'data', 'details')).toBe('featureSelection');
  });

  it('launches the station named by ?section= on mount', () => {
    window.history.replaceState(null, '', '/?section=featureSelection');
    const { result } = renderHook(() => useHubMode());
    expect(result.current.mode).toBe('focus');
    expect(result.current.activeSectionId).toBe('featureSelection');
    expect(useNavigationStore.getState().mainSection).toBe('featureSelection');
  });

  it('opens Compare for an old ?section=leaderboard link and rewrites the URL', () => {
    window.history.replaceState(null, '', '/?a=1&section=leaderboard#top');
    const { result } = renderHook(() => useHubMode());
    expect(result.current.mode).toBe('focus');
    expect(result.current.activeSectionId).toBe('comparison');
    expect(useNavigationStore.getState().mainSection).toBe('dashboard');
    expect(useNavigationStore.getState().dashboardTab).toBe('comparison');
    expect(window.location.search).toBe('?a=1&section=comparison');
    expect(window.location.hash).toBe('#top');
  });

  it('ignores an unknown ?section= and stays on the overview', () => {
    window.history.replaceState(null, '', '/?section=bogus');
    const { result } = renderHook(() => useHubMode());
    act(() => {});
    expect(result.current.mode).toBe('overview');
  });

  it('launch writes ?section=<id> and goHome clears it', async () => {
    const { result } = renderHook(() => useHubMode());
    expect(window.location.search).toBe('');
    act(() => result.current.launch('featureSelection'));
    expect(window.location.search).toBe('?section=featureSelection');
    act(() => result.current.goHome());
    expect(result.current.mode).toBe('overview');
    // H-P1-9: launch pushes a history entry, so goHome pops it (async popstate).
    await waitFor(() => expect(window.location.search).toBe(''));
  });

  it('H-P0-1: setActiveSection from outside the hub chrome leaves the overview', () => {
    const { result } = renderHook(() => useHubMode());
    expect(result.current.mode).toBe('overview');
    act(() => useNavigationStore.getState().setHubHome(false));
    expect(result.current.mode).toBe('focus');
  });

  it('ignores invalid ids and preserves other params and the hash', () => {
    window.history.replaceState(null, '', '/?a=1&section=exploration#top');
    const { result } = renderHook(() => useHubMode());
    act(() => result.current.launch('bogus' as never));
    expect(window.location.search).toBe('?a=1&section=exploration');
    act(() => result.current.launch('featureSelection'));
    expect(window.location.search).toBe('?a=1&section=featureSelection');
    expect(window.location.hash).toBe('#top');
    act(() => result.current.goHome());
    expect(window.location.search).toBe('?a=1');
    expect(window.location.hash).toBe('#top');
  });

  it('U42: Back steps through the stations visited, then to the overview', async () => {
    const { result } = renderHook(() => useHubMode());
    const before = window.history.length;
    act(() => result.current.launch('comparison'));
    act(() => result.current.launch('forecast'));
    act(() => result.current.launch('explain'));
    // One history entry per station, not one for the whole visit.
    expect(window.history.length).toBe(before + 3);
    expect(window.location.search).toBe('?section=explain');

    act(() => window.history.back());
    await waitFor(() => expect(result.current.activeSectionId).toBe('forecast'));
    expect(result.current.mode).toBe('focus');
    // Arriving by Back adds no entry of its own.
    expect(window.history.length).toBe(before + 3);

    act(() => window.history.back());
    await waitFor(() => expect(result.current.activeSectionId).toBe('comparison'));

    act(() => window.history.back());
    await waitFor(() => expect(result.current.mode).toBe('overview'));
    expect(window.location.search).toBe('');
  });

  it('U42: Back to hub after a station to station move keeps the stations in history', async () => {
    const { result } = renderHook(() => useHubMode());
    act(() => result.current.launch('comparison'));
    act(() => result.current.launch('forecast'));
    act(() => result.current.goHome());
    expect(result.current.mode).toBe('overview');
    expect(window.location.search).toBe('');
    act(() => window.history.back());
    await waitFor(() => expect(result.current.mode).toBe('focus'));
    expect(result.current.activeSectionId).toBe('forecast');
  });

  it('U42: an unknown ?section= raises one notice', () => {
    useToastStore.getState().clearToasts();
    window.history.replaceState(null, '', '/?section=bogus');
    renderHook(() => useHubMode());
    const toasts = useToastStore.getState().toasts;
    expect(toasts).toHaveLength(1);
    expect(toasts[0].title).toBe('That page does not exist');
    expect(toasts[0].message).toContain('?section=bogus');
  });

  it('does not write the URL on the initial overview render', () => {
    window.history.replaceState(null, '', '/?a=1');
    renderHook(() => useHubMode());
    expect(window.location.search).toBe('?a=1');
  });
});
