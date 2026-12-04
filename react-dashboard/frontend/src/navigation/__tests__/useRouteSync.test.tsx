/**
 * URL <-> navigation store sync in the Classic shell: a deep link sets the
 * store, a store change pushes the URL, back and forward move the store (also
 * right after a navigation), an old link is rewritten to the tab it now names,
 * and a path that names no location leaves the URL alone.
 */

import { StrictMode, type ReactNode } from 'react';
import { describe, it, expect, beforeEach } from 'vitest';
import { act, cleanup, renderHook, waitFor } from '@testing-library/react';
import { BrowserRouter } from 'react-router-dom';

import { useNavigationStore } from '../../store/navigationStore';
import { useRouteSync } from '../useRouteSync';

function wrapper({ children }: { children: ReactNode }) {
  return (
    <StrictMode>
      <BrowserRouter>{children}</BrowserRouter>
    </StrictMode>
  );
}

function mountAt(path: string) {
  window.history.replaceState(null, '', path);
  return renderHook(() => useRouteSync(), { wrapper });
}

const nav = () => useNavigationStore.getState();

beforeEach(() => {
  cleanup();
  useNavigationStore.setState({ mainSection: 'workflow', workflowTab: 'data', dashboardTab: 'details' });
});

describe('useRouteSync', () => {
  it.each(['backtest', 'explain', 'optimise', 'experiments'] as const)(
    'opens /dashboard/%s from a deep link and keeps the URL',
    (tab) => {
      mountAt(`/dashboard/${tab}`);
      expect(nav().mainSection).toBe('dashboard');
      expect(nav().dashboardTab).toBe(tab);
      expect(window.location.pathname).toBe(`/dashboard/${tab}`);
    },
  );

  it('pushes the URL when the store moves and follows back and forward', async () => {
    mountAt('/dashboard/comparison');
    act(() => nav().navigateToDashboard('explain'));
    await waitFor(() => expect(window.location.pathname).toBe('/dashboard/explain'));
    act(() => nav().navigateToDashboard('optimise'));
    await waitFor(() => expect(window.location.pathname).toBe('/dashboard/optimise'));

    act(() => window.history.back());
    await waitFor(() => expect(nav().dashboardTab).toBe('explain'));
    expect(window.location.pathname).toBe('/dashboard/explain');
    act(() => window.history.back());
    await waitFor(() => expect(nav().dashboardTab).toBe('comparison'));
    act(() => window.history.forward());
    await waitFor(() => expect(nav().dashboardTab).toBe('explain'));
    expect(window.location.pathname).toBe('/dashboard/explain');
  });

  it('keeps a second navigation made before the first has rendered', async () => {
    mountAt('/dashboard/comparison');
    act(() => {
      nav().navigateToDashboard('backtest');
    });
    act(() => {
      nav().navigateToDashboard('explain');
    });
    await waitFor(() => expect(window.location.pathname).toBe('/dashboard/explain'));
    expect(nav().dashboardTab).toBe('explain');
  });

  it('follows a back pressed straight after a navigation', async () => {
    mountAt('/dashboard/optimise');
    // The store moves and the user goes back before the router has rendered the new URL.
    act(() => {
      nav().navigateToDashboard('experiments');
    });
    act(() => window.history.back());
    await waitFor(() => expect(window.location.pathname).toBe('/dashboard/optimise'));
    await waitFor(() => expect(nav().dashboardTab).toBe('optimise'));
    // A later store change still reaches the URL.
    act(() => nav().navigateToDashboard('backtest'));
    await waitFor(() => expect(window.location.pathname).toBe('/dashboard/backtest'));
  });

  it.each([
    ['/dashboard/comparison/backtest', 'backtest'],
    ['/dashboard/details/shap', 'explain'],
    ['/dashboard/whatif/optimise', 'optimise'],
    ['/dashboard/leaderboard', 'comparison'],
  ] as const)('rewrites the old link %s to the tab it now names', async (link, tab) => {
    mountAt(link);
    expect(nav().dashboardTab).toBe(tab);
    await waitFor(() => expect(window.location.pathname).toBe(`/dashboard/${tab}`));
  });

  it('leaves a path that names no location (the /classic alias) until the user navigates', async () => {
    mountAt('/classic');
    expect(nav().mainSection).toBe('workflow');
    expect(window.location.pathname).toBe('/classic');
    act(() => nav().navigateToDashboard('experiments'));
    await waitFor(() => expect(window.location.pathname).toBe('/dashboard/experiments'));
  });
});
