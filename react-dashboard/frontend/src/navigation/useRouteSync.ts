/**
 * Bidirectional sync between `navigationStore` and the browser URL
 * (UI redesign Phase 1b).
 *
 * - The store stays the source of truth: every existing `navigateTo*` /
 *   `setMainSection` / `setDashboardTab` consumer keeps working untouched.
 * - When the store changes, the URL is rewritten to match (push), so deep
 *   tabs are bookmarkable / shareable.
 * - When the URL changes (back / forward / a pasted deep link), the store is
 *   updated to match, so the rest of the app reacts as before.
 *
 * One effect sees both sides and decides the direction from what changed since
 * it last ran: a new pathname means the URL moved and wins; otherwise a new
 * store location is pushed to the URL. Nothing is remembered between runs
 * except those two values, so a navigation the router drops (see the popstate
 * listener) cannot leave the two sides waiting on each other.
 */

import { useEffect, useRef } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';

import { useNavigationStore } from '../store/navigationStore';
import { locationToPath, pathToLocation } from './routes';

/** Move the store to the location `path` names. Fields the path does not encode are kept. */
function applyPathToStore(path: string): void {
  const next = pathToLocation(path);
  const state = useNavigationStore.getState();
  if (next.mainSection && next.mainSection !== state.mainSection) {
    state.setMainSection(next.mainSection);
  }
  if (next.workflowTab && next.workflowTab !== state.workflowTab) {
    state.setWorkflowTab(next.workflowTab);
  }
  if (next.dashboardTab && next.dashboardTab !== state.dashboardTab) {
    state.setDashboardTab(next.dashboardTab);
  }
}

export function useRouteSync(): void {
  const navigate = useNavigate();
  const { pathname } = useLocation();

  const mainSection = useNavigationStore((s) => s.mainSection);
  const workflowTab = useNavigationStore((s) => s.workflowTab);
  const dashboardTab = useNavigationStore((s) => s.dashboardTab);

  // The pathname and the store's path as of the previous run of the effect.
  const seen = useRef<{ pathname: string | null; storePath: string | null }>({
    pathname: null,
    storePath: null,
  });

  useEffect(() => {
    const storePath = locationToPath({ mainSection, workflowTab, dashboardTab });
    const pathChanged = seen.current.pathname !== pathname;
    const storeChanged = seen.current.storePath !== storePath;
    // The URL is only catching up with the store's previous location when the
    // new pathname is the path the store held last time. If the store has moved
    // on in the same render (a second click before the first navigation
    // committed), the store wins: letting the URL win would undo that click.
    const urlCatchingUp = storeChanged && pathname === seen.current.storePath;
    seen.current = { pathname, storePath };

    if (pathChanged && !urlCatchingUp) {
      // URL -> store (initial load, pasted deep link, back/forward). A pathname
      // the address bar has already left is an intermediate location of a
      // navigation still settling; the final one follows.
      if (pathname === window.location.pathname) applyPathToStore(pathname);
      return;
    }
    // store -> URL (any navigateTo*/setMainSection/setTab call anywhere in the app).
    if (storeChanged && storePath !== window.location.pathname) {
      navigate(storePath);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pathname, mainSection, workflowTab, dashboardTab]);

  // Back / forward: read the address bar itself. The router publishes a history
  // change in a transition, and one that follows a navigation still in flight
  // can settle on the pathname already rendered, so the effect above never sees
  // a change and the page would stay on the tab the user just left.
  useEffect(() => {
    const onPopState = () => applyPathToStore(window.location.pathname);
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);
}
