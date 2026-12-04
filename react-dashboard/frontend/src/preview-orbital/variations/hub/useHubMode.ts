/**
 * useHubMode — local overview-vs-focus state for the Spatial Hub.
 *
 * The hub is a "home you launch from and return to". Mode is LOCAL UI intent,
 * not global route state: the active section (bridged to the real
 * navigationStore) keeps tracking the last-visited tab, so the SECTION SELECTION
 * is preserved across reload/deep-link, while a `home` flag decides whether the
 * hub is showing the OVERVIEW (mode A) or the FOCUSED station tab (mode B).
 *
 * The focused station is mirrored to `?section=<id>` and the param is removed on
 * goHome, so a reload mid-task reopens the same station via the deep-link effect
 * below. Each station visited is a history entry (Back steps through them, then
 * to the overview). The initial overview render never writes.
 *
 *   - Mount: start at the OVERVIEW (home), regardless of any persisted tab.
 *   - launch(id): move the real nav to that section AND drop home → FOCUS.
 *   - goHome(): raise home → OVERVIEW (the section stays selected underneath,
 *     so re-launching the same station is a single click).
 */
import { useCallback, useEffect, useRef, useState } from 'react';

import { toast } from '../../../components/ui/toastStore';
import { isKnownPath, unknownAddressNotice } from '../../../navigation/routes';
import { useNavigationStore } from '../../../store/navigationStore';
import { useOrbitalNav } from '../../useOrbitalNav';
import { SECTIONS } from '../../sections';
import type { SectionId } from '../../types';

export type HubMode = 'overview' | 'focus';

export interface HubModeState {
  mode: HubMode;
  /** The section the focus view shows (and the hub's "last visited"). */
  activeSectionId: SectionId;
  /**
   * The station most recently launched, or null if none has been this session.
   * Used to restore focus to the originating station card when goHome() returns
   * to the overview, so a keyboard/SR user lands back where they left.
   */
  lastLaunchedId: SectionId | null;
  /** Open a station: select it in the real nav and switch to focus. */
  launch: (id: SectionId) => void;
  /** Return to the overview without losing the active section. */
  goHome: () => void;
}

/** Marker on the history entry this hook pushes when the overview becomes a focus. */
const FOCUS_ENTRY = 'hubFocus';
/** Marker on every history entry this hook pushes for a station. */
const STATION_ENTRY = 'hubStation';

function isSectionId(id: string | null): id is SectionId {
  return id !== null && SECTIONS.some((sec) => sec.id === id);
}

/**
 * Stations that were merged into another one. An old `?section=` link opens
 * the station that now carries the content (the Leaderboard is part of
 * Compare), and the URL is rewritten to that station's id.
 */
const LEGACY_SECTION_IDS: Readonly<Record<string, SectionId>> = {
  leaderboard: 'comparison',
  // Views that left Model Details for the Explain station.
  shap: 'explain',
  relationships: 'explain',
  story: 'explain',
  // American spelling of the Optimise station.
  optimize: 'optimise',
};

/** The station a `?section=` value names, following legacy ids; null if none. */
function resolveSectionParam(raw: string | null): SectionId | null {
  if (raw === null) return null;
  if (isSectionId(raw)) return raw;
  return Object.prototype.hasOwnProperty.call(LEGACY_SECTION_IDS, raw)
    ? LEGACY_SECTION_IDS[raw]
    : null;
}

function currentSectionParam(): SectionId | null {
  try {
    return resolveSectionParam(new URLSearchParams(window.location.search).get('section'));
  } catch {
    return null;
  }
}

/** How a station change is written to history. */
type HistoryWrite = 'replace' | 'push-focus' | 'push-station';

/**
 * Mirror the focused station into the address bar (`?section=<id>`), or drop the
 * param when `id` is null. Other params, the path and the hash are preserved; an
 * id that is not a known section is ignored, and an address that already names
 * `id` is left alone (so a Back / Forward that the address bar has already made
 * never adds an entry). `push-focus` adds the entry for an overview to station
 * move (marked so goHome can pop it); `push-station` adds one for a station to
 * station move, so Back steps through the stations visited; `replace` rewrites
 * the current entry.
 */
function syncSectionParam(id: string | null, write: HistoryWrite = 'replace'): void {
  try {
    if (id !== null && !isSectionId(id)) return;
    const url = new URL(window.location.href);
    if (id === null) url.searchParams.delete('section');
    else url.searchParams.set('section', id);
    const next = `${url.pathname}${url.search}${url.hash}`;
    const here = `${window.location.pathname}${window.location.search}${window.location.hash}`;
    if (next === here) return;
    if (write === 'replace') {
      window.history.replaceState(window.history.state, '', next);
      return;
    }
    // H-P1-9: the overview to station entry is marked, so goHome can pop it and
    // Safari's swipe-back returns to the overview instead of leaving the app.
    window.history.pushState(
      { ...(window.history.state ?? {}), [FOCUS_ENTRY]: write === 'push-focus', [STATION_ENTRY]: true },
      '',
      next,
    );
  } catch {
    /* no window / history unavailable: URL sync is best-effort */
  }
}

/** Longest piece of a mistyped address quoted back to the user. */
const MAX_QUOTED_ADDRESS = 80;

/**
 * The notice for an address the hub cannot open as written: a path that names
 * no page, or a `?section=` that names no station. Null when the address is fine.
 */
export function hubUnknownAddressNotice(
  pathname: string,
  search: string,
): { title: string; message: string } | null {
  let raw: string | null = null;
  try {
    raw = new URLSearchParams(search).get('section');
  } catch {
    raw = null;
  }
  if (raw !== null && resolveSectionParam(raw) === null) {
    return unknownAddressNotice(`?section=${raw.slice(0, MAX_QUOTED_ADDRESS)}`, 'the Spatial Hub overview');
  }
  if (!isKnownPath(pathname)) {
    return unknownAddressNotice(pathname.slice(0, MAX_QUOTED_ADDRESS), 'the Spatial Hub overview');
  }
  return null;
}

export function useHubMode(): HubModeState {
  const { activeSectionId, setActiveSection } = useOrbitalNav();
  // H-P0-1: overview-vs-focus lives in navigationStore so setActiveSection (the
  // call every pipeline node, results row and palette jump makes) drops it.
  // Always open on the overview: the hub is the home you return to.
  const home = useNavigationStore((s) => s.hubHome);
  const setHubHome = useNavigationStore((s) => s.setHubHome);
  const [lastLaunchedId, setLastLaunchedId] = useState<SectionId | null>(null);

  // Refs: whether the previous commit was the overview, and whether the focus
  // being entered came from a deep link (replace, never push).
  const wasHome = useRef(true);
  const fromDeepLink = useRef(false);

  const launch = useCallback(
    (id: SectionId): void => {
      setActiveSection(id);
      setLastLaunchedId(id);
    },
    [setActiveSection],
  );

  // Fresh mount always starts on the overview, even if the store survived a
  // StrictMode remount or a previous hub visit in this document.
  useEffect(() => {
    setHubHome(true);
  }, [setHubHome]);

  // Deep link: `/?section=<id>` launches that station once on mount (used by
  // the classic shell's "Spatial Hub" link so the current section carries over).
  // A legacy id launches its replacement; the focus effect below then rewrites
  // the param with replaceState.
  useEffect(() => {
    const wanted = currentSectionParam();
    if (wanted !== null) {
      fromDeepLink.current = true;
      launch(wanted);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Keep the URL in step with focus. Entering a station from the overview and
  // moving from one station to another each add a history entry, so Back steps
  // through the stations visited and then returns to the overview. A deep link
  // rewrites the entry it arrived on.
  useEffect(() => {
    if (home) {
      wasHome.current = true;
      return;
    }
    if (fromDeepLink.current) syncSectionParam(activeSectionId, 'replace');
    else syncSectionParam(activeSectionId, wasHome.current ? 'push-focus' : 'push-station');
    fromDeepLink.current = false;
    wasHome.current = false;
  }, [home, activeSectionId]);

  // A mistyped or stale link opens the overview; say that it did not match. The
  // address is read on the first render, before any effect rewrites it.
  const [openedNotice] = useState(() =>
    hubUnknownAddressNotice(window.location.pathname, window.location.search),
  );
  const unknownAddressTold = useRef(false);
  useEffect(() => {
    if (unknownAddressTold.current || !openedNotice) return;
    unknownAddressTold.current = true;
    toast.warning(openedNotice.title, openedNotice.message);
  }, [openedNotice]);

  // H-P1-9: browser back (Safari edge swipe) from a focused station returns to
  // the overview; forward re-opens the station named by the URL.
  useEffect(() => {
    const onPop = (): void => {
      const wanted = currentSectionParam();
      if (wanted !== null) setActiveSection(wanted);
      else setHubHome(true);
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, [setActiveSection, setHubHome]);

  const goHome = useCallback((): void => {
    // Raise the overview at once. If the station was entered straight from the
    // overview, popping that entry keeps history symmetric (the popstate handler
    // above drops the param). After station to station moves the overview is a
    // new entry, so Back returns to the station just left.
    setHubHome(true);
    try {
      if (window.history.state?.[FOCUS_ENTRY] === true) {
        window.history.back();
        return;
      }
      if (window.history.state?.[STATION_ENTRY] === true) {
        const url = new URL(window.location.href);
        url.searchParams.delete('section');
        window.history.pushState(
          { ...(window.history.state ?? {}), [FOCUS_ENTRY]: false, [STATION_ENTRY]: false },
          '',
          `${url.pathname}${url.search}${url.hash}`,
        );
        return;
      }
    } catch {
      /* fall through to the direct path */
    }
    syncSectionParam(null);
  }, [setHubHome]);

  return {
    mode: home ? 'overview' : 'focus',
    activeSectionId,
    lastLaunchedId,
    launch,
    goHome,
  };
}
