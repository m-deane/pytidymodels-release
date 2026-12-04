/**
 * useReducedMotion — subscribes to the OS "reduce motion" setting and re-renders
 * when it changes. The scene reads this flag to FREEZE its per-frame motion
 * (planet spin, arc spawning, marker easing, colour easing) so nothing animates
 * at all — only the manual drag-orbit remains.
 *
 * Self-contained under scene/ — a local copy of the standard media-query hook
 * so the scene carries no cross-tree dependency.
 */
import { useEffect, useState } from 'react';

const QUERY = '(prefers-reduced-motion: reduce)';

function readPreference(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia(QUERY).matches
  );
}

export function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState<boolean>(readPreference);

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia(QUERY);
    const onChange = (e: MediaQueryListEvent): void => setReduced(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  return reduced;
}
