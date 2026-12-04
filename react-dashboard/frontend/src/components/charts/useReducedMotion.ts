/**
 * useReducedMotion — reads the `prefers-reduced-motion` media query and keeps it
 * live. Charts pass the result into `plotTheme(isDark, { reducedMotion })` so
 * Plotly filter transitions are disabled for users who request reduced motion
 * (roadmap CD-10 / §2.7). SSR-safe (defaults to false when `matchMedia` is
 * unavailable).
 */
import { useEffect, useState } from 'react';

const QUERY = '(prefers-reduced-motion: reduce)';

export function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState<boolean>(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return false;
    return window.matchMedia(QUERY).matches;
  });

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mql = window.matchMedia(QUERY);
    const onChange = () => setReduced(mql.matches);
    // Safari < 14 uses addListener/removeListener.
    if (mql.addEventListener) {
      mql.addEventListener('change', onChange);
      return () => mql.removeEventListener('change', onChange);
    }
    mql.addListener(onChange);
    return () => mql.removeListener(onChange);
  }, []);

  return reduced;
}

export default useReducedMotion;
