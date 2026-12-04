/**
 * Shared scroll context — separated from SmoothScrollProvider.tsx so that
 * a file mixing a hook export and a component export does not trigger the
 * react-refresh/only-export-components ESLint rule.
 */
import { createContext, useContext, useRef } from 'react';

export type ScrollContextValue = {
  /** Mutable ref carrying scroll progress 0–1 of #main-content. */
  progressRef: React.MutableRefObject<number>;
};

export const ScrollContext = createContext<ScrollContextValue | null>(null);

/**
 * Consume the scroll progress ref. Returns a stable ref whose `.current`
 * is 0–1. Stays at 0 when SmoothScrollProvider is not mounted or on the
 * static tier.
 */
export function useScrollContext(): ScrollContextValue {
  const ctx = useContext(ScrollContext);
  // Provide a no-op fallback when called outside a SmoothScrollProvider.
  // We create a stable ref via useRef here because hooks must always run.
  const fallbackRef = useRef<number>(0);
  return ctx ?? { progressRef: fallbackRef };
}
