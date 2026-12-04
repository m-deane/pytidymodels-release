/**
 * useContainerWidth — measure an element's own rendered width.
 *
 * Container-relative (NOT viewport-relative): the workflow builder can render
 * inside a 50/50 Show-Code split, so panels must lay themselves out from their
 * own box width, never `window.innerWidth`. Backed by ResizeObserver with a
 * synchronous first measurement so the very first paint already has the real
 * width (avoids a single-column → two-column flash on mount).
 */

import { useCallback, useLayoutEffect, useRef, useState } from 'react';

export function useContainerWidth<T extends HTMLElement = HTMLElement>(): {
  ref: (node: T | null) => void;
  width: number;
} {
  const [width, setWidth] = useState(0);
  const nodeRef = useRef<T | null>(null);
  const observerRef = useRef<ResizeObserver | null>(null);

  const measure = useCallback((node: T | null) => {
    if (node) {
      const next = node.getBoundingClientRect().width;
      setWidth((prev) => (Math.abs(prev - next) > 0.5 ? next : prev));
    }
  }, []);

  // Callback ref: (re)wire the ResizeObserver whenever the node identity changes.
  const ref = useCallback(
    (node: T | null) => {
      if (observerRef.current) {
        observerRef.current.disconnect();
        observerRef.current = null;
      }
      nodeRef.current = node;
      if (!node) return;

      // Synchronous first read so the first render already knows the width.
      measure(node);

      if (typeof ResizeObserver !== 'undefined') {
        const observer = new ResizeObserver((entries) => {
          const entry = entries[0];
          if (!entry) return;
          const next =
            entry.contentRect?.width ?? entry.target.getBoundingClientRect().width;
          setWidth((prev) => (Math.abs(prev - next) > 0.5 ? next : prev));
        });
        observer.observe(node);
        observerRef.current = observer;
      }
    },
    [measure],
  );

  // Safety net: re-measure after layout in case fonts/scrollbars shifted width
  // before the observer attached (jsdom has no ResizeObserver by default).
  useLayoutEffect(() => {
    if (nodeRef.current) measure(nodeRef.current);
  }, [measure]);

  return { ref, width };
}
