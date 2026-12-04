/**
 * useScrollProgress — read scroll progress 0–1 from SmoothScrollProvider context.
 *
 * Returns a stable ref whose .current is updated each scroll event.
 * Stays at 0 on the static tier (SmoothScrollProvider never mounts its listener).
 */
import { useScrollContext } from './scrollContext';
import type { MutableRefObject } from 'react';

export function useScrollProgress(): MutableRefObject<number> {
  return useScrollContext().progressRef;
}
