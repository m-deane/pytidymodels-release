/**
 * Pointer-Events edge drawer.
 *
 * Leading (`left`) and trailing (`right`) sheets track the finger 1:1 after a
 * short axis hysteresis, rubber-band past the open and closed edges, and hand
 * the release velocity to `flickSpring` or `sheetSpring`. Projection picks the
 * nearer of open vs closed:
 *
 *   projected = current + (v / 1000) * 0.998 / (1 - 0.998)
 *
 * Under reduced motion the hook is a no-op: no drag, no slide, the sheet
 * jumps to the end state. `MotionConfig reducedMotion="user"` remains the
 * app-level switch; this hook reads it via `useReducedMotion`.
 */
import {
  useCallback,
  useLayoutEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import {
  animate,
  useMotionValue,
  useReducedMotion,
  useTransform,
  type MotionValue,
} from 'framer-motion';

import { springForRelease, sheetSpring } from './springs';

export type DrawerEdge = 'left' | 'right';

const HYSTERESIS_PX = 10;
const RUBBER_COEFFICIENT = 0.55;
const VELOCITY_WINDOW_MS = 100;

export function rubberband(
  overshoot: number,
  dimension: number,
  coefficient = RUBBER_COEFFICIENT,
): number {
  if (overshoot <= 0 || dimension <= 0) return 0;
  return (1 - 1 / ((overshoot * coefficient) / dimension + 1)) * dimension;
}

/** Momentum projection from the design-system release formula. Units are px and px/s. */
export function projectRelease(current: number, velocityPxPerSec: number): number {
  return current + (velocityPxPerSec / 1000) * (0.998 / (1 - 0.998));
}

function bandTranslation(raw: number, closed: number): number {
  const min = Math.min(0, closed);
  const max = Math.max(0, closed);
  const dimension = Math.max(Math.abs(closed), 1);
  if (raw < min) return min - rubberband(min - raw, dimension);
  if (raw > max) return max + rubberband(raw - max, dimension);
  return raw;
}

interface DragSession {
  pointerId: number;
  startClientX: number;
  startClientY: number;
  startX: number;
  raw: number;
  active: boolean;
  samples: { x: number; t: number }[];
}

export interface UseEdgeDrawerOptions {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  edge: DrawerEdge;
}

export interface UseEdgeDrawerResult {
  /** True while the sheet should stay mounted (including the close spring). */
  present: boolean;
  reducedMotion: boolean;
  x: MotionValue<number>;
  scrimOpacity: MotionValue<number>;
  /** Attach to the sheet element so release math can measure its width. */
  bindSheet: (node: HTMLDivElement | null) => void;
  pointerHandlers: {
    onPointerDown: (event: ReactPointerEvent<HTMLDivElement>) => void;
    onPointerMove: (event: ReactPointerEvent<HTMLDivElement>) => void;
    onPointerUp: (event: ReactPointerEvent<HTMLDivElement>) => void;
    onPointerCancel: (event: ReactPointerEvent<HTMLDivElement>) => void;
  };
}

export function useEdgeDrawer({
  open,
  onOpenChange,
  edge,
}: UseEdgeDrawerOptions): UseEdgeDrawerResult {
  const reducedMotion = useReducedMotion() === true;
  const x = useMotionValue(0);
  const sheetRef = useRef<HTMLDivElement | null>(null);
  const sizeRef = useRef(320);
  const [present, setPresent] = useState(open);
  const dragRef = useRef<DragSession | null>(null);
  const controlsRef = useRef<ReturnType<typeof animate> | null>(null);
  const generation = useRef(0);
  const gestureOwns = useRef(false);
  const wasOpen = useRef(open);
  const openRef = useRef(open);
  const onOpenChangeRef = useRef(onOpenChange);
  const presentRef = useRef(present);

  if (open && !present) {
    setPresent(true);
  }

  const bindSheet = useCallback((node: HTMLDivElement | null) => {
    sheetRef.current = node;
  }, []);

  // Latest values for pointer handlers and the close-spring completion.
  // Written in layout (not render) so the animation effect below sees them
  // in the same commit, without tripping react-hooks/refs.
  useLayoutEffect(() => {
    openRef.current = open;
    onOpenChangeRef.current = onOpenChange;
    presentRef.current = present;
  }, [open, onOpenChange, present]);

  const closedOffset = useCallback(() => {
    const measured = sheetRef.current?.getBoundingClientRect().width ?? 0;
    if (measured > 8) sizeRef.current = measured;
    return edge === 'left' ? -sizeRef.current : sizeRef.current;
  }, [edge]);

  const scrimOpacity = useTransform(x, (value) => {
    const span = Math.max(sizeRef.current, 1);
    return 1 - Math.min(1, Math.abs(value) / span);
  });

  const stopControls = useCallback(() => {
    generation.current += 1;
    controlsRef.current?.stop();
    controlsRef.current = null;
  }, []);

  const springTo = useCallback(
    (target: number, velocity: number, after?: () => void) => {
      stopControls();
      const token = generation.current;
      if (reducedMotion) {
        x.set(target);
        after?.();
        return;
      }
      const controls = animate(x, target, springForRelease(velocity));
      controlsRef.current = controls;
      void controls.then(() => {
        if (generation.current !== token) return;
        after?.();
      });
    },
    [reducedMotion, stopControls, x],
  );

  useLayoutEffect(() => {
    if (gestureOwns.current) {
      gestureOwns.current = false;
      wasOpen.current = open;
      return undefined;
    }

    const closed = closedOffset();

    if (reducedMotion) {
      // Callers mount from `open` directly while reduced motion is on, so the
      // sheet jumps without a setState in this effect.
      x.set(open ? 0 : closed);
      wasOpen.current = open;
      return undefined;
    }

    if (open) {
      const current = x.get();
      const midFlight = Math.abs(current) > 1 && Math.abs(current - closed) > 1;
      if (!wasOpen.current && !midFlight) {
        x.set(closed);
      }
      wasOpen.current = true;
      if (Math.abs(x.get()) < 1) return undefined;
      const token = ++generation.current;
      const controls = animate(x, 0, sheetSpring);
      controlsRef.current = controls;
      return () => {
        if (gestureOwns.current) return;
        if (generation.current === token) generation.current += 1;
        controls.stop();
      };
    }

    const was = wasOpen.current;
    wasOpen.current = false;
    if (!was && !presentRef.current) return undefined;
    const token = ++generation.current;
    const controls = animate(x, closed, sheetSpring);
    controlsRef.current = controls;
    void controls.then(() => {
      if (generation.current !== token) return;
      if (!openRef.current) setPresent(false);
    });
    return () => {
      if (gestureOwns.current) return;
      if (generation.current === token) generation.current += 1;
      controls.stop();
    };
  }, [open, reducedMotion, closedOffset, x]);

  const endDrag = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      const session = dragRef.current;
      dragRef.current = null;
      if (!session || reducedMotion) return;
      if (session.active && event.currentTarget.hasPointerCapture(event.pointerId)) {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }
      if (!session.active) {
        // Pointerdown stopped the in-flight spring. A tap or a vertical
        // scroll must resume the open/closed settle instead of leaving x mid-way.
        const closed = closedOffset();
        const target = openRef.current ? 0 : closed;
        springTo(target, 0, () => {
          if (!openRef.current) setPresent(false);
        });
        return;
      }

      const samples = session.samples;
      let velocity = 0;
      if (samples.length >= 2) {
        const first = samples[0];
        const last = samples[samples.length - 1];
        const dt = last.t - first.t;
        if (dt >= 8) velocity = ((last.x - first.x) / dt) * 1000;
      }

      const closed = closedOffset();
      const projected = projectRelease(session.raw, velocity);
      const nextOpen = Math.abs(projected) <= Math.abs(projected - closed);
      const target = nextOpen ? 0 : closed;
      if (nextOpen !== openRef.current) {
        gestureOwns.current = true;
        onOpenChangeRef.current(nextOpen);
      }
      springTo(target, velocity, () => {
        if (!nextOpen) setPresent(false);
      });
    },
    [closedOffset, reducedMotion, springTo],
  );

  const onPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (reducedMotion || event.button !== 0) return;
      closedOffset();
      stopControls();
      dragRef.current = {
        pointerId: event.pointerId,
        startClientX: event.clientX,
        startClientY: event.clientY,
        startX: x.get(),
        raw: x.get(),
        active: false,
        samples: [{ x: event.clientX, t: event.timeStamp }],
      };
    },
    [closedOffset, reducedMotion, stopControls, x],
  );

  const onPointerMove = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      const session = dragRef.current;
      if (!session || reducedMotion || session.pointerId !== event.pointerId) return;
      const dx = event.clientX - session.startClientX;
      const dy = event.clientY - session.startClientY;
      if (!session.active) {
        if (Math.abs(dx) < HYSTERESIS_PX) return;
        if (Math.abs(dy) > Math.abs(dx)) {
          dragRef.current = null;
          const target = openRef.current ? 0 : closedOffset();
          springTo(target, 0, () => {
            if (!openRef.current) setPresent(false);
          });
          return;
        }
        session.active = true;
        event.currentTarget.setPointerCapture(event.pointerId);
      }
      session.raw = session.startX + dx;
      session.samples.push({ x: event.clientX, t: event.timeStamp });
      const cutoff = event.timeStamp - VELOCITY_WINDOW_MS;
      while (session.samples.length > 2 && session.samples[0].t < cutoff) {
        session.samples.shift();
      }
      x.set(bandTranslation(session.raw, closedOffset()));
    },
    [closedOffset, reducedMotion, springTo, x],
  );

  return {
    present: reducedMotion ? open : present,
    reducedMotion,
    x,
    scrimOpacity,
    bindSheet,
    pointerHandlers: {
      onPointerDown,
      onPointerMove,
      onPointerUp: endDrag,
      onPointerCancel: endDrag,
    },
  };
}
