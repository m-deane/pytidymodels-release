/**
 * OrbitalScene — the app-wide 3D backdrop for the /orbital-app preview.
 *
 * A shaded, lit PLANET with a fresnel atmosphere that sits BEHIND the shell and
 * REACTS to authoritative app state:
 *   - The active section's GROUP tints the planet toward a colour-blind-safe
 *     per-group hue (Workflow / Explore / Models / Analyse).
 *   - When `hasResults` the planet is ALIVE (confident spin, bright atmosphere,
 *     flowing arcs); when false it is CALM/IDLE (slow drift, dim rim, no flows).
 *   - Section markers ride the surface; hover lifts them and a click calls
 *     onSelectSection (ADDITIVE — the shell owns authoritative keyboard
 *     navigation). Whether a click can ever actually reach a marker depends on
 *     the CONSUMER: this component + the inner canvas opt pointer events back
 *     in, but a consumer that wraps this whole component in its own
 *     pointer-events:none layer (the Spatial Hub does; see
 *     variations/hub/index.tsx) makes the markers structurally unreachable —
 *     in that case the scene is decorative only, regardless of this wiring.
 *
 * Robustness contract (this repo has hit every failure below):
 *   - The heavy <Canvas> lives in SceneCanvas.tsx and is React.lazy-loaded, so
 *     three.js never blocks first paint; ALL three.js / R3F imports stay inside
 *     scene/ so fiber's global-JSX augmentation never leaks into the shell.
 *   - Wrapped in a read-only ErrorBoundary: a WebGL context failure (or any
 *     scene error) falls back to a calm static backdrop instead of taking down
 *     the dashboard — the shell + real feature tabs keep working.
 *   - prefers-reduced-motion FREEZES all per-frame motion (a still, legible
 *     planet); the camera can still be drag-orbited.
 *   - The whole layer is pointer-events: none EXCEPT the inner canvas, which
 *     opts back in so the section markers CAN be clickable / the orb CAN be
 *     drag-orbited, PROVIDED the consumer doesn't re-block pointer events
 *     upstream of this component (see note above) — the wrapper here never
 *     steals clicks from chrome stacked outside it either way.
 */
import { Suspense, lazy } from 'react';

import { ErrorBoundary } from '../../components/ErrorBoundary';
import { useReducedMotion } from './useReducedMotion';

import type { OrbitalSceneProps } from '../types';

const SceneCanvas = lazy(() => import('./SceneCanvas'));

/**
 * A calm static placeholder shown while the Canvas chunk loads, and as the
 * no-WebGL / error baseline look. A faint radial emerald glow on the page
 * background — token-driven, no motion, no network.
 */
function BackdropFallback() {
  return (
    <div
      aria-hidden="true"
      style={{
        position: 'absolute',
        inset: 0,
        background:
          'radial-gradient(60% 60% at 62% 38%, color-mix(in srgb, var(--accent-text) 10%, transparent) 0%, transparent 70%)',
      }}
    />
  );
}

export function OrbitalScene(props: OrbitalSceneProps) {
  const reduced = useReducedMotion();

  // H-P1-2: reduced motion gets the static backdrop, not a frozen WebGL canvas
  // (no GPU context, no three.js chunk).
  if (reduced) {
    return (
      <div
        aria-hidden="true"
        style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}
        data-orbital-scene
        data-active={props.activeSectionId}
      >
        <BackdropFallback />
      </div>
    );
  }

  return (
    <div
      aria-hidden="true"
      style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}
      data-orbital-scene
      data-active={props.activeSectionId}
    >
      <ErrorBoundary level="component" fallback={<BackdropFallback />}>
        <Suspense fallback={<BackdropFallback />}>
          {/* The canvas opts pointer events back in so the markers stay
              clickable + the orb drag-orbits; the wrapper above stays
              pointer-events:none so the backdrop never steals UI clicks. */}
          <div style={{ position: 'absolute', inset: 0, pointerEvents: 'auto' }}>
            <SceneCanvas {...props} frozen={reduced} />
          </div>
        </Suspense>
      </ErrorBoundary>
    </div>
  );
}
