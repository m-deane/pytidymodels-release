/**
 * SceneCanvas — the lazy-loaded R3F scene (default export).
 *
 * Owns the single <Canvas> for the Orbital app-wide backdrop. Imported via
 * React.lazy from OrbitalScene.tsx and wrapped in <Suspense>, so three.js never
 * blocks first paint. The backdrop REACTS to authoritative app state:
 *
 *   - The active section's GROUP tints the planet/atmosphere/arcs/grid toward a
 *     colour-blind-safe per-group hue (see sceneState.ts), eased per frame.
 *   - When `hasResults` the planet is ALIVE — a confident spin, a bright
 *     atmosphere, flowing arcs. When false it is CALM/IDLE — a slow drift, a dim
 *     rim, no flows.
 *   - Optional section markers ride the surface; hover lifts them and a click
 *     calls onSelectSection (additive — the shell owns authoritative keyboard
 *     nav). This only fires when the CONSUMER lets pointer events reach the
 *     canvas — a consumer that wraps the scene in a pointer-events:none layer
 *     (the Spatial Hub does) makes the markers structurally unreachable, so
 *     the scene is decorative-only there regardless of this wiring.
 *
 * Hard R3F constraints honoured (this repo has hit all of them):
 *   - NO external asset fetch: the <Environment resolution> is built from
 *     in-scene <Lightformer> children only (NO preset / .hdr / files — those
 *     pull off a CDN and crash behind the deployed Space CSP).
 *   - NO @react-three/postprocessing / EffectComposer (crashes under StrictMode
 *     double-mount). Depth comes from fog + ContactShadows + scale + camera.
 *   - StrictMode-safe: every three object is created in child useMemo and
 *     disposed by R3F on unmount; the Canvas survives mount→unmount→remount.
 *   - Cost capped for 60fps on an iGPU: one core sphere, one atmosphere shell,
 *     one graticule, one point cloud, a 12-arc pool, 10 marker nodes, a small
 *     star field. dpr is clamped; no real-time shadow map (ContactShadows fakes
 *     the grounding shadow cheaply instead — see the light rig comment below).
 *
 * The eased SceneState target is written into a ref in an effect (never during
 * render) so the per-frame loops read fresh values WITHOUT remounting the Canvas
 * when props change. `frozen` (reduced motion) stops every useFrame motion; the
 * camera still orbits on manual drag.
 */
import { useEffect, useMemo, useRef } from 'react';

import {
  ContactShadows,
  Environment,
  Lightformer,
  PerspectiveCamera,
  Stars,
} from '@react-three/drei';
import { Canvas, invalidate, useFrame } from '@react-three/fiber';
import * as THREE from 'three';

import { Arcs } from './Arcs';
import { Globe } from './Globe';
import { SectionMarkers } from './SectionMarkers';
import {
  readScenePalette,
  resolveSceneState,
  type ScenePalette,
  type SceneState,
} from './sceneState';
import { useOrbitalTheme } from '../theme/useOrbitalTheme';

import type { OrbitalSceneProps, Section, SectionId } from '../types';

const RADIUS = 1.7;
/** Axial tilt of the whole planet rig — an off-axis read, like a real globe. */
const AXIAL_TILT = 0.41;

export interface SceneCanvasProps extends OrbitalSceneProps {
  frozen: boolean;
}

/**
 * Parse a CSS colour string into the supplied THREE.Color IN PLACE (mutates
 * `target`, zero allocation), tolerating the `rgba(...)` form
 * `getComputedStyle` returns for the glow token. Falls back to `fallback` when
 * unparseable. Mirrors the `applyCss` pattern already used by Globe.tsx /
 * Arcs.tsx so per-frame colour updates never allocate.
 */
function applyCss(target: THREE.Color, css: string, fallback: string): void {
  try {
    target.set(css);
  } catch {
    target.set(fallback);
  }
}

/**
 * Procedural studio lighting via in-scene Lightformers — NO external .hdr / CDN.
 * Soft, directional reflective shaping without a network round trip (which
 * crashes on the CSP'd Space). Resolution kept modest for iGPUs. The accent ring
 * is tinted by the active palette's signal so reflections read in-theme (gold for
 * Ayu Owl, steel for Mono, …) rather than always emerald.
 */
function StudioEnvironment({ ringColor }: { ringColor: string }) {
  return (
    <Environment resolution={256} frames={1}>
      <Lightformer
        form="rect"
        intensity={2.6}
        color="#bcd4e6"
        position={[-5, 4, 3]}
        scale={[8, 8, 1]}
        target={[0, 0, 0]}
      />
      <Lightformer
        form="rect"
        intensity={1.1}
        color="#1f3b4d"
        position={[5, -2, -4]}
        scale={[7, 7, 1]}
        target={[0, 0, 0]}
      />
      <Lightformer
        form="ring"
        intensity={1.8}
        color={ringColor}
        position={[3, 3, -5]}
        scale={[3, 3, 1]}
        target={[0, 0, 0]}
      />
    </Environment>
  );
}

/**
 * The tilted planet rig. The Globe owns its own Y spin; the section markers +
 * arcs live in a sibling group that spins at the same cadence (SpinningOverlay)
 * so they stay pinned to the turning surface. The axial tilt is applied ONCE on
 * this outer rig so spin axis and tilt compose correctly.
 */
function SceneContents({
  stateRef,
  paletteRef,
  frozen,
  sections,
  activeSectionId,
  onSelectSection,
}: {
  stateRef: React.RefObject<SceneState>;
  paletteRef: React.RefObject<ScenePalette>;
  frozen: boolean;
  sections: Section[];
  activeSectionId: OrbitalSceneProps['activeSectionId'];
  /** Resolved (never undefined) by the SceneCanvas default export — see there. */
  onSelectSection: (id: SectionId) => void;
}) {
  const overlayRef = useRef<THREE.Group>(null);

  return (
    <group rotation={[0, 0, AXIAL_TILT]}>
      {/* Globe spins itself; markers + arcs spin in a sibling group at the same
          cadence so everything tracks the surface. */}
      <Globe radius={RADIUS} stateRef={stateRef} paletteRef={paletteRef} frozen={frozen} />
      <SpinningOverlay groupRef={overlayRef} stateRef={stateRef} frozen={frozen}>
        <SectionMarkers
          radius={RADIUS}
          sections={sections}
          activeSectionId={activeSectionId}
          onSelectSection={onSelectSection}
          paletteRef={paletteRef}
          frozen={frozen}
        />
        <Arcs radius={RADIUS} stateRef={stateRef} paletteRef={paletteRef} frozen={frozen} />
      </SpinningOverlay>
    </group>
  );
}

/**
 * Overlay group that mirrors the globe's spin (about Y, at the eased SceneState
 * spin rate) so markers + arcs stay pinned to the surface as it turns. Holds
 * still under `frozen`.
 */
function SpinningOverlay({
  groupRef,
  stateRef,
  frozen,
  children,
}: {
  groupRef: React.RefObject<THREE.Group | null>;
  stateRef: React.RefObject<SceneState>;
  frozen: boolean;
  children: React.ReactNode;
}) {
  useFrame((_state, delta) => {
    if (frozen || !groupRef.current) return;
    const dt = Math.min(delta, 0.05);
    groupRef.current.rotation.y += stateRef.current.spin * dt;
  });
  return <group ref={groupRef}>{children}</group>;
}

/**
 * Themed rim fill light + atmospheric fog, driven imperatively from the palette
 * ref every frame so a palette switch re-tints them WITHOUT a Canvas remount and
 * WITHOUT parent React state (no cascading renders). The rim light back-lights
 * the planet in the active signal colour (so non-emerald themes are not lit
 * green); the fog recedes far geometry into the themed scene background.
 */
function ThemedLighting({ paletteRef }: { paletteRef: React.RefObject<ScenePalette> }) {
  const fillRef = useRef<THREE.DirectionalLight>(null);
  const fogRef = useRef<THREE.FogExp2>(null);

  // Scratch colours so the loop never allocates.
  const fillTarget = useMemo(() => new THREE.Color(), []);
  const fogTarget = useMemo(() => new THREE.Color(), []);

  useFrame(() => {
    const palette = paletteRef.current;
    // Mutate the pre-allocated scratch colours in place — zero per-frame
    // allocation (mirrors Globe.tsx / Arcs.tsx's applyCss pattern).
    applyCss(fillTarget, palette.signal, '#34d399');
    applyCss(fogTarget, palette.bgTo, '#0a0f1c');
    if (fillRef.current) fillRef.current.color.lerp(fillTarget, 0.1);
    if (fogRef.current) fogRef.current.color.lerp(fogTarget, 0.1);
  });

  return (
    <>
      {/* Atmospheric depth: far geometry recedes into the themed background. */}
      <fogExp2 ref={fogRef} attach="fog" args={[0x0a0f1c, 0.05]} />
      {/* Rim fill — the planet's back-light takes the active signal. */}
      <directionalLight ref={fillRef} position={[-4, 1, -5]} intensity={0.7} color="#34d399" />
    </>
  );
}

/** H-P0-3: the overview keeps animating for this long after the last input. */
const IDLE_RENDER_MS = 8000;
/** H-P0-3: capped redraw interval (about 30fps) instead of a 60 to 120Hz rAF loop. */
const TICK_MS = 33;

/**
 * IdleTicker — drives a capped, self-stopping redraw loop for a `frameloop="demand"`
 * canvas (H-P0-3). It invalidates about 30 times a second while the scene is
 * animating, then stops after IDLE_RENDER_MS without input or when the tab is
 * hidden, so an idle overview schedules no requestAnimationFrame at all. It also
 * pauses while any element scrolls (the planet sits under blurred, scrolling
 * panels, so redrawing it then is the worst moment to spend GPU).
 */
function IdleTicker({ enabled }: { enabled: boolean }): null {
  useEffect(() => {
    if (!enabled || typeof window === 'undefined') return undefined;
    let lastInput = performance.now();
    let scrollingUntil = 0;
    const bump = (): void => {
      lastInput = performance.now();
    };
    const onScroll = (): void => {
      scrollingUntil = performance.now() + 150;
    };
    const onVisible = (): void => {
      if (!document.hidden) bump();
    };
    const inputEvents = ['pointerdown', 'pointermove', 'wheel', 'touchstart', 'keydown'] as const;
    for (const name of inputEvents) {
      window.addEventListener(name, bump, { passive: true, capture: true });
    }
    window.addEventListener('scroll', onScroll, { passive: true, capture: true });
    document.addEventListener('visibilitychange', onVisible);
    const timer = window.setInterval(() => {
      const now = performance.now();
      if (document.hidden || now < scrollingUntil || now - lastInput > IDLE_RENDER_MS) return;
      invalidate();
    }, TICK_MS);
    return () => {
      window.clearInterval(timer);
      for (const name of inputEvents) window.removeEventListener(name, bump, { capture: true });
      window.removeEventListener('scroll', onScroll, { capture: true });
      document.removeEventListener('visibilitychange', onVisible);
    };
  }, [enabled]);
  return null;
}

/** Stable no-op used when a consumer omits the optional `onSelectSection`. */
function NOOP_SELECT_SECTION(): void {
  /* intentionally empty — decorative-only scene, no consumer handler wired. */
}

export default function SceneCanvas({
  activeSectionId,
  sections,
  onSelectSection,
  hasResults,
  frozen,
  isFocusMode = false,
}: SceneCanvasProps) {
  // The active palette id — drives the theme→palette read below. Switching it
  // re-resolves the scene colours WITHOUT remounting the Canvas (the Canvas does
  // not depend on `theme`; only the colour refs/snapshot do).
  const theme = useOrbitalTheme((s) => s.theme);
  // The "Gold Highlights" overlay toggle (see GoldHighlightToggle.tsx /
  // OrbitalPreviewApp.tsx) — flips `data-gold-highlights`, which themes.css uses
  // to re-skin --signal/--contour-line/--scene-glow. Read here too (not just
  // `theme`) so the palette-refresh effect below re-runs the moment it flips,
  // instead of leaving the 3D planet/arcs/markers stale until an unrelated
  // theme change forces a re-read.
  const goldHighlights = useOrbitalTheme((s) => s.goldHighlights);

  // onSelectSection is optional (see types.ts) — resolve a real function to
  // hand to SectionMarkers (whose prop is required) even when the consumer
  // doesn't wire one.
  const handleSelectSection = onSelectSection ?? NOOP_SELECT_SECTION;

  // The active section's group → the eased visual target. Recomputed whenever
  // the authoritative inputs change, written to a ref in an effect (never during
  // render) so the per-frame loops read fresh values without a Canvas remount.
  const activeGroup =
    sections.find((s) => s.id === activeSectionId)?.group ?? sections[0]?.group ?? 'Workflow';
  const stateRef = useRef<SceneState>(resolveSceneState(activeGroup, hasResults, frozen));
  useEffect(() => {
    stateRef.current = resolveSceneState(activeGroup, hasResults, frozen);
    // Discrete state change: request a short run of frames so the per-frame
    // eases (Globe/Arcs/Markers colour, spin, atmosphere strength) can visibly
    // settle even when frameloop="demand" (reduced motion / focus mode) would
    // otherwise render nothing further after this commit.
    invalidate(undefined, 45);
  }, [activeGroup, hasResults, frozen]);

  // DOM ref on the canvas wrapper → resolve the nearest `data-orbital-theme`
  // ancestor (set on the orbital root by OrbitalPreviewApp) and read its scene
  // tokens into a ref. We write the ref in an effect (post-commit, after the
  // attribute lands in the DOM) so getComputedStyle sees the NEW theme; this
  // mirrors the stateRef effect-writes-ref pattern so the Canvas never remounts.
  // The per-frame loops (Globe/Arcs/Markers + ThemedLighting below) read
  // paletteRef.current — no React state, so no cascading renders. Re-reads on
  // `goldHighlights` too, so the toggle re-tints the scene immediately.
  const wrapperRef = useRef<HTMLDivElement>(null);
  const paletteRef = useRef<ScenePalette>(readScenePalette(null));
  useEffect(() => {
    const root = wrapperRef.current?.closest('[data-orbital-theme]') ?? null;
    paletteRef.current = readScenePalette(root);
    invalidate(undefined, 45);
  }, [theme, goldHighlights]);

  // frameloop: render continuously ("always") only while the scene is both
  // animating AND actually visible. prefers-reduced-motion means the planet is
  // meant to hold still; focus mode means the scene sits mostly/fully behind an
  // opaque foreground surface. Either way a 60fps render loop buys nothing, so
  // drop to "demand" and rely on invalidate() (above, and drei's OrbitControls
  // which already invalidates on drag/damping) to redraw only when needed.
  // H-P0-3: never 'always'. The overview animates through IdleTicker's capped,
  // self-stopping invalidate loop; frozen / focus mode run no ticker at all.
  const frameloop = 'demand';
  const tickerEnabled = !frozen && !isFocusMode;
  // Coarse pointers (iPad) cap the pixel ratio lower: ProMotion + a 1.75 dpr
  // canvas under five blur layers is the idle cost the device pays all the time.
  const coarse =
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(pointer: coarse)').matches;

  return (
    <div ref={wrapperRef} style={{ position: 'absolute', inset: 0 }}>
      <Canvas
        dpr={coarse ? [1, 1.25] : [1, 1.75]}
        frameloop={frameloop}
        gl={{ antialias: true, alpha: true, powerPreference: 'high-performance' }}
        onCreated={({ gl }) => {
          gl.toneMapping = THREE.ACESFilmicToneMapping;
          gl.toneMappingExposure = 1.05;
          gl.setClearColor(0x000000, 0);
        }}
        style={{ position: 'absolute', inset: 0 }}
      >
        {/* Elevated, off-axis 3/4 camera — depth is obvious, never head-on. */}
        {/* The scene takes no pointer input (H-P0-3), so OrbitControls is gone;
            aim the camera at the planet explicitly instead. */}
        <PerspectiveCamera
          makeDefault
          position={[3.1, 2.0, 4.6]}
          fov={42}
          near={0.1}
          far={60}
          onUpdate={(self) => self.lookAt(0, 0, 0)}
        />
        <IdleTicker enabled={tickerEnabled} />

        {/* ----- Light rig: confident key / rim / fill so volume reads. The
            white key + cool point fill stay neutral; the rim FILL is themed in
            ThemedLighting so non-emerald palettes are not back-lit green. No
            real-time shadow map: the globe's core sphere was the only shadow
            caster AND receiver in the scene, and a smooth convex sphere
            self-shadowing under one directional light has no visible
            contribution — ContactShadows below already fakes the grounding
            shadow cheaply via a blurred texture. ----- */}
        <ambientLight intensity={0.22} />
        <directionalLight position={[5, 5, 4]} intensity={1.45} color="#eef4ff" />
        <pointLight position={[-3, -3, 3]} intensity={0.45} color="#93c5fd" />

        {/* Themed rim fill + fog, driven imperatively from paletteRef per frame
            (no setState, no remount). */}
        <ThemedLighting paletteRef={paletteRef} />

        {/* Neutral cool studio env — no green tint, so it never needs a per-theme
            re-bake; the planet's hue comes from the themed materials + rim fill. */}
        <StudioEnvironment ringColor="#9fb8cc" />

        {/* Faint star field for parallax depth behind the planet. */}
        <Stars
          radius={40}
          depth={30}
          count={1100}
          factor={3}
          saturation={0}
          fade
          speed={frozen ? 0 : 0.25}
        />

        <SceneContents
          stateRef={stateRef}
          paletteRef={paletteRef}
          frozen={frozen}
          sections={sections}
          activeSectionId={activeSectionId}
          onSelectSection={handleSelectSection}
        />

        {/* Grounding contact shadow on an invisible floor below the planet. A
            near-black graphite — palette-neutral, so it reads under every theme. */}
        <ContactShadows
          position={[0, -RADIUS * 1.55, 0]}
          opacity={0.42}
          scale={RADIUS * 6}
          blur={2.6}
          far={RADIUS * 3}
          color="#020617"
          resolution={512}
          frames={1}
        />
      </Canvas>
    </div>
  );
}
