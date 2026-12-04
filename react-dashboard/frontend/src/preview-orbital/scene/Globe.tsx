/**
 * Globe — the SOLID, SHADED PLANET at the heart of the Orbital backdrop.
 *
 * Adapted from the v1-orbital hero but driven by AUTHORITATIVE app state (a
 * SceneState ref) rather than a decorative telemetry signal. Four cheap layers
 * (a handful of draw calls, laptop-iGPU friendly):
 *
 *   1. CORE       — an opaque, lit sphere whose per-vertex "landMask" darkens
 *                   broad "ocean" bands so the surface has tonal structure under
 *                   the light rig (it reads as volume when static).
 *   2. ATMOSPHERE — a slightly larger BACK-SIDE sphere with a fresnel falloff
 *                   (onBeforeCompile GLSL patch). Brightest at the silhouette —
 *                   the single biggest "this is a sphere, not a disc" cue. Its
 *                   intensity rises when the app `hasResults` (alive) and dims
 *                   when idle (calm).
 *   3. GRATICULE  — a faint lat/long overlay for the technical read.
 *   4. POINTS     — a thin surface dusting so the data texture survives.
 *
 * Every frame the core + atmosphere ease their hue toward the active section's
 * group hue and the atmosphere eases its strength toward `state.atmosphere`; the
 * group spins at `state.spin`. Under `frozen` (prefers-reduced-motion) the loop
 * snaps to the static target and never rotates.
 *
 * The fresnel is a tiny GLSL patch on the standard material — no postprocessing,
 * no EffectComposer, so it is StrictMode-remount safe.
 */
import { useMemo, useRef } from 'react';

import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';

import type { ScenePalette, SceneState } from './sceneState';

export interface GlobeProps {
  radius: number;
  /** Latest eased target derived from app state (active group + hasResults). */
  stateRef: React.RefObject<SceneState>;
  /** Latest scene palette read from the active theme's CSS tokens. */
  paletteRef: React.RefObject<ScenePalette>;
  /** When true, hold a static colour + no rotation (prefers-reduced-motion). */
  frozen: boolean;
}

const GRATICULE_LAT = 9; // parallels
const GRATICULE_LON = 18; // meridians
const POINT_COUNT = 900;

/** Build the lat/long graticule as a single BufferGeometry of line segments. */
function buildGraticule(radius: number): THREE.BufferGeometry {
  const positions: number[] = [];
  const r = radius * 1.004;

  const pushSeg = (a: THREE.Vector3, b: THREE.Vector3): void => {
    positions.push(a.x, a.y, a.z, b.x, b.y, b.z);
  };
  const onSphere = (latDeg: number, lonDeg: number): THREE.Vector3 => {
    const phi = (90 - latDeg) * (Math.PI / 180);
    const theta = (lonDeg + 180) * (Math.PI / 180);
    const sinPhi = Math.sin(phi);
    return new THREE.Vector3(
      -r * sinPhi * Math.cos(theta),
      r * Math.cos(phi),
      r * sinPhi * Math.sin(theta),
    );
  };

  for (let i = 1; i < GRATICULE_LAT; i++) {
    const lat = -90 + (180 * i) / GRATICULE_LAT;
    let prev = onSphere(lat, -180);
    for (let lon = -180 + 6; lon <= 180; lon += 6) {
      const cur = onSphere(lat, lon);
      pushSeg(prev, cur);
      prev = cur;
    }
  }
  for (let j = 0; j < GRATICULE_LON; j++) {
    const lon = -180 + (360 * j) / GRATICULE_LON;
    let prev = onSphere(-90, lon);
    for (let lat = -90 + 4; lat <= 90; lat += 4) {
      const cur = onSphere(lat, lon);
      pushSeg(prev, cur);
      prev = cur;
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  return geom;
}

/** Evenly-ish distributed surface points via a Fibonacci sphere. */
function buildPoints(radius: number): THREE.BufferGeometry {
  const positions = new Float32Array(POINT_COUNT * 3);
  const golden = Math.PI * (3 - Math.sqrt(5));
  const r = radius * 1.006;
  for (let i = 0; i < POINT_COUNT; i++) {
    const y = 1 - (i / (POINT_COUNT - 1)) * 2;
    const rad = Math.sqrt(1 - y * y);
    const theta = golden * i;
    positions[i * 3] = Math.cos(theta) * rad * r;
    positions[i * 3 + 1] = y * r;
    positions[i * 3 + 2] = Math.sin(theta) * rad * r;
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  return geom;
}

/** Core sphere geometry carrying a per-vertex "landMask" attribute (0..1). */
function buildCoreGeometry(radius: number): THREE.SphereGeometry {
  const geom = new THREE.SphereGeometry(radius, 96, 64);
  const pos = geom.getAttribute('position');
  const mask = new Float32Array(pos.count);
  const v = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i).normalize();
    const n =
      Math.sin(v.x * 3.1 + 0.7) * Math.cos(v.y * 2.4 - 0.4) +
      Math.sin(v.z * 4.2 + 1.9) * 0.6 +
      Math.cos((v.x + v.z) * 2.0) * 0.4;
    mask[i] = THREE.MathUtils.clamp(0.5 + n * 0.32, 0, 1);
  }
  geom.setAttribute('landMask', new THREE.BufferAttribute(mask, 1));
  return geom;
}

/** Parse a CSS colour into the supplied THREE.Color, tolerating bad input. */
function applyCss(target: THREE.Color, css: string, fallback: string): void {
  try {
    target.set(css);
  } catch {
    target.set(fallback);
  }
}

export function Globe({ radius, stateRef, paletteRef, frozen }: GlobeProps) {
  const groupRef = useRef<THREE.Group>(null);
  const pointsMatRef = useRef<THREE.PointsMaterial>(null);
  const gratMatRef = useRef<THREE.LineBasicMaterial>(null);

  // Shared uniform refs the onBeforeCompile patches write to each frame. Seeded
  // to the emerald defaults so the first frame is in-theme before the palette
  // read lands (and exactly emerald when the theme is emerald).
  const coreTint = useRef({ value: new THREE.Color('#1f8a6d') });
  const seaTint = useRef({ value: new THREE.Color('#0c2030') });
  const atmoTint = useRef({ value: new THREE.Color('#2dd4a7') });
  // Atmosphere strength uniform (calm → alive); the fresnel multiplies by this.
  const atmoStrength = useRef({ value: 0.9 });

  const graticule = useMemo(() => buildGraticule(radius), [radius]);
  const points = useMemo(() => buildPoints(radius), [radius]);
  const coreGeom = useMemo(() => buildCoreGeometry(radius), [radius]);
  const atmoGeom = useMemo(() => new THREE.SphereGeometry(radius * 1.085, 64, 48), [radius]);

  // Reusable scratch colours so we never allocate inside the frame loop.
  const land = useMemo(() => new THREE.Color(), []);
  const sea = useMemo(() => new THREE.Color(), []);
  const atmo = useMemo(() => new THREE.Color(), []);
  const line = useMemo(() => new THREE.Color(), []);

  const onCoreCompile = (shader: THREE.WebGLProgramParametersWithUniforms): void => {
    shader.uniforms.uLand = coreTint.current;
    shader.uniforms.uSea = seaTint.current;
    shader.vertexShader =
      'attribute float landMask;\nvarying float vLand;\n' +
      shader.vertexShader.replace(
        '#include <begin_vertex>',
        '#include <begin_vertex>\n vLand = landMask;',
      );
    shader.fragmentShader =
      'uniform vec3 uLand;\nuniform vec3 uSea;\nvarying float vLand;\n' +
      shader.fragmentShader
        .replace(
          '#include <color_fragment>',
          '#include <color_fragment>\n vec3 surf = mix(uSea, uLand, smoothstep(0.42, 0.62, vLand));\n diffuseColor.rgb *= surf;',
        )
        .replace(
          '#include <emissivemap_fragment>',
          '#include <emissivemap_fragment>\n totalEmissiveRadiance += uLand * 0.045 * smoothstep(0.5, 0.85, vLand);',
        );
  };

  const onAtmoCompile = (shader: THREE.WebGLProgramParametersWithUniforms): void => {
    shader.uniforms.uAtmo = atmoTint.current;
    shader.uniforms.uStrength = atmoStrength.current;
    shader.vertexShader =
      'varying vec3 vWN;\nvarying vec3 vVP;\n' +
      shader.vertexShader.replace(
        '#include <project_vertex>',
        '#include <project_vertex>\n vWN = normalize(mat3(modelViewMatrix) * normalize(position));\n vVP = normalize(-mvPosition.xyz);',
      );
    shader.fragmentShader =
      'uniform vec3 uAtmo;\nuniform float uStrength;\nvarying vec3 vWN;\nvarying vec3 vVP;\n' +
      shader.fragmentShader.replace(
        '#include <dithering_fragment>',
        '#include <dithering_fragment>\n float fres = pow(1.0 - abs(dot(vWN, vVP)), 3.2);\n gl_FragColor = vec4(uAtmo, fres * 0.9 * uStrength);',
      );
  };

  useFrame((_state, delta) => {
    const target = stateRef.current;
    const palette = paletteRef.current;
    const dt = Math.min(delta, 0.05);

    // SUBTLE per-section hue nudge: a few degrees around Workflow's anchor so the
    // four groups stay distinguishable WITHOUT overriding the theme. Tiny, so the
    // theme colour (signal/glow/grid) always dominates.
    const hueNudge = THREE.MathUtils.clamp((target.hue - 162) / 180, -1, 1) * (14 / 360);

    // Base colours come from the ACTIVE PALETTE (the theme's scene tokens), then
    // get the subtle categorical nudge. Emerald's tokens reproduce the original
    // look; every other theme re-tints the whole planet.
    applyCss(land, palette.signal, '#34d399'); // lit body ← theme signal
    land.offsetHSL(hueNudge, 0, 0.06); // lift toward a lit surface
    applyCss(sea, palette.graticule, '#1c2a42'); // deep "ocean" ← grid/valley token
    sea.offsetHSL(hueNudge, 0, 0);
    applyCss(atmo, palette.signal, '#2dd4a7'); // rim halo ← theme signal
    atmo.offsetHSL(hueNudge, 0, 0);
    applyCss(line, palette.contourLine, '#34d399'); // graticule / points ← minor grid
    line.offsetHSL(hueNudge, 0, 0);
    const ease = frozen ? 1 : Math.min(1, dt * 2.5);

    coreTint.current.value.lerp(land, ease);
    seaTint.current.value.lerp(sea, ease);
    atmoTint.current.value.lerp(atmo, ease);
    atmoStrength.current.value += (target.atmosphere - atmoStrength.current.value) * ease;
    if (pointsMatRef.current) pointsMatRef.current.color.lerp(line, ease);
    if (gratMatRef.current) gratMatRef.current.color.lerp(line, ease);

    if (!frozen && groupRef.current) {
      groupRef.current.rotation.y += target.spin * dt;
    }
  });

  return (
    <group ref={groupRef}>
      {/* CORE — opaque, lit, shaded planet body. The volumetric read. The base
          colour is a NEUTRAL light grey (no hue) so the themed uLand/uSea uniforms
          (multiplied in the shader patch) own the surface hue — a green base would
          tug every theme back toward emerald — while preserving the original
          surface brightness. Emissive is a near-black neutral; the shader adds the
          themed uLand glow on top. No castShadow/receiveShadow: this sphere was
          the only shadow caster AND receiver in the scene (no real-time shadow
          map is enabled — see SceneCanvas.tsx), and a smooth convex sphere
          self-shadowing under one directional light has no visible contribution;
          ContactShadows already fakes the grounding shadow cheaply. */}
      <mesh geometry={coreGeom}>
        <meshStandardMaterial
          color="#cfd6d2"
          emissive="#0a0e14"
          emissiveIntensity={1}
          roughness={0.86}
          metalness={0.04}
          onBeforeCompile={onCoreCompile}
        />
      </mesh>

      {/* ATMOSPHERE — back-side fresnel rim. Brightest at the silhouette. */}
      <mesh geometry={atmoGeom}>
        <meshBasicMaterial
          color="#2dd4a7"
          side={THREE.BackSide}
          transparent
          blending={THREE.AdditiveBlending}
          depthWrite={false}
          toneMapped={false}
          onBeforeCompile={onAtmoCompile}
        />
      </mesh>

      {/* Lat/long graticule — etched reference grid on the surface. */}
      <lineSegments geometry={graticule}>
        <lineBasicMaterial
          ref={gratMatRef}
          color="#34d399"
          transparent
          opacity={0.14}
          depthWrite={false}
        />
      </lineSegments>

      {/* Surface point dusting — the technical/data texture. */}
      <points geometry={points}>
        <pointsMaterial
          ref={pointsMatRef}
          color="#a7f3d0"
          size={0.012}
          sizeAttenuation
          transparent
          opacity={0.45}
          depthWrite={false}
        />
      </points>
    </group>
  );
}
