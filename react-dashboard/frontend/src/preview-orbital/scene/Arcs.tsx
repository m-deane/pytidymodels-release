/**
 * Arcs — the animated "data flow" layer that makes the planet read as ALIVE
 * once the app `hasResults`. When there are no results the scene is calm: arc
 * activity eases to 0 and the pool drains to empty (no flows).
 *
 * A fixed POOL of great-circle arcs (no per-spawn allocation). Each slot owns a
 * pre-sized line geometry + a stable THREE.Line + a stable head-marker mesh, all
 * created once in useMemo and added via <primitive>. When a slot is (re)spawned
 * we recompute a great-circle polyline between two random hubs and reset its
 * lifecycle. Per frame each live arc grows a head along its path, then fades, then
 * frees its slot. A bright leading marker rides the head.
 *
 * Driven by the SceneState ref:
 *   - hue      → arc emissive HUE, shared with the globe (active group tint).
 *   - activity → spawn cadence + base brightness. 0 = idle (no flows).
 *
 * Under `frozen` (reduced motion) the scheduler is disabled; if activity > 0 a
 * static set of fully-drawn arcs is held at a constant colour, otherwise the
 * pool stays empty — nothing animates either way.
 */
import { useLayoutEffect, useMemo, useRef } from 'react';

import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';

import { greatCircleArc, latLongToVec3, arcAngle, HUBS } from './geo';

import type { ScenePalette, SceneState } from './sceneState';

export interface ArcsProps {
  radius: number;
  stateRef: React.RefObject<SceneState>;
  /** Latest scene palette read from the active theme's CSS tokens. */
  paletteRef: React.RefObject<ScenePalette>;
  frozen: boolean;
}

const POOL_SIZE = 12;
const SEGMENTS = 64; // points per arc polyline
const GROW_SPEED = 1.35; // fraction of the path drawn per second
const FADE_SPEED = 0.9; // opacity decay per second once fully grown
const HOLD = 0.25; // seconds held fully drawn before fading

interface ArcSlot {
  positions: Float32Array; // (SEGMENTS+1) * 3
  geometry: THREE.BufferGeometry;
  line: THREE.Line;
  lineMat: THREE.LineBasicMaterial;
  head: THREE.Mesh;
  headMat: THREE.MeshBasicMaterial;
  active: boolean;
  /** 0 = growing, 1 = holding, 2 = fading. */
  phase: number;
  grow: number; // 0..1 head progress
  hold: number; // seconds elapsed in hold
  alpha: number; // current opacity
  peak: number; // opacity ceiling for this arc (activity-scaled)
}

function pickHubPair(): [number, number] {
  const a = Math.floor(Math.random() * HUBS.length);
  let b = Math.floor(Math.random() * HUBS.length);
  if (b === a) b = (b + 1) % HUBS.length;
  return [a, b];
}

/** Apply a CSS colour string to `target`, tolerating unparseable input. */
function applyCss(target: THREE.Color, css: string, fallback: string): void {
  try {
    target.set(css);
  } catch {
    target.set(fallback);
  }
}

export function Arcs({ radius, stateRef, paletteRef, frozen }: ArcsProps) {
  const spawnAccum = useRef(0);
  const color = useMemo(() => new THREE.Color(), []);
  const headColor = useMemo(() => new THREE.Color(), []);
  const headGeom = useMemo(() => new THREE.SphereGeometry(radius * 0.02, 12, 12), [radius]);

  const slots = useMemo<ArcSlot[]>(() => {
    return Array.from({ length: POOL_SIZE }, () => {
      const positions = new Float32Array((SEGMENTS + 1) * 3);
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geometry.setDrawRange(0, 0);
      const lineMat = new THREE.LineBasicMaterial({
        color: new THREE.Color('#34d399'),
        transparent: true,
        opacity: 0,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      const headMat = new THREE.MeshBasicMaterial({
        color: new THREE.Color('#a7f3d0'),
        transparent: true,
        opacity: 0,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        toneMapped: false,
      });
      const line = new THREE.Line(geometry, lineMat);
      line.frustumCulled = false;
      const head = new THREE.Mesh(headGeom, headMat);
      head.visible = false;
      return {
        positions,
        geometry,
        line,
        lineMat,
        head,
        headMat,
        active: false,
        phase: 0,
        grow: 0,
        hold: 0,
        alpha: 0,
        peak: 0.85,
      };
    });
    // headGeom is stable for the component lifetime; intentionally excluded.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /** (Re)spawn a slot with a fresh great-circle path between two hubs. */
  const spawnSlot = (slot: ArcSlot, activity: number): void => {
    const [ai, bi] = pickHubPair();
    const start = latLongToVec3(HUBS[ai].lat, HUBS[ai].lon, radius);
    const end = latLongToVec3(HUBS[bi].lat, HUBS[bi].lon, radius);
    const ang = arcAngle(start, end);
    const lift = 0.22 + (ang / Math.PI) * 0.62;
    const pts = greatCircleArc(start, end, radius, SEGMENTS, lift);
    for (let i = 0; i < pts.length; i++) {
      slot.positions[i * 3] = pts[i][0];
      slot.positions[i * 3 + 1] = pts[i][1];
      slot.positions[i * 3 + 2] = pts[i][2];
    }
    (slot.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    slot.geometry.setDrawRange(0, 0);
    slot.active = true;
    slot.phase = 0;
    slot.grow = 0;
    slot.hold = 0;
    slot.alpha = 0;
    slot.peak = 0.4 + activity * 0.5;
    slot.head.position.set(pts[0][0], pts[0][1], pts[0][2]);
    slot.head.visible = true;
  };

  // Frozen: pre-fill the pool with static, fully-drawn arcs IF activity > 0.
  // Runs in useLayoutEffect (not render body) so the geometry/material mutation
  // is a proper commit-phase side effect, applied synchronously before paint to
  // avoid a one-frame flash of an empty pool.
  const initialisedFrozen = useRef(false);
  useLayoutEffect(() => {
    if (!frozen || initialisedFrozen.current) return;
    initialisedFrozen.current = true;
    const target = stateRef.current;
    const palette = paletteRef.current;
    if (target.activity > 0) {
      const frozenColor = new THREE.Color();
      applyCss(frozenColor, palette.signal, '#34d399');
      for (let s = 0; s < POOL_SIZE; s++) {
        const slot = slots[s];
        spawnSlot(slot, target.activity);
        slot.grow = 1;
        slot.phase = 1;
        slot.alpha = slot.peak;
        slot.geometry.setDrawRange(0, SEGMENTS + 1);
        slot.lineMat.opacity = slot.alpha;
        slot.lineMat.color.copy(frozenColor);
        slot.headMat.opacity = 0;
        slot.head.visible = false;
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [frozen]);

  useFrame((_state, delta) => {
    const target = stateRef.current;
    const palette = paletteRef.current;
    const dt = Math.min(delta, 0.05);

    // Arc LINE ← theme signal (the "live" colour); arc HEAD ← signal brightened
    // (a hot leading marker) so the flow reads cohesively in-theme: gold arcs for
    // Ayu Owl, cyan for Indigo, emerald for Emerald.
    applyCss(color, palette.signal, '#34d399');
    applyCss(headColor, palette.signal, '#34d399');
    headColor.offsetHSL(0, 0, 0.22);

    if (frozen) {
      for (let s = 0; s < POOL_SIZE; s++) {
        if (!slots[s].active) continue;
        slots[s].lineMat.color.copy(color);
        slots[s].headMat.color.copy(headColor);
      }
      return;
    }

    // Activity governs how many arcs we keep in flight. At 0 (idle) nothing
    // spawns and live arcs drain to empty — the planet goes calm.
    if (target.activity > 0) {
      const spawnRate = 0.5 + target.activity * 3.0; // arcs/sec
      spawnAccum.current += dt * spawnRate;
      while (spawnAccum.current >= 1) {
        spawnAccum.current -= 1;
        const free = slots.find((sl) => !sl.active);
        if (free) spawnSlot(free, target.activity);
      }
    } else {
      spawnAccum.current = 0;
    }

    for (let s = 0; s < POOL_SIZE; s++) {
      const slot = slots[s];
      if (!slot.active) continue;

      slot.lineMat.color.lerp(color, Math.min(1, dt * 3));
      slot.headMat.color.lerp(headColor, Math.min(1, dt * 3));

      if (slot.phase === 0) {
        slot.grow = Math.min(1, slot.grow + dt * GROW_SPEED);
        slot.alpha = Math.min(slot.peak, slot.alpha + dt * 2.2);
        const count = Math.max(2, Math.round(slot.grow * (SEGMENTS + 1)));
        slot.geometry.setDrawRange(0, count);
        const hi = Math.min(SEGMENTS, count - 1);
        slot.head.position.set(
          slot.positions[hi * 3],
          slot.positions[hi * 3 + 1],
          slot.positions[hi * 3 + 2],
        );
        slot.headMat.opacity = slot.alpha;
        if (slot.grow >= 1) slot.phase = 1;
      } else if (slot.phase === 1) {
        slot.hold += dt;
        slot.headMat.opacity = Math.max(0, slot.headMat.opacity - dt * 3);
        if (slot.headMat.opacity <= 0.01) slot.head.visible = false;
        if (slot.hold >= HOLD) slot.phase = 2;
      } else {
        slot.alpha = Math.max(0, slot.alpha - dt * FADE_SPEED);
        slot.head.visible = false;
        if (slot.alpha <= 0.01) {
          slot.active = false;
          slot.geometry.setDrawRange(0, 0);
        }
      }
      slot.lineMat.opacity = slot.alpha;
    }
  });

  return (
    <group>
      {slots.map((slot, i) => (
        <group key={i}>
          <primitive object={slot.line} />
          <primitive object={slot.head} />
        </group>
      ))}
    </group>
  );
}
