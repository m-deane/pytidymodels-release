/**
 * SectionMarkers — ADDITIVE 3D nav affordance. One small lit node per section,
 * distributed around the orb. Pointer hover brightens + lifts the node; a click
 * calls onSelectSection(id). The active section's node holds a steady highlight.
 *
 * This is a BONUS layer: the shell owns authoritative keyboard navigation, so
 * the markers are decorative-plus-clickable, never the only way to navigate. The
 * whole group rides the planet's spin (it is mounted inside the spinning rig in
 * SceneCanvas) so the nodes stay pinned to the turning surface.
 *
 * Each node eases its own emissive + scale toward a target (hover / active /
 * rest) every frame; under `frozen` the targets snap once and never animate.
 *
 * Data layout: the per-node POSITIONAL + COLOUR data is memoised and treated as
 * immutable; the live three.js handles (the mesh + material the frame loop
 * mutates) live in a separate useRef-backed array so we never write through a
 * memoised value (react-hooks/immutability).
 */
import { useEffect, useMemo, useRef, useState } from 'react';

import { useFrame, type ThreeEvent } from '@react-three/fiber';
import * as THREE from 'three';

import type { Section, SectionGroup, SectionId } from '../types';
import { groupHueOffset } from './sceneState';
import type { ScenePalette } from './sceneState';

export interface SectionMarkersProps {
  radius: number;
  sections: Section[];
  activeSectionId: SectionId;
  onSelectSection: (id: SectionId) => void;
  /** Latest scene palette read from the active theme's CSS tokens. */
  paletteRef: React.RefObject<ScenePalette>;
  frozen: boolean;
}

/** Immutable per-node layout: where the marker sits + its categorical group. */
interface NodeLayout {
  id: SectionId;
  /** The section's group — drives the SUBTLE categorical hue nudge. */
  group: SectionGroup;
  /** Resting position on the sphere surface. */
  base: THREE.Vector3;
  /** Outward unit normal (lift direction on hover/active). */
  dir: THREE.Vector3;
}

/** Mutable per-node handle: the live three objects the frame loop drives. */
interface NodeHandle {
  mesh: THREE.Mesh | null;
  mat: THREE.MeshStandardMaterial | null;
}

/** Spread n points evenly over the sphere via a Fibonacci lattice. */
function fibonacciPoint(i: number, n: number, radius: number): THREE.Vector3 {
  const golden = Math.PI * (3 - Math.sqrt(5));
  const y = 1 - (i / Math.max(1, n - 1)) * 2;
  const rad = Math.sqrt(Math.max(0, 1 - y * y));
  const theta = golden * i;
  return new THREE.Vector3(Math.cos(theta) * rad, y, Math.sin(theta) * rad).multiplyScalar(radius);
}

export function SectionMarkers({
  radius,
  sections,
  activeSectionId,
  onSelectSection,
  paletteRef,
  frozen,
}: SectionMarkersProps) {
  const [hovered, setHovered] = useState<SectionId | null>(null);

  const nodeGeom = useMemo(() => new THREE.SphereGeometry(radius * 0.03, 16, 16), [radius]);

  const layout = useMemo<NodeLayout[]>(() => {
    const surface = radius * 1.05;
    return sections.map((section, i) => ({
      id: section.id,
      group: section.group,
      base: fibonacciPoint(i, sections.length, surface),
      dir: fibonacciPoint(i, sections.length, surface).normalize(),
    }));
  }, [sections, radius]);

  // Live three handles keyed by section id. A ref (not memoised data) populated
  // ONLY in the callback refs (commit phase) and read ONLY in useFrame (outside
  // render) — never touched during render (react-hooks/refs).
  const handlesRef = useRef<Map<SectionId, NodeHandle>>(new Map());

  // Scratch colours so the frame loop never allocates.
  const scratch = useMemo(() => new THREE.Color(), []);
  const rest = useMemo(() => new THREE.Color(), []);

  useFrame((_state, delta) => {
    const ease = frozen ? 1 : Math.min(1, delta * 8);
    const palette = paletteRef.current;
    const handles = handlesRef.current;

    // The marker base colour comes from the active theme's accent, recomputed
    // every frame so a palette switch re-tints the nodes. Each node gets a SUBTLE
    // categorical nudge so the four groups stay distinguishable without overriding
    // the theme (Ayu Owl markers read gold, never green).
    let baseRest = '#34d399';
    try {
      baseRest = palette.accent;
    } catch {
      baseRest = '#34d399';
    }

    for (let i = 0; i < layout.length; i++) {
      const node = layout[i];
      const handle = handles.get(node.id);
      const mesh = handle?.mesh;
      const mat = handle?.mat;
      if (!mesh || !mat) continue;

      const isActive = node.id === activeSectionId;
      const isHover = node.id === hovered;
      const lift = isActive ? 0.14 : isHover ? 0.09 : 0;
      const scale = isActive ? 1.55 : isHover ? 1.3 : 1;
      const emissive = isActive ? 1.4 : isHover ? 1.0 : 0.35;

      // Position: ease from the base surface point outward along the normal.
      const tx = node.base.x + node.dir.x * radius * lift;
      const ty = node.base.y + node.dir.y * radius * lift;
      const tz = node.base.z + node.dir.z * radius * lift;
      mesh.position.x += (tx - mesh.position.x) * ease;
      mesh.position.y += (ty - mesh.position.y) * ease;
      mesh.position.z += (tz - mesh.position.z) * ease;

      mesh.scale.setScalar(mesh.scale.x + (scale - mesh.scale.x) * ease);

      // Themed rest colour + the subtle per-group hue nudge.
      try {
        rest.set(baseRest);
      } catch {
        rest.set('#34d399');
      }
      rest.offsetHSL(groupHueOffset(node.group) / 360, 0, 0);

      // Brighter, lighter emissive when active/hovered.
      scratch.copy(rest);
      if (isActive || isHover) scratch.offsetHSL(0, 0, 0.12);
      mat.emissive.lerp(scratch, ease);
      mat.color.lerp(rest, ease);
      mat.emissiveIntensity += (emissive - mat.emissiveIntensity) * ease;
    }
  });

  const handleOver =
    (id: SectionId) =>
    (e: ThreeEvent<PointerEvent>): void => {
      e.stopPropagation();
      setHovered(id);
      document.body.style.cursor = 'pointer';
    };

  const handleOut = (e: ThreeEvent<PointerEvent>): void => {
    e.stopPropagation();
    setHovered(null);
    document.body.style.cursor = '';
  };

  // Safety net: if this component unmounts while a marker is still hovered
  // (section swap, route change, hub -> focus transition), pointerOut never
  // fires and the cursor would otherwise be stuck as 'pointer' forever. This
  // does not run on normal hover changes (empty deps => mount/unmount only),
  // so it never fights with handleOver/handleOut's own resets.
  useEffect(() => {
    return () => {
      document.body.style.cursor = '';
    };
  }, []);

  const handleClick =
    (id: SectionId) =>
    (e: ThreeEvent<MouseEvent>): void => {
      e.stopPropagation();
      onSelectSection(id);
    };

  /** Ensure (and return) the mutable handle for a node id. */
  const ensureHandle = (id: SectionId): NodeHandle => {
    let h = handlesRef.current.get(id);
    if (!h) {
      h = { mesh: null, mat: null };
      handlesRef.current.set(id, h);
    }
    return h;
  };

  return (
    <group>
      {layout.map((node) => (
        <mesh
          key={node.id}
          geometry={nodeGeom}
          position={node.base}
          ref={(m) => {
            ensureHandle(node.id).mesh = m;
          }}
          onPointerOver={handleOver(node.id)}
          onPointerOut={handleOut}
          onClick={handleClick(node.id)}
        >
          <meshStandardMaterial
            ref={(mat) => {
              ensureHandle(node.id).mat = mat;
            }}
            color="#34d399"
            emissive="#34d399"
            emissiveIntensity={0.35}
            roughness={0.4}
            metalness={0.1}
            toneMapped={false}
          />
        </mesh>
      ))}
    </group>
  );
}
