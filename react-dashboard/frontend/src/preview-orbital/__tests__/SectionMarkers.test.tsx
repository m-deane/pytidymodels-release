/**
 * SectionMarkers — cursor must never stay stuck as 'pointer' past the
 * component's own lifetime.
 *
 * Before this fix, handleOver set document.body.style.cursor = 'pointer' and
 * only handleOut (a pointerOut event) ever reset it. If the component
 * unmounted while a marker was still hovered (section swap, route change,
 * hub -> focus transition), pointerOut never fired and the cursor stayed
 * 'pointer' forever, even after the component was gone.
 *
 * This test drives the real onPointerOver/onPointerOut handlers (no faking
 * of internals) and asserts the unmount cleanup is a final safety net.
 *
 * @react-three/fiber's useFrame requires a live <Canvas> render tree (it
 * throws "R3F: Hooks can only be used within the Canvas component!" outside
 * one), which needs a WebGL context jsdom doesn't provide. Since this bug and
 * its fix live entirely in plain DOM/React state (document.body.style.cursor
 * + a useEffect cleanup), useFrame is stubbed to a no-op so the component can
 * be mounted directly via @testing-library/react without a full three.js
 * Canvas.
 */
import type { ComponentType, LazyExoticComponent } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render } from '@testing-library/react';

vi.mock('@react-three/fiber', () => ({
  useFrame: () => {},
}));

import { SectionMarkers } from '../scene/SectionMarkers';
import type { Section } from '../types';
import type { ScenePalette } from '../scene/sceneState';

const PALETTE: ScenePalette = {
  signal: '#34d399',
  glow: 'rgba(16, 185, 129, 0.10)',
  contourLine: '#34d399',
  contourMajor: '#2dd4bf',
  graticule: '#1c2a42',
  accent: '#34d399',
  bgFrom: '#0b1120',
  bgTo: '#0f172a',
};

const sections: Section[] = [
  {
    id: 'data',
    label: 'Data',
    group: 'Workflow',
    Component: (() => null) as unknown as LazyExoticComponent<ComponentType>,
  },
  {
    id: 'build',
    label: 'Build',
    group: 'Workflow',
    Component: (() => null) as unknown as LazyExoticComponent<ComponentType>,
  },
];

afterEach(() => {
  cleanup();
  document.body.style.cursor = '';
});

describe('SectionMarkers cursor lifecycle', () => {
  it('resets the cursor on hover-out as before (normal path unaffected)', () => {
    const { container } = render(
      <SectionMarkers
        radius={1}
        sections={sections}
        activeSectionId="data"
        onSelectSection={() => {}}
        paletteRef={{ current: PALETTE }}
        frozen={false}
      />,
    );

    const marker = container.querySelectorAll('mesh')[0];
    fireEvent.pointerOver(marker);
    expect(document.body.style.cursor).toBe('pointer');

    fireEvent.pointerOut(marker);
    expect(document.body.style.cursor).toBe('');
  });

  it('resets a stuck cursor on unmount even if pointerOut never fired', () => {
    const { container, unmount } = render(
      <SectionMarkers
        radius={1}
        sections={sections}
        activeSectionId="data"
        onSelectSection={() => {}}
        paletteRef={{ current: PALETTE }}
        frozen={false}
      />,
    );

    const marker = container.querySelectorAll('mesh')[0];
    fireEvent.pointerOver(marker);
    expect(document.body.style.cursor).toBe('pointer');

    // Simulate the component going away mid-hover (no pointerOut event).
    unmount();

    expect(document.body.style.cursor).toBe('');
  });
});
