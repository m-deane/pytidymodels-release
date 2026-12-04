/**
 * Shared contract for the /orbital-app preview — the Orbital 3D design language
 * applied to the REAL dashboard with reimagined navigation. Non-destructive:
 * everything lives under src/preview-orbital/ and reuses the real feature tabs
 * (src/features/**) UNCHANGED via the SECTIONS registry.
 */
import type { ComponentType, LazyExoticComponent } from 'react';

export type SectionId =
  | 'data'
  | 'build'
  | 'exploration'
  | 'details'
  | 'comparison'
  | 'forecast'
  | 'backtest'
  | 'explain'
  | 'tuning'
  | 'whatif'
  | 'optimise'
  | 'reconcile'
  | 'reports'
  | 'signals'
  | 'experiments'
  | 'featureSelection'
  | 'recipes';

export type SectionGroup = 'Workflow' | 'Explore' | 'Models' | 'Analyse';

export interface Section {
  id: SectionId;
  label: string;
  group: SectionGroup;
  /** The REAL feature tab, lazy-loaded and reused unchanged. */
  Component: LazyExoticComponent<ComponentType>;
}

/** Props the ambient 3D scene receives from the shell. */
export interface OrbitalSceneProps {
  activeSectionId: SectionId;
  sections: Section[];
  /**
   * Optional: wires the in-scene section markers' click handler. Only ever
   * fires if the CONSUMER lets pointer events reach the canvas — a consumer
   * that wraps the scene in a `pointer-events: none` layer (as the Spatial Hub
   * does; see variations/hub/index.tsx) makes the markers structurally
   * unreachable, and clicks will never occur regardless of this prop. Omit it
   * (or pass nothing meaningful) when the scene is purely decorative.
   */
  onSelectSection?: (id: SectionId) => void;
  /** true once at least one model run exists — drives scene intensity. */
  hasResults: boolean;
  /**
   * True while the consumer is showing a focused, mostly/fully-obscuring
   * foreground surface over the scene (e.g. the Spatial Hub's focus mode).
   * Lets the scene throttle its render loop since little/nothing of it is
   * actually visible. Defaults to false (scene assumed visible).
   */
  isFocusMode?: boolean;
}
