/**
 * Preset Store
 * Persists named metric ranking weight configurations and optional filter snapshots.
 */

import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import type { ModelFilters } from '../types/modelResults';

export interface RankingPreset {
  id: string;
  name: string;
  createdAt: string;
  weights: { metric: string; weight: number; direction: 'asc' | 'desc' }[];
  filters?: Partial<ModelFilters>;
}

interface PresetStore {
  presets: RankingPreset[];
  savePreset: (
    name: string,
    weights: RankingPreset['weights'],
    filters?: Partial<ModelFilters>,
  ) => void;
  deletePreset: (id: string) => void;
  loadPreset: (id: string) => RankingPreset | undefined;
}

function generateId(): string {
  return `preset_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

export const usePresetStore = create<PresetStore>()(
  persist(
    (set, get) => ({
      presets: [],

      savePreset: (name, weights, filters) => {
        const newPreset: RankingPreset = {
          id: generateId(),
          name: name.trim() || 'Untitled Preset',
          createdAt: new Date().toISOString(),
          weights,
          filters,
        };
        set((state) => ({ presets: [...state.presets, newPreset] }));
      },

      deletePreset: (id) => {
        set((state) => ({ presets: state.presets.filter((p) => p.id !== id) }));
      },

      loadPreset: (id) => {
        return get().presets.find((p) => p.id === id);
      },
    }),
    {
      name: 'model-comparison-presets',
    },
  ),
);
