/**
 * Story Store
 * Manages model storytelling state: active story, history, and comparison selection
 */

import { create } from 'zustand';
import { listStories } from '../api/story';

// ============================================
// Type Definitions
// ============================================

export interface StoryHistoryEntry {
  story_id: string;
  name?: string;
  model_type: string;
  target: string;
  created_at: string;
  status: string;
}

export interface StoryState {
  // Current story
  activeStoryId: string | null;

  // Story history (list of generated stories)
  storyHistory: StoryHistoryEntry[];

  // Comparison state
  selectedForComparison: string[]; // story IDs selected for comparison

  // Actions
  setActiveStory: (id: string | null) => void;
  addToHistory: (story: StoryHistoryEntry) => void;
  removeFromHistory: (id: string) => void;
  toggleComparisonSelection: (id: string) => void;
  clearComparisonSelection: () => void;
  refreshHistory: () => Promise<void>;
}

// ============================================
// Store Implementation
// ============================================

export const useStoryStore = create<StoryState>((set, get) => ({
  // State
  activeStoryId: null,
  storyHistory: [],
  selectedForComparison: [],

  // Actions
  setActiveStory: (id) => set({ activeStoryId: id }),

  addToHistory: (story) =>
    set((state) => {
      // Avoid duplicates
      const exists = state.storyHistory.some((s) => s.story_id === story.story_id);
      if (exists) {
        return {
          storyHistory: state.storyHistory.map((s) =>
            s.story_id === story.story_id ? story : s
          ),
        };
      }
      return { storyHistory: [story, ...state.storyHistory] };
    }),

  removeFromHistory: (id) =>
    set((state) => ({
      storyHistory: state.storyHistory.filter((s) => s.story_id !== id),
      // Clear active story if it was removed
      activeStoryId: state.activeStoryId === id ? null : state.activeStoryId,
      // Remove from comparison selection if selected
      selectedForComparison: state.selectedForComparison.filter((sid) => sid !== id),
    })),

  toggleComparisonSelection: (id) =>
    set((state) => {
      const isSelected = state.selectedForComparison.includes(id);
      return {
        selectedForComparison: isSelected
          ? state.selectedForComparison.filter((sid) => sid !== id)
          : [...state.selectedForComparison, id],
      };
    }),

  clearComparisonSelection: () => set({ selectedForComparison: [] }),

  refreshHistory: async () => {
    try {
      const stories = await listStories();
      const history: StoryHistoryEntry[] = stories.map((s) => ({
        story_id: s.story_id,
        name: s.name,
        // The API returns workflow_id; use it as model_type identifier
        model_type: s.workflow_id,
        target: s.target,
        created_at: s.created_at,
        status: s.status,
      }));
      // Preserve comparison selections that still exist
      const validIds = new Set(history.map((h) => h.story_id));
      const currentState = get();
      set({
        storyHistory: history,
        selectedForComparison: currentState.selectedForComparison.filter((id) =>
          validIds.has(id)
        ),
        // Clear active story if it no longer exists
        activeStoryId:
          currentState.activeStoryId && validIds.has(currentState.activeStoryId)
            ? currentState.activeStoryId
            : null,
      });
    } catch (error) {
      // On error, keep existing state — caller can handle the error
      console.error('Failed to refresh story history:', error);
    }
  },
}));
