/**
 * Story History Panel
 * Side panel showing previously generated model stories with selection,
 * comparison, and deletion capabilities.
 */

import { useState, useEffect, useCallback } from 'react';
import { Clock, Trash2, GitCompareArrows, CheckSquare, Loader2 } from 'lucide-react';
import { clsx } from 'clsx';
import { useStoryStore } from '../../store/storyStore';
import { deleteStory } from '../../api/story';
import { Button } from '../../components/ui/Button';

// ============================================
// Helpers
// ============================================

/**
 * Format an ISO timestamp into a relative time string (e.g. "2 hours ago").
 */
function formatRelativeTime(isoTimestamp: string): string {
  const now = Date.now();
  const then = new Date(isoTimestamp).getTime();
  const diffMs = now - then;

  if (Number.isNaN(diffMs) || diffMs < 0) {
    return 'just now';
  }

  const seconds = Math.floor(diffMs / 1000);
  if (seconds < 60) return 'just now';

  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;

  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;

  const days = Math.floor(hours / 24);
  if (days < 30) return `${days}d ago`;

  const months = Math.floor(days / 30);
  if (months < 12) return `${months}mo ago`;

  const years = Math.floor(months / 12);
  return `${years}y ago`;
}

// ============================================
// Component Props
// ============================================

export interface StoryHistoryPanelProps {
  onCompareSelected?: (storyIds: string[]) => void;
  className?: string;
}

// ============================================
// Component
// ============================================

export function StoryHistoryPanel({ onCompareSelected, className }: StoryHistoryPanelProps) {
  const {
    activeStoryId,
    storyHistory,
    selectedForComparison,
    setActiveStory,
    removeFromHistory,
    toggleComparisonSelection,
    clearComparisonSelection,
    refreshHistory,
  } = useStoryStore();

  const [isLoading, setIsLoading] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  // Load history on mount
  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      setIsLoading(true);
      await refreshHistory();
      if (!cancelled) setIsLoading(false);
    };
    void load();
    return () => { cancelled = true; };
  }, [refreshHistory]);

  const handleDelete = useCallback(
    async (storyId: string) => {
      setDeletingId(storyId);
      try {
        await deleteStory(storyId);
        removeFromHistory(storyId);
      } catch (error) {
        console.error('Failed to delete story:', error);
      } finally {
        setDeletingId(null);
        setConfirmDeleteId(null);
      }
    },
    [removeFromHistory]
  );

  const handleCompare = useCallback(() => {
    if (selectedForComparison.length >= 2 && onCompareSelected) {
      onCompareSelected(selectedForComparison);
    }
  }, [selectedForComparison, onCompareSelected]);

  // Loading state
  if (isLoading && storyHistory.length === 0) {
    return (
      <div
        className={clsx(
          'flex flex-col items-center justify-center py-12',
          'bg-[var(--bg-secondary)] rounded-lg border border-[var(--border-primary)]',
          className
        )}
      >
        <Loader2 className="h-6 w-6 animate-spin text-[var(--accent-text)] mb-2" />
        <span className="text-sm text-[var(--text-muted)]">Loading stories...</span>
      </div>
    );
  }

  // Empty state
  if (storyHistory.length === 0) {
    return (
      <div
        className={clsx(
          'flex flex-col items-center justify-center py-12 px-4 text-center',
          'bg-[var(--bg-secondary)] rounded-lg border border-[var(--border-primary)]',
          className
        )}
      >
        <Clock className="h-8 w-8 text-[var(--text-muted)] mb-3" />
        <p className="text-sm font-medium text-[var(--text-primary)] mb-1">No stories yet</p>
        <p className="text-xs text-[var(--text-muted)]">
          Generate a model story to see it here.
        </p>
      </div>
    );
  }

  return (
    <div
      className={clsx(
        'flex flex-col bg-[var(--bg-secondary)] rounded-lg border border-[var(--border-primary)]',
        'shadow-[var(--shadow-md)]',
        className
      )}
    >
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-[var(--border-primary)]">
        <h3 className="text-sm font-semibold text-[var(--text-primary)]">Story History</h3>
        <span className="text-xs text-[var(--text-muted)]">
          {storyHistory.length} {storyHistory.length === 1 ? 'story' : 'stories'}
        </span>
      </div>

      {/* Story list */}
      <div className="flex-1 overflow-y-auto max-h-[500px]">
        {storyHistory.map((story) => {
          const isActive = activeStoryId === story.story_id;
          const isSelectedForCompare = selectedForComparison.includes(story.story_id);
          const isDeleting = deletingId === story.story_id;
          const isConfirmingDelete = confirmDeleteId === story.story_id;

          return (
            <div
              key={story.story_id}
              className={clsx(
                'group relative px-4 py-3 border-b border-[var(--border-primary)] last:border-b-0',
                'transition-colors duration-150',
                isActive
                  ? 'bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] border-l-2 border-l-[var(--accent-text)]'
                  : 'hover:bg-[var(--bg-hover)]'
              )}
            >
              <div className="flex items-start gap-3">
                {/* Comparison checkbox */}
                <button
                  onClick={() => toggleComparisonSelection(story.story_id)}
                  className={clsx(
                    'mt-0.5 flex-shrink-0 h-4 w-4 rounded border transition-colors',
                    isSelectedForCompare
                      ? 'bg-[var(--primary)] border-[var(--primary)] text-[var(--on-primary)]'
                      : 'border-[var(--border-secondary)] hover:border-[var(--accent-text)]'
                  )}
                  title={isSelectedForCompare ? 'Deselect for comparison' : 'Select for comparison'}
                  aria-label={
                    isSelectedForCompare
                      ? `Deselect ${story.name || 'Untitled Story'} for comparison`
                      : `Select ${story.name || 'Untitled Story'} for comparison`
                  }
                >
                  {isSelectedForCompare && (
                    <CheckSquare className="h-3 w-3 mx-auto" />
                  )}
                </button>

                {/* Story info — clickable to select/view */}
                <button
                  className="flex-1 text-left min-w-0"
                  onClick={() => setActiveStory(story.story_id)}
                >
                  <div className="flex items-center gap-2 mb-1">
                    <span className="text-sm font-medium text-[var(--text-primary)] truncate">
                      {story.name || 'Untitled Story'}
                    </span>
                    <span
                      className={clsx(
                        'inline-flex items-center px-1.5 py-0.5 rounded text-xs font-medium flex-shrink-0',
                        story.status === 'complete'
                          ? 'bg-[color-mix(in_srgb,var(--success)_20%,transparent)] text-[var(--success-text)]'
                          : story.status === 'partial'
                            ? 'bg-[color-mix(in_srgb,var(--warning)_20%,transparent)] text-[var(--warning-text)]'
                            : 'bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--destructive-text)]'
                      )}
                    >
                      {story.status}
                    </span>
                  </div>

                  {/* Model type badge */}
                  <div className="flex items-center gap-2 mb-1">
                    <span className="inline-flex items-center px-1.5 py-0.5 rounded bg-[var(--bg-tertiary)] text-xs font-mono text-[var(--text-muted)] truncate max-w-[140px]">
                      {story.model_type}
                    </span>
                  </div>

                  {/* Target and timestamp */}
                  <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
                    <span className="truncate">target: {story.target}</span>
                    <span className="flex-shrink-0">
                      <Clock className="inline h-3 w-3 mr-0.5" />
                      {formatRelativeTime(story.created_at)}
                    </span>
                  </div>
                </button>

                {/* Delete button */}
                <div className="flex-shrink-0">
                  {isConfirmingDelete ? (
                    <div className="flex items-center gap-1">
                      <Button
                        variant="danger"
                        size="sm"
                        loading={isDeleting}
                        onClick={() => void handleDelete(story.story_id)}
                        className="text-xs px-2 py-1"
                      >
                        Delete
                      </Button>
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => setConfirmDeleteId(null)}
                        className="text-xs px-2 py-1"
                      >
                        Cancel
                      </Button>
                    </div>
                  ) : (
                    <button
                      onClick={() => setConfirmDeleteId(story.story_id)}
                      className={clsx(
                        'p-1 rounded text-[var(--text-muted)]',
                        'opacity-0 group-hover:opacity-100 transition-opacity',
                        'hover:text-[var(--destructive-text)] hover:bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)]'
                      )}
                      title="Delete story"
                      aria-label={`Delete ${story.name || 'Untitled Story'}`}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Footer — Compare button */}
      <div className="px-4 py-3 border-t border-[var(--border-primary)]">
        <div className="flex items-center justify-between">
          {selectedForComparison.length > 0 && (
            <button
              onClick={clearComparisonSelection}
              className="text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
            >
              Clear ({selectedForComparison.length})
            </button>
          )}
          <Button
            variant="primary"
            size="sm"
            disabled={selectedForComparison.length < 2}
            onClick={handleCompare}
            leftIcon={<GitCompareArrows className="h-4 w-4" />}
            className={clsx(
              selectedForComparison.length < 2 && 'opacity-50',
              selectedForComparison.length === 0 && 'ml-auto'
            )}
          >
            Compare Selected
            {selectedForComparison.length >= 2 && ` (${selectedForComparison.length})`}
          </Button>
        </div>
      </div>
    </div>
  );
}
