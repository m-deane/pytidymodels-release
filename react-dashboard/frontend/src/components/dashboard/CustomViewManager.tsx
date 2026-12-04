/**
 * Custom Views Manager
 * Save, load, and delete custom filter configurations
 */

import { useState, useRef, useEffect, useCallback } from 'react';
import { clsx } from 'clsx';
import { Save, FolderOpen, Trash2, ChevronDown, Check } from 'lucide-react';
import { Button } from '../ui/Button';
import { Modal } from '../ui/Modal';
import type { ModelFilters, AggregationLevel } from '../../types/modelResults';

// ============================================
// Types
// ============================================

export interface CustomView {
  id: string;
  name: string;
  createdAt: string;
  filters: ModelFilters;
  selectedModels: string[];
  aggLevels: AggregationLevel[];
  aggMetric: string;
  showResiduals: boolean;
  showTrainMetrics: boolean;
  showFormula: boolean;
  showDiagnostics?: boolean;
  showCVMetrics?: boolean;
}

export interface ViewState {
  filters: ModelFilters;
  selectedModels: string[];
  aggLevels: AggregationLevel[];
  aggMetric: string;
  showResiduals: boolean;
  showTrainMetrics: boolean;
  showFormula: boolean;
  showDiagnostics?: boolean;
  showCVMetrics?: boolean;
}

// ============================================
// localStorage helpers
// ============================================

const STORAGE_KEY = 'dashboard-custom-views';

function loadViews(): CustomView[] {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored) {
      return JSON.parse(stored);
    }
  } catch {
    // corrupt data
  }
  return [];
}

function saveViews(views: CustomView[]): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(views));
  } catch {
    // quota exceeded
  }
}

// ============================================
// Component
// ============================================

interface CustomViewManagerProps {
  currentState: ViewState;
  onLoadView: (state: ViewState) => void;
  className?: string;
}

export function CustomViewManager({ currentState, onLoadView, className }: CustomViewManagerProps) {
  const [views, setViews] = useState<CustomView[]>(loadViews);
  const [isSaveModalOpen, setIsSaveModalOpen] = useState(false);
  const [isLoadOpen, setIsLoadOpen] = useState(false);
  const [viewName, setViewName] = useState('');
  const [activeViewId, setActiveViewId] = useState<string | null>(null);
  const loadRef = useRef<HTMLDivElement>(null);

  // Sync to localStorage
  useEffect(() => {
    saveViews(views);
  }, [views]);

  // Close load dropdown on outside click
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (loadRef.current && !loadRef.current.contains(event.target as Node)) {
        setIsLoadOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const handleSave = useCallback(() => {
    if (!viewName.trim()) return;

    const newView: CustomView = {
      id: `view_${Date.now()}`,
      name: viewName.trim(),
      createdAt: new Date().toISOString(),
      ...currentState,
    };

    setViews((prev) => [...prev, newView]);
    setActiveViewId(newView.id);
    setViewName('');
    setIsSaveModalOpen(false);
  }, [viewName, currentState]);

  const handleLoad = useCallback((view: CustomView) => {
    setActiveViewId(view.id);
    setIsLoadOpen(false);
    onLoadView({
      filters: view.filters,
      selectedModels: view.selectedModels,
      aggLevels: view.aggLevels,
      aggMetric: view.aggMetric,
      showResiduals: view.showResiduals,
      showTrainMetrics: view.showTrainMetrics,
      showFormula: view.showFormula,
    });
  }, [onLoadView]);

  const handleDelete = useCallback((viewId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setViews((prev) => prev.filter((v) => v.id !== viewId));
    if (activeViewId === viewId) {
      setActiveViewId(null);
    }
  }, [activeViewId]);

  return (
    <div className={clsx('flex items-center gap-2', className)}>
      {/* Save View Button */}
      <Button
        variant="ghost"
        size="sm"
        onClick={() => setIsSaveModalOpen(true)}
        title="Save current view"
      >
        <Save className="w-4 h-4 mr-1" />
        Save View
      </Button>

      {/* Load View Dropdown */}
      <div ref={loadRef} className="relative">
        <Button
          variant="ghost"
          size="sm"
          onClick={() => setIsLoadOpen(!isLoadOpen)}
          disabled={views.length === 0}
          title={views.length === 0 ? 'No saved views' : 'Load a saved view'}
        >
          <FolderOpen className="w-4 h-4 mr-1" />
          Load View
          {views.length > 0 && (
            <span className="ml-1 text-xs text-[var(--text-muted)]">({views.length})</span>
          )}
          <ChevronDown className={clsx('w-3 h-3 ml-1 transition-transform', isLoadOpen && 'rotate-180')} />
        </Button>

        {isLoadOpen && views.length > 0 && (
          <div
            className={clsx(
              'absolute z-[var(--z-dropdown)] w-72 mt-1 right-0 rounded-md border shadow-lg',
              'bg-[var(--bg-secondary)] border-[var(--border-primary)]',
              'max-h-64 overflow-auto'
            )}
          >
            {views.map((view) => (
              <button
                key={view.id}
                type="button"
                onClick={() => handleLoad(view)}
                className={clsx(
                  'w-full flex items-center gap-2 px-3 py-2.5 text-left text-sm transition-colors',
                  activeViewId === view.id
                    ? 'bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] text-[var(--accent-text)]'
                    : 'text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)]'
                )}
              >
                <div className="flex-shrink-0">
                  {activeViewId === view.id ? (
                    <Check className="w-4 h-4 text-[var(--accent-text)]" />
                  ) : (
                    <div className="w-4 h-4" />
                  )}
                </div>
                <div className="flex-1 min-w-0">
                  <div className="font-medium truncate">{view.name}</div>
                  <div className="text-xs text-[var(--text-muted)]">
                    {new Date(view.createdAt).toLocaleDateString()}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={(e) => handleDelete(view.id, e)}
                  className="flex-shrink-0 p-1 rounded hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--text-muted)] hover:text-[var(--destructive-text)] transition-colors"
                  aria-label={`Delete view "${view.name}"`}
                  title="Delete view"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Save View Modal */}
      <Modal
        isOpen={isSaveModalOpen}
        onClose={() => {
          setIsSaveModalOpen(false);
          setViewName('');
        }}
        title="Save Custom View"
        size="sm"
        footer={
          <>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => {
                setIsSaveModalOpen(false);
                setViewName('');
              }}
            >
              Cancel
            </Button>
            <Button
              variant="primary"
              size="sm"
              onClick={handleSave}
              disabled={!viewName.trim()}
            >
              Save
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          <div>
            <label
              htmlFor="view-name"
              className="block text-sm font-medium text-[var(--text-secondary)] mb-1"
            >
              View Name
            </label>
            <input
              id="view-name"
              type="text"
              value={viewName}
              onChange={(e) => setViewName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && viewName.trim()) handleSave();
              }}
              placeholder="e.g., Best Linear Models"
              autoFocus
              className={clsx(
                'w-full rounded-md border px-3 py-2 text-sm',
                'bg-[var(--bg-tertiary)] text-[var(--text-primary)]',
                'border-[var(--border-primary)]',
                'focus:outline-none focus:ring-2 focus:ring-[var(--accent-text)] focus:border-transparent'
              )}
            />
          </div>
          <p className="text-xs text-[var(--text-muted)]">
            This will save all current filter selections, sort order, and selected models.
          </p>
        </div>
      </Modal>
    </div>
  );
}
