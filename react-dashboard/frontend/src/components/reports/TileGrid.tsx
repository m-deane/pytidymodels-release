/**
 * TileGrid Component
 * CSS Grid layout with drag-and-drop reordering for report tiles.
 * Responsive: 1 column mobile, 2 tablet, 3 desktop.
 * Uses native HTML5 drag and drop (no external dependencies).
 * Includes tile edit modal for configuration.
 */

import { useState, useCallback, useEffect, useMemo, useRef } from 'react';
import { AnimatePresence } from 'framer-motion';
import { Plus, BarChart3, Table2, FileText, Activity, TrendingUp, Filter, SlidersHorizontal, LineChart, Sliders, Target } from 'lucide-react';
import { clsx } from 'clsx';
import { ReportTile } from './ReportTile';
import { TileEditModal } from './TileEditModal';
import { useToastStore } from '../ui/toastStore';
import { serverBacked, useResultsStore } from '../../store/resultsStore';
import { useScenarioSessionStore } from '../../store/scenarioSessionStore';
import {
  SCENARIO_LABELS,
  captureWhatIfBlock,
  forecastBlock,
  optimiseBlock,
  optimiseSessionKey,
  scenarioSources,
  whatIfSessionKey,
  type ScenarioBlock,
  type ScenarioKind,
  type ScenarioSource,
} from './scenarioBlocks';
import {
  useReportTileStore,
  type TileType,
  type TileSize,
  type ReportTile as ReportTileType,
} from '../../store/reportTileStore';

// ============================================
// Add Tile Menu
// ============================================

type AddableTileType = Exclude<TileType, 'scenario'>;

const TILE_OPTIONS: { type: AddableTileType; label: string; icon: typeof BarChart3; defaultSize: TileSize }[] = [
  { type: 'metric_card', label: 'Metric Card', icon: Activity, defaultSize: 'small' },
  { type: 'chart', label: 'Chart', icon: BarChart3, defaultSize: 'medium' },
  { type: 'table', label: 'Table', icon: Table2, defaultSize: 'large' },
  { type: 'text', label: 'Text Note', icon: FileText, defaultSize: 'medium' },
  { type: 'model_summary', label: 'Model Summary', icon: TrendingUp, defaultSize: 'large' },
  { type: 'filter', label: 'Filter', icon: Filter, defaultSize: 'small' },
  { type: 'slicer', label: 'Range Slicer', icon: SlidersHorizontal, defaultSize: 'medium' },
];

/** Blocks copied from the Forecast, What-If and Optimise tabs of the open run. */
const SCENARIO_ICONS: Record<ScenarioKind, typeof BarChart3> = {
  forecast: LineChart,
  whatif: Sliders,
  optimise: Target,
};

interface AddTileMenuProps {
  isOpen: boolean;
  onClose: () => void;
  onAdd: (type: AddableTileType) => void;
  scenarios: ScenarioSource[];
  onAddScenario: (kind: ScenarioKind) => void;
}

function AddTileMenu({ isOpen, onClose, onAdd, scenarios, onAddScenario }: AddTileMenuProps) {
  const menuRef = useRef<HTMLDivElement>(null);

  // H-P1-70: no fixed scrim (a Spatial Hub backdrop-filter ancestor would confine
  // it to the panel). Any pointerdown outside the menu and its trigger closes it.
  useEffect(() => {
    if (!isOpen) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node;
      if (menuRef.current?.contains(target)) return;
      if (menuRef.current?.parentElement?.contains(target)) return; // the trigger lives in the same toolbar
      onClose();
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <>
      <div
        ref={menuRef}
        className="absolute right-0 top-full mt-2 w-56 z-[var(--z-dropdown)]
          bg-[var(--bg-secondary)] border border-[var(--border-primary)]
          rounded-xl shadow-xl overflow-hidden"
      >
        <div className="p-1">
          {TILE_OPTIONS.map(({ type, label, icon: Icon }) => (
            <button
              key={type}
              onClick={() => {
                onAdd(type);
                onClose();
              }}
              className="shell-hit w-full flex items-center gap-3 px-3 py-2.5 rounded-lg
                text-left text-sm text-[var(--text-primary)]
                hover:bg-[var(--bg-hover)] transition-colors"
            >
              <Icon className="w-4 h-4 text-[var(--accent-text)] flex-shrink-0" />
              <span className="font-medium">{label}</span>
            </button>
          ))}
        </div>
        <div className="border-t border-[var(--border-primary)] p-1" role="group" aria-label="From this run's tabs">
          <p className="px-3 pt-1.5 text-xs font-medium uppercase tracking-wider text-[var(--text-muted)]">
            From this run's tabs
          </p>
          {scenarios.map(({ kind, available, reason }) => {
            const Icon = SCENARIO_ICONS[kind];
            return (
              <button
                key={kind}
                disabled={!available}
                title={reason ?? `Copy the latest ${SCENARIO_LABELS[kind].toLowerCase()} into the report`}
                data-testid={`add-scenario-${kind}`}
                onClick={() => {
                  onAddScenario(kind);
                  onClose();
                }}
                className="shell-hit w-full flex items-start gap-3 px-3 py-2.5 rounded-lg
                  text-left text-sm text-[var(--text-primary)]
                  hover:bg-[var(--bg-hover)] transition-colors
                  disabled:opacity-60 disabled:cursor-not-allowed disabled:hover:bg-transparent"
              >
                <Icon className="w-4 h-4 text-[var(--accent-text)] flex-shrink-0 mt-0.5" />
                <span>
                  <span className="font-medium">{SCENARIO_LABELS[kind]}</span>
                  {reason && <span className="block text-xs text-[var(--text-muted)]">{reason}</span>}
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </>
  );
}

// ============================================
// TileGrid Component
// ============================================

export function TileGrid() {
  const { tiles, addTile, removeTile, updateTile, reorderTiles, printMode } =
    useReportTileStore();

  const [menuOpen, setMenuOpen] = useState(false);
  const [dragIndex, setDragIndex] = useState<number | null>(null);
  const [dragOverIndex, setDragOverIndex] = useState<number | null>(null);
  const [editingTile, setEditingTile] = useState<ReportTileType | null>(null);

  // Drag and drop handlers
  const handleDragStart = useCallback(
    (index: number) => (e: React.DragEvent) => {
      setDragIndex(index);
      e.dataTransfer.effectAllowed = 'move';
      e.dataTransfer.setData('text/plain', String(index));
    },
    []
  );

  const handleDragOver = useCallback(
    (index: number) => (e: React.DragEvent) => {
      e.preventDefault();
      e.dataTransfer.dropEffect = 'move';
      setDragOverIndex(index);
    },
    []
  );

  const handleDrop = useCallback(
    (toIndex: number) => (e: React.DragEvent) => {
      e.preventDefault();
      const fromIndex = dragIndex;
      if (fromIndex !== null && fromIndex !== toIndex) {
        reorderTiles(fromIndex, toIndex);
      }
      setDragIndex(null);
      setDragOverIndex(null);
    },
    [dragIndex, reorderTiles]
  );

  const handleDragEnd = useCallback(() => {
    setDragIndex(null);
    setDragOverIndex(null);
  }, []);

  const handleAddTile = useCallback(
    (type: AddableTileType) => {
      const option = TILE_OPTIONS.find((o) => o.type === type);
      const defaultTitles: Record<AddableTileType, string> = {
        metric_card: 'New Metric',
        chart: 'New Chart',
        table: 'Data Table',
        text: 'Note',
        model_summary: 'Model Summary',
        filter: 'Filter',
        slicer: 'Slicer',
      };
      const defaultConfigs: Record<AddableTileType, Record<string, unknown>> = {
        metric_card: { metric: 'test_rmse', format: 'number', higherIsBetter: false },
        chart: { chartVariant: 'model_comparison_bar', chartType: 'bar', dataField: 'test_rmse' },
        table: { tableVariant: 'metrics_summary', columns: ['model', 'test_rmse', 'test_rsq'] },
        text: { content: 'Add your notes here.', textHeading: 'none' },
        model_summary: {},
        filter: { filterType: 'model', displayAs: 'dropdown' },
        slicer: { slicerType: 'date_range' },
      };

      addTile({
        type,
        title: defaultTitles[type],
        config: defaultConfigs[type],
        size: option?.defaultSize || 'medium',
      });
    },
    [addTile]
  );

  // Forecast and scenario blocks: what the open run's Forecast, What-If and
  // Optimise tabs hold right now, copied into the report as a tile.
  const jobId = useResultsStore((s) => {
    const active = s.results.find((r) => r.id === s.activeResultId);
    return active && serverBacked(active) ? active.jobId ?? null : null;
  });
  const sessions = useScenarioSessionStore();
  const scenarios = useMemo(() => scenarioSources(sessions, jobId), [sessions, jobId]);

  const handleAddScenario = useCallback(
    async (kind: ScenarioKind) => {
      if (!jobId) return;
      const held = useScenarioSessionStore.getState();
      const now = new Date();
      const toasts = useToastStore.getState();
      let block: ScenarioBlock | null = null;
      try {
        if (kind === 'forecast') {
          block = forecastBlock(jobId, held.forecast[jobId], now);
        } else if (kind === 'optimise') {
          const key = optimiseSessionKey(held, jobId);
          block = key ? optimiseBlock(jobId, key, held.optimise[key], now) : null;
        } else {
          const key = whatIfSessionKey(held, jobId);
          block = key ? await captureWhatIfBlock(jobId, key, held.whatIf[key], now) : null;
        }
      } catch {
        toasts.addToast({
          type: 'error',
          title: 'The scenario could not be scored',
          message: 'Open the What-If tab to check the model still scores, then add the block again.',
        });
        return;
      }
      if (!block) {
        toasts.addToast({
          type: 'info',
          title: `No ${SCENARIO_LABELS[kind].toLowerCase()} to add`,
          message: scenarios.find((s) => s.kind === kind)?.reason ?? 'Nothing differs from the baseline.',
        });
        return;
      }
      addTile({
        type: 'scenario',
        title: block.kind === 'forecast' && block.heldLast ? 'Scenario Forecast' : SCENARIO_LABELS[kind],
        config: { scenario: block },
        size: 'large',
      });
    },
    [jobId, addTile, scenarios],
  );

  // H-P0-16: removal is undoable instead of confirmed. Undo re-adds the tile
  // (new id) at its original position.
  const handleRemove = useCallback(
    (id: string) => {
      const index = tiles.findIndex((t) => t.id === id);
      const removed = index >= 0 ? tiles[index] : null;
      removeTile(id);
      if (!removed) return;
      useToastStore.getState().addToast({
        type: 'info',
        title: `Removed "${removed.title}"`,
        duration: 8000,
        action: {
          label: 'Undo',
          onClick: () => {
            const { id: _oldId, ...rest } = removed;
            void _oldId;
            addTile(rest);
            const count = useReportTileStore.getState().tiles.length;
            if (count - 1 !== index) reorderTiles(count - 1, index);
          },
        },
      });
    },
    [tiles, removeTile, addTile, reorderTiles]
  );

  // H-P1-69: button reorder (earlier / later) alongside HTML5 drag.
  const handleMove = useCallback(
    (id: string, direction: 'earlier' | 'later') => {
      const index = tiles.findIndex((t) => t.id === id);
      if (index < 0) return;
      const target = direction === 'earlier' ? index - 1 : index + 1;
      if (target < 0 || target >= tiles.length) return;
      reorderTiles(index, target);
    },
    [tiles, reorderTiles]
  );

  const handleResize = useCallback(
    (id: string, size: TileSize) => {
      updateTile(id, { size });
    },
    [updateTile]
  );

  const handleEditSave = useCallback(
    (id: string, updates: Partial<Omit<ReportTileType, 'id'>>) => {
      updateTile(id, updates);
    },
    [updateTile]
  );

  return (
    <div>
      {/* Toolbar */}
      {!printMode && (
        <div className="flex items-center justify-end mb-4 relative">
          <button
            onClick={() => setMenuOpen(!menuOpen)}
            className="shell-hit flex items-center gap-2 px-3 py-1.5 text-sm font-medium rounded-lg
              bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)]
              border border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]
              hover:bg-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]
              hover:border-[color-mix(in_srgb,var(--accent-text)_50%,transparent)]
              transition-colors"
          >
            <Plus className="w-4 h-4" />
            Add Tile
          </button>
          <AddTileMenu
            isOpen={menuOpen}
            onClose={() => setMenuOpen(false)}
            onAdd={handleAddTile}
            scenarios={scenarios}
            onAddScenario={(kind) => void handleAddScenario(kind)}
          />
        </div>
      )}

      {/* Grid */}
      {tiles.length === 0 ? (
        <div className="flex flex-col items-center justify-center py-16 text-center">
          <div className="w-16 h-16 rounded-2xl bg-[var(--bg-hover)] flex items-center justify-center mb-4">
            <Plus className="w-8 h-8 text-[var(--text-muted)]" />
          </div>
          <h3 className="text-lg font-semibold text-[var(--text-primary)] mb-2">
            No tiles yet
          </h3>
          <p className="text-sm text-[var(--text-muted)] mb-4 max-w-md">
            Add tiles to build your custom report, or choose a template from the gallery above.
          </p>
          <button
            onClick={() => setMenuOpen(true)}
            className="flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-lg
              bg-[var(--primary)] text-[var(--on-primary)] hover:bg-[var(--primary-hover)] transition-colors"
          >
            <Plus className="w-4 h-4" />
            Add Your First Tile
          </button>
        </div>
      ) : (
        <div
          className={clsx(
            'ipad-tile-grid grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4',
            printMode && 'print:grid-cols-3 print:gap-2'
          )}
        >
          <AnimatePresence>
            {tiles.map((tile, index) => (
              <div
                key={tile.id}
                onDragOver={handleDragOver(index)}
                onDrop={handleDrop(index)}
                onDragEnd={handleDragEnd}
                className={clsx(
                  'transition-colors duration-150',
                  dragOverIndex === index && dragIndex !== index && 'ring-2 ring-[color-mix(in_srgb,var(--accent-text)_50%,transparent)] rounded-lg',
                  (tile.size === 'large' || tile.size === 'full') && 'col-span-1 sm:col-span-2 lg:col-span-3',
                  tile.size === 'medium' && 'col-span-1 sm:col-span-2',
                  tile.size === 'small' && 'col-span-1'
                )}
              >
                <ReportTile
                  tile={tile}
                  onRemove={handleRemove}
                  onResize={handleResize}
                  onEdit={setEditingTile}
                  onMove={handleMove}
                  canMoveEarlier={index > 0}
                  canMoveLater={index < tiles.length - 1}
                  isDragging={dragIndex === index}
                  printMode={printMode}
                  dragHandleProps={{
                    onDragStart: handleDragStart(index),
                    draggable: true,
                  }}
                />
              </div>
            ))}
          </AnimatePresence>
        </div>
      )}

      {/* Edit Modal */}
      <TileEditModal
        tile={editingTile}
        isOpen={editingTile !== null}
        onClose={() => setEditingTile(null)}
        onSave={handleEditSave}
      />
    </div>
  );
}
