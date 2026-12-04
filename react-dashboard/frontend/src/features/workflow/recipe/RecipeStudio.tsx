/**
 * RecipeStudio — the single-surface recipe editor (Ledger redesign, 2026-08).
 *
 * One work surface, no inner tabs:
 *
 *   Toolbar ▸ Formula strip (Configure ▾) ▸ PipelineCanvas ⟷ Inspector drawer
 *
 *   - Toolbar: recipe switcher, Add/Duplicate/✕, the wizard entries, templates,
 *     Insert step group, Preview — and "+ Add step", which opens the Step
 *     Library (StepLibraryPalette). The library is part of the layout, not an
 *     overlay: a column beside the pipeline when the studio is at least
 *     LIBRARY_DOCK_MIN_PX wide, a bounded panel above it otherwise. It stays
 *     open while several steps are inserted, and each added step is scrolled
 *     into view and ringed. While the library is docked, a selected step's
 *     settings open in the library's column (the pipeline keeps its width and
 *     nothing moves); closing them brings the library back.
 *   - Formula strip: the active recipe's formula at a glance plus a
 *     "Configure ▾" disclosure that reveals RecipeConfigPanel (rename, outcome,
 *     predictor picker) inline.
 *   - PipelineCanvas: the stage-banded ordered pipeline, full width, always
 *     mounted. Selecting a step opens the Inspector as a right-hand DRAWER on
 *     lg+ (stacked below the canvas under lg); ✕ closes it. No Inspector tab.
 *   - No Code tab: the single code surface is the builder header's Code pane.
 *
 * Selection source of truth: `editingStepId` on the shared context (no second
 * copy). The shell passes it down as `selectedStepId` / `stepId` and clears it
 * via `setEditingStepId(null)`.
 *
 * State is provided ONCE via RecipeStateProvider so every zone reads the same
 * recipe/selection/recommendation state (no desync). This is the sole recipe
 * builder — the legacy classic RecipeManager has been removed.
 */
import { useEffect, useRef, useState } from 'react';
import { clsx } from 'clsx';
import {
  ChevronDown,
  ChevronUp,
  Copy,
  Eye,
  Layers,
  Layers3,
  Plus,
  Wand2,
  X,
} from 'lucide-react';
import type { WizardMode } from '../../../components/workflow/WorkflowWizard';
import { toast } from '../../../components/ui/toastStore';
import { Modal } from '../../../components/ui/Modal';
import { toastWithUndo } from '../builder/sections';
import { useContainerWidth } from '../../../hooks/useContainerWidth';
import {
  getSavedStepGroupTemplates,
  type SavedRecipeTemplate,
  type SavedStepGroupTemplate,
} from '../templateStore';
import {
  CURATED_RECIPE_PRESETS,
  curatedToSavedTemplate,
  normalizeCuratedTemplate,
  type BackendCuratedTemplate,
  type CuratedRecipePreset,
} from './curatedRecipePresets';
import { RecipeStateProvider, useRecipeStateContext } from './RecipeStateContext';
import { RecipeTemplateManager } from './RecipeTemplateManager';
import { TemplateTransfer } from '../TemplateTransfer';
import { StepLibraryPalette } from './StepLibraryPalette';
import { useStepLibraryBounds } from './useStepLibraryBounds';
import { summariseFormula } from './formulaSummary';
import { PipelineCanvas } from './PipelineCanvas';
import { Inspector } from './Inspector';
import { RecipeConfigPanel } from './RecipeConfigPanel';
import { RecipePreviewModal } from './RecipePreview';
import { bakeRecipe, bakeCreatedColumns, type BakePreviewData } from './recipeBake';
import { API_BASE_URL, apiFetch } from '../../../api/client';
import { useScopedWorkflowStoreApi } from '../../../store/workflowStoreContext';

export interface RecipeStudioProps {
  /**
   * Open the Workflow wizard at a given builder (the wizard entry the classic
   * builder used to expose). Optional so the studio stays renderable standalone
   * (e.g. in unit tests).
   */
  onOpenWizard?: (mode: WizardMode) => void;
  /**
   * Open the Step Library palette from OUTSIDE the studio: every change to a
   * new positive value opens it (the builder's "+ Add step" headline button
   * increments a counter). Undefined / 0 = no request.
   */
  paletteRequest?: number;
  /**
   * Open the Step Library with recommendations requested and listed: every
   * change to a new positive value does so (the builder's "Recommend steps"
   * headline button increments a counter). Undefined / 0 = no request.
   */
  recommendRequest?: number;
  /**
   * Told which recipe the studio is editing, on mount and on every switch, so
   * a host that shows something about that recipe (its code) can follow it.
   */
  onActiveRecipeChange?: (recipeId: string | null) => void;
}

// The step library docks beside the pipeline only when the studio's OWN width
// leaves the pipeline a usable column next to it; below this it stacks.
const LIBRARY_DOCK_MIN_PX = 960;

// H-P0-8: the canvas and the inspector sit side by side only when the studio's
// OWN width allows it (same 880px gate as the split panel). iPad portrait is
// 1024px wide but the builder pane inside it is far narrower, and the half-width
// Code pane is narrower still. Below the gate the inspector is a sheet.
const INSPECTOR_SIDE_BY_SIDE_MIN_PX = 880;

/** Steps with a one-tap "Add" in the toolbar (report 08, task T3). */
const QUICK_ADD_STEPS = [
  { type: 'step_lag', label: 'Lag' },
  { type: 'step_rolling', label: 'Rolling' },
  { type: 'step_vif', label: 'Select (VIF)' },
] as const;

export function RecipeStudio(props: RecipeStudioProps = {}): React.JSX.Element {
  // One shared state instance for every zone — see RecipeStateContext.
  return (
    <RecipeStateProvider>
      <RecipeStudioInner {...props} />
    </RecipeStateProvider>
  );
}

function RecipeStudioInner({
  onOpenWizard,
  paletteRequest,
  recommendRequest,
  onActiveRecipeChange,
}: RecipeStudioProps): React.JSX.Element {
  const {
    recipes,
    addNewRecipe,
    duplicateRecipe,
    deleteRecipe,
    addRecipeFromTemplate,
    selectedRecipe,
    selectedRecipeId,
    setSelectedRecipeId,
    addStepAtStage,
    insertStepGroup,
    editingStepId,
    setEditingStepId,
    dataConfig,
  } = useRecipeStateContext();
  const workflowStore = useScopedWorkflowStoreApi();

  const activeRecipeId = selectedRecipe?.id ?? null;
  useEffect(() => {
    onActiveRecipeChange?.(activeRecipeId);
  }, [activeRecipeId, onActiveRecipeChange]);

  // Step Library palette (opened from "+ Add step" or an external
  // `paletteRequest` / `recommendRequest`). The trigger ref lets the palette
  // restore focus to its toggle on close.
  const [paletteOpen, setPaletteOpen] = useState(false);
  const paletteTriggerRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (paletteRequest && paletteRequest > 0) setPaletteOpen(true);
  }, [paletteRequest]);
  // A recommend request opens the library and hands it a tick; the library's
  // Recommend panel opens and fetches on that tick. Closing the library clears
  // it, so reopening with "Add step" shows the plain catalogue.
  const [recommendTick, setRecommendTick] = useState(0);
  useEffect(() => {
    if (recommendRequest && recommendRequest > 0) {
      setPaletteOpen(true);
      setRecommendTick(recommendRequest);
    }
  }, [recommendRequest]);
  const closePalette = (): void => {
    setPaletteOpen(false);
    setRecommendTick(0);
  };
  // The step most recently added from the library; the canvas scrolls it into
  // view and rings it.
  const [revealStepId, setRevealStepId] = useState<string | null>(null);

  // Library placement follows the studio's own width (never the viewport: the
  // builder can share the screen with the Code pane).
  const { ref: studioRef, width: studioWidth } = useContainerWidth<HTMLDivElement>();
  const libraryDocked = paletteOpen && studioWidth >= LIBRARY_DOCK_MIN_PX;
  // Where a sticky side panel (the docked library, a step's settings) may sit:
  // below the builder's header band and above the run bar.
  const sideBounds = useStepLibraryBounds(libraryDocked || editingStepId !== null);

  const { ref: layoutRef, width: layoutWidth } = useContainerWidth<HTMLDivElement>();
  const sideBySide = layoutWidth >= INSPECTOR_SIDE_BY_SIDE_MIN_PX;

  // "Configure ▾" disclosure on the formula strip — reveals RecipeConfigPanel
  // (rename / outcome / predictor picker) inline. Collapsed by default.
  const [configureOpen, setConfigureOpen] = useState(false);

  // Curated presets shown in the Load-template menu: seeded from the local
  // CURATED_RECIPE_PRESETS, then augmented on mount with the backend's curated
  // templates (GET /recipes/templates) via normalizeCuratedTemplate. Backend
  // presets first, then any local preset whose value isn't already present; any
  // fetch/parse failure silently keeps the local fallback (parity with the
  // classic builder's mount fetch).
  const [curatedPresets, setCuratedPresets] =
    useState<CuratedRecipePreset[]>(CURATED_RECIPE_PRESETS);
  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const res = await apiFetch(`${API_BASE_URL}/recipes/templates`);
        if (!res.ok) return;
        const data = (await res.json()) as BackendCuratedTemplate[];
        if (cancelled || !Array.isArray(data) || data.length === 0) return;
        const backend = data.map(normalizeCuratedTemplate).filter((p) => p.value);
        if (backend.length === 0) return;
        const seen = new Set(backend.map((p) => p.value));
        setCuratedPresets([
          ...backend,
          ...CURATED_RECIPE_PRESETS.filter((p) => !seen.has(p.value)),
        ]);
      } catch {
        // network/parse failure — keep the local CURATED_RECIPE_PRESETS fallback
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // Recipe data preview (bake) — POSTs the active recipe to /recipes/bake.
  const [previewData, setPreviewData] = useState<BakePreviewData | null>(null);
  const [showPreview, setShowPreview] = useState(false);
  const [previewLoading, setPreviewLoading] = useState(false);

  // "Insert step group" dropdown: read the saved groups lazily when the menu is
  // opened (localStorage-backed via templateStore — no store fork), so a group
  // saved earlier in this session shows up without a remount.
  const [groupMenuOpen, setGroupMenuOpen] = useState(false);
  const [savedGroups, setSavedGroups] = useState<SavedStepGroupTemplate[]>([]);
  const groupMenuRef = useRef<HTMLDivElement>(null);
  const groupTriggerRef = useRef<HTMLButtonElement>(null);
  const groupMenuListRef = useRef<HTMLDivElement>(null);

  // Move focus into the menu when it opens (WAI-ARIA menu-button pattern).
  useEffect(() => {
    if (!groupMenuOpen) return;
    groupMenuListRef.current?.querySelector<HTMLElement>('[role="menuitem"]')?.focus();
  }, [groupMenuOpen]);

  // Group-menu keyboard + dismissal: outside-click closes; Escape closes and
  // restores focus to the trigger; Up/Down/Home/End rove between menuitems.
  useEffect(() => {
    if (!groupMenuOpen) return;
    const onPointerDown = (e: PointerEvent): void => {
      if (!groupMenuRef.current?.contains(e.target as Node)) setGroupMenuOpen(false);
    };
    const onKeyDown = (e: KeyboardEvent): void => {
      if (e.key === 'Escape') {
        setGroupMenuOpen(false);
        groupTriggerRef.current?.focus();
        return;
      }
      const items = Array.from(
        groupMenuListRef.current?.querySelectorAll<HTMLElement>('[role="menuitem"]') ?? [],
      );
      if (items.length === 0) return;
      const idx = items.indexOf(document.activeElement as HTMLElement);
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        items[idx < items.length - 1 ? idx + 1 : 0]?.focus();
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        items[idx > 0 ? idx - 1 : items.length - 1]?.focus();
      } else if (e.key === 'Home') {
        e.preventDefault();
        items[0]?.focus();
      } else if (e.key === 'End') {
        e.preventDefault();
        items[items.length - 1]?.focus();
      }
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [groupMenuOpen]);

  const selectedStepId = editingStepId;
  // With the library docked, the side column is shared: it shows the selected
  // step's settings, and the library again once they are closed.
  const inspectorInSideColumn = libraryDocked && selectedStepId !== null;
  const stepCount = selectedRecipe?.steps.length ?? 0;

  // Open the "Insert step group" menu, refreshing the saved-group list from the
  // unified template store at open time.
  const toggleGroupMenu = (): void => {
    setGroupMenuOpen((open) => {
      const next = !open;
      if (next) setSavedGroups(getSavedStepGroupTemplates());
      return next;
    });
  };

  const onInsertGroup = (group: SavedStepGroupTemplate): void => {
    insertStepGroup(group.steps);
    setGroupMenuOpen(false);
    groupTriggerRef.current?.focus();
  };

  // Load a saved recipe template as a NEW recipe (fresh-id RecipeConfig from the
  // template's steps; inherits the active recipe's formula). The save/load menu
  // close + focus restore is owned by RecipeTemplateManager.
  const onLoadTemplate = (tmpl: SavedRecipeTemplate): void => {
    addRecipeFromTemplate(tmpl);
    toast.success(`Loaded template: ${tmpl.name}`);
  };

  // Load a CURATED preset (step-only code constant) as a NEW recipe. Reuses the
  // SAME apply path as saved templates (addRecipeFromTemplate → fresh recipe +
  // step ids). Both are FORMULA-AGNOSTIC: the load inherits the active recipe's
  // formula so a curated/template load drops in steps without clobbering the
  // outcome/predictor formula (the pipeline stays reusable across datasets).
  const onLoadCuratedPreset = (preset: CuratedRecipePreset): void => {
    addRecipeFromTemplate(curatedToSavedTemplate(preset));
    toast.success(`Loaded preset: ${preset.label}`);
  };

  // Duplicate the active recipe (deep copy w/ fresh ids; selects the copy).
  const onDuplicateRecipe = (): void => {
    if (!selectedRecipe) return;
    duplicateRecipe(selectedRecipe);
    toast.success(`Copied recipe: ${selectedRecipe.name}`);
  };

  // Delete a recipe tab (only when >1 recipe; re-points selection in the hook).
  // H-P1-28: this used to be a native window.confirm. Deleting is reversible --
  // the toast's Undo restores the whole recipes array, steps included -- so the
  // dialog is dropped (easy undo beats confirmation for reversible actions).
  const onDeleteRecipe = (id: string, name: string): void => {
    const snapshot = workflowStore.getState().recipes;
    deleteRecipe(id);
    toastWithUndo(`Removed recipe: ${name}`, () => {
      workflowStore.getState().setRecipes(snapshot);
      setSelectedRecipeId(id);
    });
  };

  // Preview/bake the active recipe — shared bake path + RecipePreviewModal.
  const onPreviewRecipe = async (): Promise<void> => {
    if (!selectedRecipe || !dataConfig.selectedFileId) return;
    setPreviewLoading(true);
    try {
      const result = await bakeRecipe({
        fileId: dataConfig.selectedFileId,
        formula: selectedRecipe.formula,
        steps: selectedRecipe.steps,
        maxRows: 20,
      });
      if (result.status === 'not-deployed') {
        toast.info('Preview not available yet. The backend endpoint is not deployed.');
        return;
      }
      if (result.status === 'error') {
        toast.error(result.message);
        return;
      }
      setPreviewData(result.data);
      setShowPreview(true);
      workflowStore.getState().setLastBakeColumns({
        recipeId: selectedRecipe.id,
        recipeName: selectedRecipe.name,
        columns: result.data.columns,
        newColumns: bakeCreatedColumns(result.data),
        bakedAt: new Date().toISOString(),
        fileId: dataConfig.selectedFileId,
      });
    } finally {
      setPreviewLoading(false);
    }
  };

  const selectStep = (id: string | null): void => {
    // Selecting a step opens its editor in the Inspector drawer.
    setEditingStepId(id);
  };

  // Compact formula for the strip: `outcome ~ x1 + x2 + N more` (the first two
  // predictor terms verbatim, the rest counted). Pure view over
  // selectedRecipe.formula — never a second source of truth.
  const formulaSummary = summariseFormula(selectedRecipe?.formula ?? '');

  return (
    <div data-testid="recipe-studio" ref={studioRef} className="space-y-3">
      {/* Toolbar — recipe name, formula grid, code ledger toggle, escape hatch. */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--border-secondary)] bg-[var(--bg-secondary)] px-3 py-2">
        <div className="flex min-w-0 items-center gap-1.5 text-xs text-[var(--text-muted)]">
          <span className="shrink-0 font-medium text-[var(--text-secondary)]">Recipe Studio</span>
          <span aria-hidden="true" className="shrink-0 text-[var(--border-primary)]">·</span>
          {/* Recipe switcher — a tab per recipe + an Add button. Each tab carries
              an inline ✕ delete control (only when >1 recipe), and the toolbar
              exposes a Duplicate button for the active recipe. Surfaces the
              store's recipes[] / setSelectedRecipeId / addRecipe / removeRecipe. */}
          <div
            role="tablist"
            aria-label="Recipes"
            data-testid="recipe-switcher"
            className="flex items-center gap-1 overflow-x-auto"
          >
            {recipes.map((r) => {
              const active = r.id === selectedRecipeId;
              return (
                <div
                  key={r.id}
                  data-testid="recipe-tab"
                  className={clsx(
                    'group/recipe-tab shrink-0 inline-flex items-center rounded transition-colors',
                    active
                      ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                      : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]',
                  )}
                >
                  <button
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setSelectedRecipeId(r.id)}
                    className="px-2 py-1 text-xs font-medium focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] rounded"
                  >
                    {r.name}
                    {active ? (
                      <span className="num ml-1.5 tabular-nums opacity-70">{stepCount}</span>
                    ) : null}
                  </button>
                  {recipes.length > 1 && (
                    <button
                      type="button"
                      data-testid="recipe-delete"
                      onClick={() => onDeleteRecipe(r.id, r.name)}
                      aria-label={`Remove ${r.name} recipe`}
                      className={clsx(
                        'mr-0.5 ml-0.5 inline-flex h-4 w-4 items-center justify-center rounded focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]',
                        active
                          ? 'text-[var(--on-primary)] hover:bg-[color-mix(in_srgb,var(--on-primary)_25%,transparent)]'
                          : 'text-[var(--text-muted)] hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] hover:text-[var(--destructive-text)]',
                      )}
                    >
                      <X className="h-3 w-3" aria-hidden="true" />
                    </button>
                  )}
                </div>
              );
            })}
            <button
              type="button"
              data-testid="recipe-add"
              onClick={addNewRecipe}
              aria-label="Add recipe"
              className="shrink-0 inline-flex items-center gap-1 rounded px-2 py-1 text-xs text-[var(--accent-text)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              Add
            </button>
            <button
              type="button"
              data-testid="recipe-duplicate"
              onClick={onDuplicateRecipe}
              disabled={!selectedRecipe}
              aria-label="Duplicate active recipe"
              className="shrink-0 inline-flex items-center gap-1 rounded px-2 py-1 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Copy className="h-3.5 w-3.5" aria-hidden="true" />
              Duplicate
            </button>
          </div>
        </div>
        <div className="flex flex-wrap items-center justify-end gap-1.5 gap-y-1">
          {onOpenWizard && (
            <>
              <button
                type="button"
                onClick={() => onOpenWizard('modeB')}
                className="rounded px-2 py-1 text-xs text-[var(--accent-text)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
              >
                Formula grid
              </button>
              {/* modeD — the Recipe Grid Builder (stage alternatives + parameter
                  combinations → populated-step recipes). Same plumbing as Formula
                  grid: onOpenWizard accepts any WizardMode, openWizard handles 'modeD'. */}
              <button
                type="button"
                data-testid="toolbar-recipe-grid"
                onClick={() => onOpenWizard('modeD')}
                className="inline-flex items-center gap-1.5 rounded px-2 py-1 text-xs text-[var(--accent-text)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
              >
                <Layers3 className="h-3.5 w-3.5" aria-hidden="true" />
                Recipe grid
              </button>
              {/* modeC — the Advanced Formula Builder (interactions / polynomials /
                  leave-one-out). Same plumbing as Formula grid: onOpenWizard
                  accepts any WizardMode, openWizard already handles 'modeC'. */}
              <button
                type="button"
                data-testid="toolbar-advanced-formula"
                onClick={() => onOpenWizard('modeC')}
                className="inline-flex items-center gap-1.5 rounded px-2 py-1 text-xs text-[var(--accent-text)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
              >
                <Wand2 className="h-3.5 w-3.5" aria-hidden="true" />
                Advanced formula
              </button>
            </>
          )}
          <span aria-hidden="true" className="mx-0.5 h-4 w-px bg-[var(--border-primary)]" />
          {/* "+ Add step" — toggles the Step Library panel (docked beside the
              pipeline, or stacked above it on a narrow studio). */}
          <button
            ref={paletteTriggerRef}
            type="button"
            data-testid="toolbar-add-step"
            onClick={() => (paletteOpen ? closePalette() : setPaletteOpen(true))}
            aria-haspopup="dialog"
            aria-expanded={paletteOpen}
            aria-controls={paletteOpen ? 'recipe-step-library-palette' : undefined}
            className={clsx(
              'inline-flex items-center gap-1.5 rounded px-2 py-1 text-xs font-medium focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]',
              paletteOpen
                ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                : 'text-[var(--accent-text)] hover:bg-[var(--bg-hover)]',
            )}
          >
            <Plus className="h-3.5 w-3.5" aria-hidden="true" />
            Add step
          </button>
          {/* One-tap Add for the common time-series and selection steps: adds the
              step at its pipeline stage and opens its settings, so a step costs
              one tap plus the edit (no search, close-library or reopen). */}
          {QUICK_ADD_STEPS.map((q) => (
            <button
              key={q.type}
              type="button"
              data-testid={`toolbar-quick-add-${q.type}`}
              aria-label={`Add ${q.label} step and edit its settings`}
              onClick={() => {
                const id = addStepAtStage(q.type);
                if (id) setEditingStepId(id);
              }}
              className="shell-hit inline-flex items-center gap-1 rounded px-2 py-1 text-xs text-[var(--accent-text)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              {q.label}
            </button>
          ))}
          {/* SAVE the active recipe as a named user template + LOAD / RENAME /
              DELETE saved templates. Save uses an inline name-input popover (no
              window.prompt); the load menu separates curated presets from the
              user's own saved templates and refreshes immediately after a save
              so a just-saved template is visible without re-opening. */}
          <RecipeTemplateManager
            activeRecipe={selectedRecipe}
            curatedPresets={curatedPresets}
            onLoadTemplate={onLoadTemplate}
            onLoadCuratedPreset={onLoadCuratedPreset}
          />
          {/* Insert a saved step-group (multi-select sequence) into the active
              recipe — fresh ids minted at insert via insertStepGroup. */}
          <div ref={groupMenuRef} className="relative">
            <button
              ref={groupTriggerRef}
              type="button"
              data-testid="toolbar-insert-stepgroup"
              onClick={toggleGroupMenu}
              aria-haspopup="menu"
              aria-expanded={groupMenuOpen}
              className="inline-flex items-center gap-1.5 rounded px-2 py-1 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
            >
              <Layers className="h-3.5 w-3.5" aria-hidden="true" />
              Insert step group
            </button>
            {groupMenuOpen && (
              <div
                ref={groupMenuListRef}
                role="menu"
                data-testid="toolbar-insert-stepgroup-menu"
                className="absolute right-0 z-50 mt-1 max-h-72 w-60 overflow-y-auto rounded-md border border-[var(--border-secondary)] bg-[var(--bg-primary)] p-1 shadow-xl"
              >
                {savedGroups.length === 0 ? (
                  <p role="none" className="px-2 py-2 text-xs text-[var(--text-muted)]">
                    No saved step groups yet. Multi-select steps in the pipeline and choose “Save
                    as step group”.
                  </p>
                ) : (
                  savedGroups.map((group) => (
                    <button
                      key={group.id}
                      type="button"
                      role="menuitem"
                      onClick={() => onInsertGroup(group)}
                      className="flex w-full items-center justify-between gap-2 rounded px-2 py-1.5 text-left text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
                    >
                      <span className="truncate">{group.name}</span>
                      <span className="num shrink-0 tabular-nums text-[var(--text-muted)]">
                        {group.steps.length} {group.steps.length === 1 ? 'step' : 'steps'}
                      </span>
                    </button>
                  ))
                )}
                {/* Move saved step groups to or from a JSON file. Plain buttons:
                    this menu's items are the saved groups only. */}
                <TemplateTransfer
                  variant="rows"
                  kinds={['step-group']}
                  onImported={() => setSavedGroups(getSavedStepGroupTemplates())}
                />
              </div>
            )}
          </div>
          {/* Preview / bake the active recipe — POSTs to /recipes/bake and opens
              the RecipePreviewModal (shared with the classic builder). */}
          <button
            type="button"
            data-testid="recipe-preview"
            onClick={onPreviewRecipe}
            disabled={!selectedRecipe || !dataConfig.selectedFileId || previewLoading}
            className="inline-flex items-center gap-1.5 rounded px-2 py-1 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Eye className="h-3.5 w-3.5" aria-hidden="true" />
            {previewLoading ? 'Previewing…' : 'Preview'}
          </button>
        </div>
      </div>

      {/* Library + work surface. With the library open on a wide studio the two
          sit side by side (library column, then formula strip + pipeline);
          otherwise the library stacks above. The library renders nothing while
          closed, and inserting keeps it open (several steps in a row). */}
      <div
        data-testid="recipe-studio-body"
        data-library={paletteOpen ? (libraryDocked ? 'docked' : 'stacked') : 'closed'}
        className={clsx(
          libraryDocked
            ? 'grid grid-cols-[minmax(0,28rem)_minmax(0,1fr)] items-start gap-3'
            : 'space-y-3',
        )}
        // Docked: the row is at least as tall as the side column may get. When
        // a step's settings (shorter than the library) take the column, the
        // page keeps its height and the sticky column keeps room to stay below
        // the header band.
        style={libraryDocked && sideBounds ? { minHeight: Math.max(0, sideBounds.available) } : undefined}
      >
        {paletteOpen && (
          <div
            data-testid="recipe-studio-side"
            className={clsx('min-w-0', libraryDocked && 'sticky self-start')}
            style={libraryDocked && sideBounds ? { top: sideBounds.top } : undefined}
          >
            <StepLibraryPalette
              id="recipe-step-library-palette"
              open={paletteOpen}
              onClose={closePalette}
              onInsert={(stepType, overrides) => {
                const id = addStepAtStage(stepType, overrides);
                if (id) setRevealStepId(id);
              }}
              triggerRef={paletteTriggerRef}
              recommendRequest={recommendTick}
              docked={libraryDocked}
              hidden={inspectorInSideColumn}
            />
            {inspectorInSideColumn && (
              <aside
                data-testid="recipe-inspector-drawer"
                aria-label="Step inspector"
                className="min-w-0 overflow-y-auto"
                style={sideBounds ? { maxHeight: Math.max(320, sideBounds.available) } : undefined}
              >
                <Inspector stepId={selectedStepId} onClose={() => setEditingStepId(null)} />
              </aside>
            )}
          </div>
        )}

      {/* ONE work surface (no inner tabs). `recipe-studio-rail` kept as the
          panel id for back-compat with tests. */}
      <div data-testid="recipe-studio-rail" className="min-w-0 space-y-3">
        {/* Formula strip — the active recipe's formula at a glance + the
            "Configure ▾" disclosure that reveals RecipeConfigPanel inline. */}
        <div
          data-testid="recipe-formula-strip"
          className="rounded-lg border border-[var(--border-secondary)] bg-[var(--bg-secondary)]"
        >
          <div className="flex flex-wrap items-center gap-2 px-3 py-2">
            <span className="shrink-0 text-xs font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              Formula
            </span>
            <code
              data-testid="recipe-formula-summary"
              title={selectedRecipe?.formula ?? ''}
              className="min-w-0 flex-1 truncate font-mono text-xs text-[var(--text-primary)]"
            >
              {formulaSummary}
            </code>
            <button
              type="button"
              data-testid="recipe-configure-toggle"
              onClick={() => setConfigureOpen((v) => !v)}
              aria-expanded={configureOpen}
              aria-controls="recipe-configure-panel"
              className="shell-hit inline-flex shrink-0 items-center gap-1 rounded px-2 py-1 text-xs font-medium text-[var(--accent-text)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
            >
              Configure
              {configureOpen ? (
                <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </button>
          </div>
          {configureOpen && (
            <div id="recipe-configure-panel" className="border-t border-[var(--border-secondary)] p-3">
              <RecipeConfigPanel />
            </div>
          )}
        </div>

        {/* Pipeline canvas (always mounted) + the Inspector DRAWER when a step
            is selected: a right-hand column on lg+, stacked below under lg. */}
        <div
          ref={layoutRef}
          className={clsx(
            sideBySide && selectedStepId !== null && !libraryDocked && 'grid grid-cols-[minmax(0,1fr)_22rem] items-start gap-4',
          )}
        >
          <div className="min-w-0">
            <PipelineCanvas
              selectedStepId={selectedStepId}
              onSelectStep={selectStep}
              revealStepId={revealStepId}
            />
          </div>
          {selectedStepId !== null && sideBySide && !libraryDocked && (
            <aside
              data-testid="recipe-inspector-drawer"
              aria-label="Step inspector"
              className="min-w-0 sticky self-start overflow-y-auto"
              style={
                sideBounds
                  ? { top: sideBounds.top, maxHeight: Math.max(320, sideBounds.available) }
                  : { top: '1rem' }
              }
            >
              <Inspector stepId={selectedStepId} onClose={() => setEditingStepId(null)} />
            </aside>
          )}
          {/* H-P0-8: narrow studio, the inspector opens as a sheet and takes
              focus on step tap (Modal focuses its first control). */}
          <Modal
            isOpen={selectedStepId !== null && !sideBySide && !libraryDocked}
            onClose={() => setEditingStepId(null)}
            title="Step settings"
            size="lg"
          >
            <div data-testid="recipe-inspector-drawer" aria-label="Step inspector">
              {selectedStepId !== null && !libraryDocked && (
                <Inspector stepId={selectedStepId} onClose={() => setEditingStepId(null)} />
              )}
            </div>
          </Modal>
        </div>
      </div>
      </div>

      {/* Recipe data preview (bake) — shared modal, opened by the Preview button. */}
      <RecipePreviewModal
        isOpen={showPreview}
        onClose={() => setShowPreview(false)}
        data={previewData}
      />
    </div>
  );
}
