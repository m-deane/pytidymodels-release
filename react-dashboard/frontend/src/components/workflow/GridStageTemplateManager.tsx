/**
 * GridStageTemplateManager — per-STAGE template controls for the Recipe Grid
 * Builder.
 *
 * Where RecipeGridTemplateManager saves/loads the WHOLE grid (formula + every
 * stage), this saves/loads a SINGLE stage so a user can curate a reusable
 * library of stages ("scale", "encode + reduce", a tuned lag sweep, …) and drop
 * any one of them into another grid later.
 *
 * Two exports:
 *   - GridStageTemplateSaveButton — a small icon button on a stage card that
 *     opens an inline name popover and persists THAT stage via
 *     `saveGridStageTemplate` (overwrite-on-name-collision).
 *   - GridStageTemplateMenu — an "Add stage from template" button near the
 *     builder's Add-Stage control. Lists TWO sections: a fixed, read-only
 *     "Curated stage templates" gallery (curatedRecipeGridStageTemplates.ts —
 *     one stage per curated recipe-combo category, no save/rename/delete) and
 *     "Your stage templates" (the user's own saved stages). Either section,
 *     on select, hands a stage to `onInsert` (the builder mints fresh ids
 *     before appending). Only the user section offers inline rename + delete.
 *
 * Both popovers are rendered through a PORTAL anchored to their trigger's
 * bounding rect: the stage card is `overflow-hidden` (rounded corners) and the
 * builder body is `overflow-y-auto`, either of which would CLIP an in-flow
 * absolutely-positioned dropdown. The portal sidesteps both and the z-index
 * stacking. Popovers close on outside-click, Escape, scroll, and resize.
 *
 * Persistence is localStorage-backed through the shared `templateStore` (the
 * unified `py-tidymodels-templates` key), stored as a tagged
 * `{ type: 'grid-stage' }` union member alongside recipe / workflow / grid /
 * step-group templates.
 */
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Bookmark, BookmarkPlus, Check, Pencil, Save, Trash2, X } from 'lucide-react';
import { toast } from '../ui/toastStore';
import {
  deleteGridStageTemplate,
  getSavedGridStageTemplates,
  saveGridStageTemplate,
  updateGridStageTemplate,
} from '../../features/workflow/templateStore';
import {
  buildCuratedGridStage,
  CURATED_GRID_STAGE_TEMPLATES,
  type CuratedGridStageTemplate,
} from './curatedRecipeGridStageTemplates';
import type { GridStage, SavedRecipeGridStageTemplate } from './recipeGridTypes';
import { TemplateTransfer } from '../../features/workflow/TemplateTransfer';

// ------------------------------------------------------------------
// Shared helpers
// ------------------------------------------------------------------

/** Alternative count is the natural "size" label for a stage template. */
function altLabel(stage: GridStage): string {
  const n = stage.alternatives.length;
  return `${n} ${n === 1 ? 'option' : 'options'}`;
}

/** Deep-clone a stage (structuredClone where available, JSON fallback). */
function cloneStage(stage: GridStage): GridStage {
  try {
    return structuredClone(stage);
  } catch {
    return JSON.parse(JSON.stringify(stage)) as GridStage;
  }
}

// ------------------------------------------------------------------
// PortalLayer — a fixed-position panel anchored to a trigger rect, escaping any
// clipping ancestor. Closes on outside-click / Escape / scroll / resize.
// ------------------------------------------------------------------

interface PortalLayerProps {
  open: boolean;
  triggerRef: React.RefObject<HTMLButtonElement | null>;
  onClose: () => void;
  width: number;
  label: string;
  children: React.ReactNode;
  testId?: string;
  role?: 'dialog' | 'menu';
}

function PortalLayer({
  open,
  triggerRef,
  onClose,
  width,
  label,
  children,
  testId,
  role = 'dialog',
}: PortalLayerProps): React.JSX.Element | null {
  const panelRef = useRef<HTMLDivElement>(null);

  // Anchor the panel under the trigger, right-aligned, clamped into the viewport.
  // Write the measured position onto the portal node. That keeps the menu in the
  // document as soon as it opens, without a setState from this layout effect.
  useLayoutEffect(() => {
    if (!open) return;
    const t = triggerRef.current;
    const panel = panelRef.current;
    if (!t || !panel) return;
    const r = t.getBoundingClientRect();
    const left = Math.max(8, Math.min(r.right - width, window.innerWidth - width - 8));
    panel.style.top = `${r.bottom + 4}px`;
    panel.style.left = `${left}px`;
  }, [open, triggerRef, width]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent): void => {
      if (panelRef.current?.contains(e.target as Node)) return;
      if (triggerRef.current?.contains(e.target as Node)) return;
      onClose();
    };
    const onKeyDown = (e: KeyboardEvent): void => {
      if (e.key !== 'Escape') return;
      // Let an inline rename field own Escape (cancel rename) without nuking
      // the whole menu.
      const active = document.activeElement as HTMLElement | null;
      if (
        active &&
        (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA') &&
        panelRef.current?.contains(active)
      ) {
        return;
      }
      onClose();
      triggerRef.current?.focus();
    };
    const onScrollOrResize = (): void => onClose();
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    // Capture-phase scroll so a scroll in ANY ancestor (the builder body) closes
    // the now-mispositioned panel rather than leaving it floating.
    window.addEventListener('scroll', onScrollOrResize, true);
    window.addEventListener('resize', onScrollOrResize);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('scroll', onScrollOrResize, true);
      window.removeEventListener('resize', onScrollOrResize);
    };
  }, [open, onClose, triggerRef]);

  if (!open) return null;
  return createPortal(
    <div
      ref={panelRef}
      role={role}
      aria-label={label}
      data-testid={testId}
      style={{ position: 'fixed', top: 0, left: 0, width }}
      className="z-[100] max-h-96 overflow-y-auto rounded-md border border-[var(--border)] bg-[var(--surface)] shadow-xl"
    >
      {children}
    </div>,
    document.body,
  );
}

// ------------------------------------------------------------------
// GridStageTemplateSaveButton — save ONE stage as a named template.
// ------------------------------------------------------------------

export interface GridStageTemplateSaveButtonProps {
  /** The stage this control persists when "Save" is confirmed. */
  stage: GridStage;
}

export function GridStageTemplateSaveButton({
  stage,
}: GridStageTemplateSaveButtonProps): React.JSX.Element {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState('');
  const triggerRef = useRef<HTMLButtonElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const openSave = (): void => {
    // Seed from the stage's own label so the common case is a single Enter.
    setName(stage.name?.trim() || 'Stage');
    setOpen(true);
  };

  useEffect(() => {
    if (open) {
      // Focus + select after the portal paints.
      const id = window.setTimeout(() => {
        inputRef.current?.focus();
        inputRef.current?.select();
      }, 0);
      return () => window.clearTimeout(id);
    }
  }, [open]);

  const commit = (): void => {
    const trimmed = name.trim();
    if (!trimmed) {
      inputRef.current?.focus();
      return;
    }
    // Overwrite-on-save when the name collides with an existing stage template,
    // otherwise append (no silent duplicates).
    const existing = getSavedGridStageTemplates().find(
      (t) => t.name.toLowerCase() === trimmed.toLowerCase(),
    );
    saveGridStageTemplate(trimmed, stage, existing?.id);
    toast.success(
      existing ? `Updated stage template: ${trimmed}` : `Saved stage template: ${trimmed}`,
      altLabel(stage),
    );
    setOpen(false);
    triggerRef.current?.focus();
  };

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        data-testid="grid-stage-save-template"
        onClick={openSave}
        aria-haspopup="dialog"
        aria-expanded={open}
        title="Save this stage as a reusable template"
        className="
          flex-shrink-0 p-1 rounded text-[var(--muted)]
          hover:text-[var(--primary)] hover:bg-[var(--state-hover)] transition-colors
        "
      >
        <Bookmark className="w-3.5 h-3.5" />
      </button>

      <PortalLayer
        open={open}
        triggerRef={triggerRef}
        onClose={() => setOpen(false)}
        width={272}
        label="Save stage as template"
        testId="grid-stage-save-template-popover"
        role="dialog"
      >
        <div className="p-3">
          <label
            htmlFor="grid-stage-template-name"
            className="mb-1 block text-[0.65rem] font-semibold uppercase tracking-wide text-[var(--on-surface-muted)]"
          >
            Stage template name
          </label>
          <input
            id="grid-stage-template-name"
            ref={inputRef}
            data-testid="grid-stage-save-template-input"
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                commit();
              }
            }}
            placeholder="e.g. encode + reduce"
            className="w-full rounded border border-[var(--border)] bg-[var(--surface-2)] px-2 py-1.5 text-xs text-[var(--on-surface)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
          />
          <p className="mt-1.5 text-[0.65rem] text-[var(--on-surface-muted)]">
            {`Saves this stage (${altLabel(stage)}). Reusing an existing name overwrites it.`}
          </p>
          <div className="mt-2.5 flex items-center justify-end gap-1.5">
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                triggerRef.current?.focus();
              }}
              className="rounded px-2 py-1 text-xs text-[var(--on-surface-muted)] hover:bg-[var(--state-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
            >
              Cancel
            </button>
            <button
              type="button"
              data-testid="grid-stage-save-template-confirm"
              onClick={commit}
              disabled={!name.trim()}
              className="inline-flex items-center gap-1.5 rounded bg-[var(--primary)] px-2.5 py-1 text-xs font-medium text-[var(--on-primary)] hover:opacity-90 focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Save className="h-3.5 w-3.5" aria-hidden="true" />
              Save
            </button>
          </div>
        </div>
      </PortalLayer>
    </>
  );
}

// ------------------------------------------------------------------
// GridStageTemplateMenu — load / rename / delete saved stage templates.
// ------------------------------------------------------------------

export interface GridStageTemplateMenuProps {
  /**
   * Called with a DEEP-CLONED saved stage when the user picks one. The consumer
   * (RecipeGridBuilder) mints fresh unique ids before appending it to the grid.
   */
  onInsert: (stage: GridStage) => void;
  /** Disable the trigger (e.g. when the grid is already at its stage cap). */
  disabled?: boolean;
}

export function GridStageTemplateMenu({
  onInsert,
  disabled = false,
}: GridStageTemplateMenuProps): React.JSX.Element {
  const [open, setOpen] = useState(false);
  const [saved, setSaved] = useState<SavedRecipeGridStageTemplate[]>([]);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState('');
  const triggerRef = useRef<HTMLButtonElement>(null);

  const refresh = (): SavedRecipeGridStageTemplate[] => {
    const list = getSavedGridStageTemplates();
    setSaved(list);
    return list;
  };

  const toggle = (): void => {
    setOpen((o) => {
      const next = !o;
      if (next) {
        refresh();
        setRenamingId(null);
      }
      return next;
    });
  };

  const handleInsert = (tmpl: SavedRecipeGridStageTemplate): void => {
    onInsert(cloneStage(tmpl.stage));
    setOpen(false);
    triggerRef.current?.focus();
    toast.info(`Added stage from template: ${tmpl.name}`);
  };

  // Curated entries are read-only and rebuilt on demand (never persisted), so
  // there's nothing to clone-protect against — buildCuratedGridStage already
  // mints fresh ids every call.
  const handleInsertCurated = (tmpl: CuratedGridStageTemplate): void => {
    onInsert(buildCuratedGridStage(tmpl));
    setOpen(false);
    triggerRef.current?.focus();
    toast.info(`Added stage from template: ${tmpl.name}`);
  };

  const handleDelete = (tmpl: SavedRecipeGridStageTemplate): void => {
    deleteGridStageTemplate(tmpl.id);
    refresh();
    if (renamingId === tmpl.id) setRenamingId(null);
    toast.info(`Deleted stage template: ${tmpl.name}`);
  };

  const startRename = (tmpl: SavedRecipeGridStageTemplate): void => {
    setRenamingId(tmpl.id);
    setRenameValue(tmpl.name);
  };

  const commitRename = (tmpl: SavedRecipeGridStageTemplate): void => {
    const next = renameValue.trim();
    if (!next || next === tmpl.name) {
      setRenamingId(null);
      return;
    }
    updateGridStageTemplate(tmpl.id, { name: next });
    refresh();
    setRenamingId(null);
    toast.success(`Renamed stage template: ${next}`);
  };

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        data-testid="grid-stage-load-template"
        onClick={toggle}
        disabled={disabled}
        aria-haspopup="menu"
        aria-expanded={open}
        title={
          disabled ? 'Stage limit reached' : 'Add a stage from a saved template'
        }
        className="
          flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs
          border-2 border-dashed border-[var(--border)]
          text-[var(--on-surface-muted)]
          hover:border-[var(--border-strong)] hover:bg-[var(--state-hover)]
          disabled:opacity-40 disabled:cursor-not-allowed
          transition-colors
        "
      >
        <BookmarkPlus className="w-3.5 h-3.5" />
        Add stage from template
      </button>

      <PortalLayer
        open={open}
        triggerRef={triggerRef}
        onClose={() => setOpen(false)}
        width={320}
        label="Add stage from template"
        testId="grid-stage-load-template-menu"
        role="menu"
      >
        <div className="p-1">
          <p className="px-2 pb-1 pt-1.5 text-[0.65rem] font-semibold uppercase tracking-wide text-[var(--accent-text)]">
            Curated stage templates
          </p>
          {CURATED_GRID_STAGE_TEMPLATES.map((tmpl) => (
            <div key={tmpl.id} className="rounded hover:bg-[var(--state-hover)]">
              <button
                type="button"
                role="menuitem"
                data-testid="grid-stage-load-curated-item"
                onClick={() => handleInsertCurated(tmpl)}
                title={tmpl.description}
                className="flex w-full min-w-0 flex-col items-start gap-0.5 rounded px-2 py-1.5 text-left text-xs text-[var(--on-surface-muted)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
              >
                <span className="w-full truncate font-medium text-[var(--on-surface)]">
                  {tmpl.name}
                </span>
                <span className="num tabular-nums text-[var(--on-surface-muted)]">
                  {tmpl.stepTypes.length} options
                </span>
              </button>
            </div>
          ))}
          <div className="my-1 border-t border-[var(--border)]" />
          <p className="px-2 pb-1 pt-1.5 text-[0.65rem] font-semibold uppercase tracking-wide text-[var(--accent-text)]">
            Your stage templates
          </p>
          {saved.length === 0 ? (
            <p className="px-2 py-2 text-xs text-[var(--on-surface-muted)]">
              No saved stage templates yet. Use the bookmark on a stage to save one.
            </p>
          ) : (
            saved.map((tmpl) =>
              renamingId === tmpl.id ? (
                <div key={tmpl.id} className="flex items-center gap-1 rounded px-1 py-1">
                  <input
                    data-testid="grid-stage-rename-template-input"
                    autoFocus
                    type="text"
                    value={renameValue}
                    onChange={(e) => setRenameValue(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault();
                        commitRename(tmpl);
                      } else if (e.key === 'Escape') {
                        e.preventDefault();
                        e.stopPropagation();
                        setRenamingId(null);
                      }
                    }}
                    aria-label={`Rename stage template: ${tmpl.name}`}
                    className="min-w-0 flex-1 rounded border border-[var(--border)] bg-[var(--surface-2)] px-2 py-1 text-xs text-[var(--on-surface)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
                  />
                  <button
                    type="button"
                    data-testid="grid-stage-rename-template-confirm"
                    onClick={() => commitRename(tmpl)}
                    aria-label="Confirm rename"
                    className="shrink-0 rounded p-1 text-[var(--success-text)] hover:bg-[var(--state-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
                  >
                    <Check className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setRenamingId(null)}
                    aria-label="Cancel rename"
                    className="shrink-0 rounded p-1 text-[var(--on-surface-muted)] hover:bg-[var(--state-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
                  >
                    <X className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
              ) : (
                <div
                  key={tmpl.id}
                  className="flex items-center gap-1 rounded hover:bg-[var(--state-hover)]"
                >
                  <button
                    type="button"
                    role="menuitem"
                    data-testid="grid-stage-load-template-item"
                    onClick={() => handleInsert(tmpl)}
                    className="flex min-w-0 flex-1 flex-col items-start gap-0.5 rounded px-2 py-1.5 text-left text-xs text-[var(--on-surface-muted)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
                  >
                    <span className="w-full truncate font-medium text-[var(--on-surface)]">
                      {tmpl.name}
                    </span>
                    <span className="num tabular-nums text-[var(--on-surface-muted)]">
                      {altLabel(tmpl.stage)} · saved {new Date(tmpl.savedAt).toLocaleDateString()}
                    </span>
                  </button>
                  <button
                    type="button"
                    data-testid="grid-stage-rename-template"
                    onClick={() => startRename(tmpl)}
                    aria-label={`Rename saved stage template: ${tmpl.name}`}
                    className="shrink-0 rounded p-1 text-[var(--on-surface-muted)] hover:bg-[var(--state-hover)] hover:text-[var(--on-surface)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
                  >
                    <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    data-testid="grid-stage-delete-template"
                    onClick={() => handleDelete(tmpl)}
                    aria-label={`Delete saved stage template: ${tmpl.name}`}
                    className="mr-1 shrink-0 rounded p-1 text-[var(--on-surface-muted)] hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] hover:text-[var(--destructive-text)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
                  >
                    <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
              ),
            )
          )}
          {/* Move saved stage templates to or from a JSON file. */}
          <TemplateTransfer kinds={['grid-stage']} onImported={refresh} />
        </div>
      </PortalLayer>
    </>
  );
}
