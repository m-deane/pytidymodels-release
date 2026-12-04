/**
 * RecipeGridTemplateManager — the Recipe Grid Builder toolbar control for
 * SAVING the active grid (formula + stages) as a named user template and
 * LOADING / RENAMING / DELETING saved grid templates.
 *
 * This is the grid-spec twin of RecipeTemplateManager (the single-recipe
 * template control). It mirrors that component's exact persistence + UI pattern:
 *
 *   - SAVE: an inline name-input popover (no `window.prompt`). On submit it
 *     persists via `saveGridTemplate` and refreshes the in-memory list so the
 *     new template appears immediately. Saving under an EXISTING name overwrites
 *     (overwrite-on-name-collision) rather than duplicating.
 *   - LOAD: a dropdown listing the user's saved grid templates. Loading invokes
 *     `onLoad(spec)` with the saved formula + DEEP-CLONED stages so the live grid
 *     and the persisted template never share a reference.
 *   - RENAME: an inline edit affordance per template (pencil → input → persist
 *     via `updateGridTemplate`).
 *   - DELETE: a trash affordance per template (persist via `deleteGridTemplate`).
 *
 * Persistence is localStorage-backed through the shared `templateStore` (the
 * unified `py-tidymodels-templates` key), stored as a tagged `{ type: 'grid' }`
 * union member alongside recipe / workflow / step-group templates.
 *
 * Unlike RecipeTemplateManager there are no curated presets for grids, so this
 * is a single "Your grid templates" section.
 */
import { useEffect, useRef, useState } from 'react';
import { Check, FileText, Pencil, Save, Trash2, X } from 'lucide-react';
import { toast } from '../ui/toastStore';
import {
  deleteGridTemplate,
  getSavedGridTemplates,
  saveGridTemplate,
  updateGridTemplate,
} from '../../features/workflow/templateStore';
import type { RecipeGridSpec, SavedRecipeGridTemplate } from './recipeGridTypes';
import { TemplateTransfer } from '../../features/workflow/TemplateTransfer';

export interface RecipeGridTemplateManagerProps {
  /** The current grid spec (formula + stages) that "Save as template" persists. */
  spec: RecipeGridSpec;
  /** Apply a saved grid template — loads its formula + stages into the builder. */
  onLoad: (spec: RecipeGridSpec) => void;
}

/** A small WAI-ARIA menu-button: roving focus, Escape-to-close, outside-click. */
function useMenuKeyboard(
  open: boolean,
  close: () => void,
  containerRef: React.RefObject<HTMLDivElement | null>,
  listRef: React.RefObject<HTMLDivElement | null>,
  triggerRef: React.RefObject<HTMLButtonElement | null>,
): void {
  // Move focus into the menu when it opens.
  useEffect(() => {
    if (!open) return;
    listRef.current?.querySelector<HTMLElement>('[role="menuitem"]')?.focus();
  }, [open, listRef]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent): void => {
      if (!containerRef.current?.contains(e.target as Node)) close();
    };
    const onKeyDown = (e: KeyboardEvent): void => {
      if (e.key === 'Escape') {
        close();
        triggerRef.current?.focus();
        return;
      }
      // Don't hijack arrows while the user is typing in an inline rename field.
      const active = document.activeElement as HTMLElement | null;
      if (active && (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA')) return;
      const items = Array.from(
        listRef.current?.querySelectorAll<HTMLElement>('[role="menuitem"]') ?? [],
      );
      if (items.length === 0) return;
      const idx = items.indexOf(active as HTMLElement);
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
  }, [open, close, containerRef, listRef, triggerRef]);
}

/** Stage count is the natural "size" label for a grid template (like step count). */
function stageLabel(stages: SavedRecipeGridTemplate['stages']): string {
  const n = stages.length;
  return `${n} ${n === 1 ? 'stage' : 'stages'}`;
}

export function RecipeGridTemplateManager({
  spec,
  onLoad,
}: RecipeGridTemplateManagerProps): React.JSX.Element {
  // ---- Save-as-template popover (inline name input; replaces window.prompt) ----
  const [saveOpen, setSaveOpen] = useState(false);
  const [saveName, setSaveName] = useState('');
  const saveContainerRef = useRef<HTMLDivElement>(null);
  const saveTriggerRef = useRef<HTMLButtonElement>(null);
  const saveInputRef = useRef<HTMLInputElement>(null);

  // ---- Load / rename / delete menu ----
  const [menuOpen, setMenuOpen] = useState(false);
  const [savedTemplates, setSavedTemplates] = useState<SavedRecipeGridTemplate[]>([]);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState('');
  const menuContainerRef = useRef<HTMLDivElement>(null);
  const menuTriggerRef = useRef<HTMLButtonElement>(null);
  const menuListRef = useRef<HTMLDivElement>(null);

  const refreshTemplates = (): SavedRecipeGridTemplate[] => {
    const list = getSavedGridTemplates();
    setSavedTemplates(list);
    return list;
  };

  // Open the Save popover seeded with a sensible default name; focus + select
  // the input so the user can type immediately or accept the default.
  const openSave = (): void => {
    setSaveName('Recipe grid');
    setSaveOpen(true);
  };
  useEffect(() => {
    if (saveOpen) {
      saveInputRef.current?.focus();
      saveInputRef.current?.select();
    }
  }, [saveOpen]);

  // Outside-click / Escape dismissal for the Save popover.
  useEffect(() => {
    if (!saveOpen) return;
    const onPointerDown = (e: PointerEvent): void => {
      if (!saveContainerRef.current?.contains(e.target as Node)) setSaveOpen(false);
    };
    const onKeyDown = (e: KeyboardEvent): void => {
      if (e.key === 'Escape') {
        setSaveOpen(false);
        saveTriggerRef.current?.focus();
      }
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [saveOpen]);

  const commitSave = (): void => {
    const name = saveName.trim();
    if (!name) {
      saveInputRef.current?.focus();
      return;
    }
    // Overwrite-on-save when the name collides with an EXISTING grid template,
    // otherwise append. Keeps the saved list tidy (no silent duplicates) and is
    // the least-surprising behaviour for "save again under the same name".
    const existing = getSavedGridTemplates().find(
      (t) => t.name.toLowerCase() === name.toLowerCase(),
    );
    saveGridTemplate(name, spec, existing?.id);
    // Refresh the load list immediately so the new/updated template is visible.
    refreshTemplates();
    toast.success(
      existing ? `Updated grid template: ${name}` : `Saved grid template: ${name}`,
      stageLabel(spec.stages),
    );
    setSaveOpen(false);
    saveTriggerRef.current?.focus();
  };

  // Open the Load menu, refreshing the saved-template list at open time.
  const toggleMenu = (): void => {
    setMenuOpen((open) => {
      const next = !open;
      if (next) {
        refreshTemplates();
        setRenamingId(null);
      }
      return next;
    });
  };
  useMenuKeyboard(menuOpen, () => setMenuOpen(false), menuContainerRef, menuListRef, menuTriggerRef);

  const handleLoad = (tmpl: SavedRecipeGridTemplate): void => {
    // Hand the consumer a DEEP-CLONED spec so the live grid and the persisted
    // template never share a reference (stages carry nested params arrays).
    let stages: SavedRecipeGridTemplate['stages'];
    try {
      stages = structuredClone(tmpl.stages);
    } catch {
      stages = JSON.parse(JSON.stringify(tmpl.stages)) as SavedRecipeGridTemplate['stages'];
    }
    onLoad({ formula: tmpl.formula, stages });
    setMenuOpen(false);
    menuTriggerRef.current?.focus();
    toast.info(`Loaded grid template: ${tmpl.name}`);
  };

  const handleDelete = (tmpl: SavedRecipeGridTemplate): void => {
    deleteGridTemplate(tmpl.id);
    refreshTemplates();
    if (renamingId === tmpl.id) setRenamingId(null);
    toast.info(`Deleted grid template: ${tmpl.name}`);
  };

  const startRename = (tmpl: SavedRecipeGridTemplate): void => {
    setRenamingId(tmpl.id);
    setRenameValue(tmpl.name);
  };

  const commitRename = (tmpl: SavedRecipeGridTemplate): void => {
    const next = renameValue.trim();
    if (!next || next === tmpl.name) {
      setRenamingId(null);
      return;
    }
    updateGridTemplate(tmpl.id, { name: next });
    refreshTemplates();
    setRenamingId(null);
    toast.success(`Renamed grid template: ${next}`);
  };

  return (
    <>
      {/* SAVE — inline name-input popover (no window.prompt). */}
      <div ref={saveContainerRef} className="relative">
        <button
          ref={saveTriggerRef}
          type="button"
          data-testid="grid-save-template"
          onClick={openSave}
          aria-haspopup="dialog"
          aria-expanded={saveOpen}
          className="inline-flex items-center gap-1.5 rounded px-2 py-1 text-xs text-[var(--on-surface-muted)] hover:bg-[var(--state-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
        >
          <Save className="h-3.5 w-3.5" aria-hidden="true" />
          Save grid as template
        </button>
        {saveOpen && (
          <div
            role="dialog"
            aria-label="Save grid as template"
            data-testid="grid-save-template-popover"
            className="absolute right-0 z-50 mt-1 w-72 rounded-md border border-[var(--border)] bg-[var(--surface)] p-3 shadow-xl"
          >
            <label
              htmlFor="grid-template-name"
              className="mb-1 block text-[0.65rem] font-semibold uppercase tracking-wide text-[var(--on-surface-muted)]"
            >
              Template name
            </label>
            <input
              id="grid-template-name"
              ref={saveInputRef}
              data-testid="grid-save-template-input"
              type="text"
              value={saveName}
              onChange={(e) => setSaveName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  commitSave();
                }
              }}
              placeholder="e.g. scale × reduce sweep"
              className="w-full rounded border border-[var(--border)] bg-[var(--surface-2)] px-2 py-1.5 text-xs text-[var(--on-surface)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
            />
            <p className="mt-1.5 text-[0.65rem] text-[var(--on-surface-muted)]">
              {`Saves ${stageLabel(spec.stages)}. Reusing an existing name overwrites it.`}
            </p>
            <div className="mt-2.5 flex items-center justify-end gap-1.5">
              <button
                type="button"
                onClick={() => {
                  setSaveOpen(false);
                  saveTriggerRef.current?.focus();
                }}
                className="rounded px-2 py-1 text-xs text-[var(--on-surface-muted)] hover:bg-[var(--state-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
              >
                Cancel
              </button>
              <button
                type="button"
                data-testid="grid-save-template-confirm"
                onClick={commitSave}
                disabled={!saveName.trim()}
                className="inline-flex items-center gap-1.5 rounded bg-[var(--primary)] px-2.5 py-1 text-xs font-medium text-[var(--on-primary)] hover:opacity-90 focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)] disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Save className="h-3.5 w-3.5" aria-hidden="true" />
                Save
              </button>
            </div>
          </div>
        )}
      </div>

      {/* LOAD / RENAME / DELETE — dropdown menu. */}
      <div ref={menuContainerRef} className="relative">
        <button
          ref={menuTriggerRef}
          type="button"
          data-testid="grid-load-template"
          onClick={toggleMenu}
          aria-haspopup="menu"
          aria-expanded={menuOpen}
          className="inline-flex items-center gap-1.5 rounded px-2 py-1 text-xs text-[var(--on-surface-muted)] hover:bg-[var(--state-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
        >
          <FileText className="h-3.5 w-3.5" aria-hidden="true" />
          Load grid template
        </button>
        {menuOpen && (
          <div
            ref={menuListRef}
            role="menu"
            data-testid="grid-load-template-menu"
            className="absolute right-0 z-50 mt-1 max-h-96 w-80 overflow-y-auto rounded-md border border-[var(--border)] bg-[var(--surface)] p-1 shadow-xl"
          >
            <p
              role="none"
              className="px-2 pb-1 pt-1.5 text-[0.65rem] font-semibold uppercase tracking-wide text-[var(--accent-text)]"
            >
              Your grid templates
            </p>
            {savedTemplates.length === 0 ? (
              <p role="none" className="px-2 py-2 text-xs text-[var(--on-surface-muted)]">
                No saved grid templates yet. Use “Save grid as template” to create one.
              </p>
            ) : (
              savedTemplates.map((tmpl) =>
                renamingId === tmpl.id ? (
                  <div
                    key={tmpl.id}
                    role="none"
                    className="flex items-center gap-1 rounded px-1 py-1"
                  >
                    <input
                      data-testid="grid-rename-template-input"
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
                      aria-label={`Rename grid template: ${tmpl.name}`}
                      className="min-w-0 flex-1 rounded border border-[var(--border)] bg-[var(--surface-2)] px-2 py-1 text-xs text-[var(--on-surface)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
                    />
                    <button
                      type="button"
                      data-testid="grid-rename-template-confirm"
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
                    role="none"
                    className="flex items-center gap-1 rounded hover:bg-[var(--state-hover)]"
                  >
                    <button
                      type="button"
                      role="menuitem"
                      data-testid="grid-load-template-item"
                      onClick={() => handleLoad(tmpl)}
                      className="flex min-w-0 flex-1 flex-col items-start gap-0.5 rounded px-2 py-1.5 text-left text-xs text-[var(--on-surface-muted)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
                    >
                      <span className="w-full truncate font-medium text-[var(--on-surface)]">
                        {tmpl.name}
                      </span>
                      <span className="num tabular-nums text-[var(--on-surface-muted)]">
                        {stageLabel(tmpl.stages)} · saved{' '}
                        {new Date(tmpl.savedAt).toLocaleDateString()}
                      </span>
                    </button>
                    <button
                      type="button"
                      data-testid="grid-rename-template"
                      onClick={() => startRename(tmpl)}
                      aria-label={`Rename saved grid template: ${tmpl.name}`}
                      className="shrink-0 rounded p-1 text-[var(--on-surface-muted)] hover:bg-[var(--state-hover)] hover:text-[var(--on-surface)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
                    >
                      <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      data-testid="grid-delete-template"
                      onClick={() => handleDelete(tmpl)}
                      aria-label={`Delete saved grid template: ${tmpl.name}`}
                      className="mr-1 shrink-0 rounded p-1 text-[var(--on-surface-muted)] hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] hover:text-[var(--destructive-text)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)]"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                ),
              )
            )}
            {/* Move saved grid templates to or from a JSON file. */}
            <TemplateTransfer kinds={['grid']} onImported={refreshTemplates} />
          </div>
        )}
      </div>
    </>
  );
}
