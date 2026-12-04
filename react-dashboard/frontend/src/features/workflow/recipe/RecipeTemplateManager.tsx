/**
 * RecipeTemplateManager — the Recipe Studio toolbar control for SAVING the
 * active recipe's steps as a named user template and LOADING / RENAMING /
 * DELETING saved templates.
 *
 * This consolidates what used to be a `window.prompt`-based save and a
 * lazy-read load menu (both inline in RecipeStudio) into one self-contained,
 * accessible control with:
 *
 *   - SAVE: an inline name-input popover (no `window.prompt`). On submit it
 *     persists via `saveRecipeTemplate` and refreshes the in-memory list so the
 *     new template appears immediately (the previous lazy-read could go stale).
 *   - LOAD: a dropdown listing CURATED presets (code constants / backend) and
 *     USER-saved templates in two visually distinct sections. Loading applies
 *     the template as a NEW recipe (fresh ids) via `addRecipeFromTemplate`.
 *   - RENAME: an inline edit affordance per user template (pencil → input →
 *     persist via `updateRecipeTemplate`).
 *   - DELETE: a trash affordance per user template (persist via
 *     `deleteRecipeTemplate`).
 *
 * Persistence is localStorage-backed through the shared `templateStore` (the
 * unified `py-tidymodels-templates` key). User templates carry a distinct
 * `savedAt` + per-item delete/rename controls; curated presets are read-only
 * (labelled "curated", no destructive affordances) — so the two are always
 * visually separated.
 *
 * State (save/load/rename) is owned here; the only thing it reaches up for is
 * the active recipe + the load/apply path, passed in as props from the shell so
 * this component stays decoupled from RecipeStateContext directly.
 */
import { useEffect, useRef, useState } from 'react';
import { Check, FileText, Pencil, Save, Trash2, X } from 'lucide-react';
import { toast } from '../../../components/ui/toastStore';
import type { RecipeConfig } from '../../../store/workflowStore';
import {
  deleteRecipeTemplate,
  getSavedRecipeTemplates,
  saveRecipeTemplate,
  updateRecipeTemplate,
  type SavedRecipeTemplate,
} from '../templateStore';
import type { CuratedRecipePreset } from './curatedRecipePresets';
import { TemplateTransfer } from '../TemplateTransfer';

export interface RecipeTemplateManagerProps {
  /** The active recipe whose steps + formula are saved. Null disables Save. */
  activeRecipe: RecipeConfig | undefined;
  /** Curated presets (code constants + backend), shown above user templates. */
  curatedPresets: CuratedRecipePreset[];
  /** Apply a saved USER template as a new recipe (fresh ids; inherits formula). */
  onLoadTemplate: (tmpl: SavedRecipeTemplate) => void;
  /** Apply a CURATED preset as a new recipe (same apply path as user templates). */
  onLoadCuratedPreset: (preset: CuratedRecipePreset) => void;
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

export function RecipeTemplateManager({
  activeRecipe,
  curatedPresets,
  onLoadTemplate,
  onLoadCuratedPreset,
}: RecipeTemplateManagerProps): React.JSX.Element {
  // ---- Save-as-template popover (inline name input; replaces window.prompt) ----
  const [saveOpen, setSaveOpen] = useState(false);
  const [saveName, setSaveName] = useState('');
  const saveContainerRef = useRef<HTMLDivElement>(null);
  const saveTriggerRef = useRef<HTMLButtonElement>(null);
  const saveInputRef = useRef<HTMLInputElement>(null);

  // ---- Load / rename / delete menu ----
  const [menuOpen, setMenuOpen] = useState(false);
  const [savedTemplates, setSavedTemplates] = useState<SavedRecipeTemplate[]>([]);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState('');
  const menuContainerRef = useRef<HTMLDivElement>(null);
  const menuTriggerRef = useRef<HTMLButtonElement>(null);
  const menuListRef = useRef<HTMLDivElement>(null);

  const refreshTemplates = (): SavedRecipeTemplate[] => {
    const list = getSavedRecipeTemplates();
    setSavedTemplates(list);
    return list;
  };

  // Open the Save popover seeded with the active recipe's name; focus + select
  // the input so the user can type immediately or accept the default.
  const openSave = (): void => {
    if (!activeRecipe) return;
    setSaveName(activeRecipe.name);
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
    if (!activeRecipe) return;
    const name = saveName.trim();
    if (!name) {
      saveInputRef.current?.focus();
      return;
    }
    // Overwrite-on-save when the name collides with an EXISTING user template,
    // otherwise append. Keeps the saved list tidy (no silent duplicates) and is
    // the least-surprising behaviour for "save again under the same name".
    const existing = getSavedRecipeTemplates().find(
      (t) => t.name.toLowerCase() === name.toLowerCase(),
    );
    saveRecipeTemplate(name, activeRecipe, existing?.id);
    // Refresh the load list immediately so the new/updated template is visible
    // without re-opening (fixes the previous stale lazy-read).
    refreshTemplates();
    toast.success(
      existing ? `Updated template: ${name}` : `Saved template: ${name}`,
      `${activeRecipe.steps.length} ${activeRecipe.steps.length === 1 ? 'step' : 'steps'}`,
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

  const handleLoad = (tmpl: SavedRecipeTemplate): void => {
    onLoadTemplate(tmpl);
    setMenuOpen(false);
    menuTriggerRef.current?.focus();
  };

  const handleLoadCurated = (preset: CuratedRecipePreset): void => {
    onLoadCuratedPreset(preset);
    setMenuOpen(false);
    menuTriggerRef.current?.focus();
  };

  const handleDelete = (tmpl: SavedRecipeTemplate): void => {
    deleteRecipeTemplate(tmpl.id);
    refreshTemplates();
    if (renamingId === tmpl.id) setRenamingId(null);
    toast.info(`Deleted template: ${tmpl.name}`);
  };

  const startRename = (tmpl: SavedRecipeTemplate): void => {
    setRenamingId(tmpl.id);
    setRenameValue(tmpl.name);
  };

  const commitRename = (tmpl: SavedRecipeTemplate): void => {
    const next = renameValue.trim();
    if (!next || next === tmpl.name) {
      setRenamingId(null);
      return;
    }
    updateRecipeTemplate(tmpl.id, { name: next });
    refreshTemplates();
    setRenamingId(null);
    toast.success(`Renamed template: ${next}`);
  };

  return (
    <>
      {/* SAVE — inline name-input popover (no window.prompt). */}
      <div ref={saveContainerRef} className="relative">
        <button
          ref={saveTriggerRef}
          type="button"
          data-testid="toolbar-save-template"
          onClick={openSave}
          disabled={!activeRecipe}
          aria-haspopup="dialog"
          aria-expanded={saveOpen}
          className="inline-flex items-center gap-1.5 rounded px-2 py-1 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] disabled:cursor-not-allowed disabled:opacity-50"
        >
          <Save className="h-3.5 w-3.5" aria-hidden="true" />
          Save as template
        </button>
        {saveOpen && (
          <div
            role="dialog"
            aria-label="Save recipe as template"
            data-testid="recipe-save-template-popover"
            className="absolute right-0 z-50 mt-1 w-72 rounded-md border border-[var(--border-secondary)] bg-[var(--bg-primary)] p-3 shadow-xl"
          >
            <label
              htmlFor="recipe-template-name"
              className="mb-1 block text-[0.65rem] font-semibold uppercase tracking-wide text-[var(--text-muted)]"
            >
              Template name
            </label>
            <input
              id="recipe-template-name"
              ref={saveInputRef}
              data-testid="recipe-save-template-input"
              type="text"
              value={saveName}
              onChange={(e) => setSaveName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  commitSave();
                }
              }}
              placeholder="e.g. TS baseline + lags"
              className="w-full rounded border border-[var(--border-secondary)] bg-[var(--bg-secondary)] px-2 py-1.5 text-xs text-[var(--text-primary)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
            />
            <p className="mt-1.5 text-[0.65rem] text-[var(--text-muted)]">
              {activeRecipe
                ? `Saves ${activeRecipe.steps.length} ${
                    activeRecipe.steps.length === 1 ? 'step' : 'steps'
                  }. Reusing an existing name overwrites it.`
                : 'No active recipe to save.'}
            </p>
            <div className="mt-2.5 flex items-center justify-end gap-1.5">
              <button
                type="button"
                onClick={() => {
                  setSaveOpen(false);
                  saveTriggerRef.current?.focus();
                }}
                className="rounded px-2 py-1 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
              >
                Cancel
              </button>
              <button
                type="button"
                data-testid="recipe-save-template-confirm"
                onClick={commitSave}
                disabled={!saveName.trim()}
                className="inline-flex items-center gap-1.5 rounded bg-[var(--primary)] px-2.5 py-1 text-xs font-medium text-[var(--on-primary)] hover:opacity-90 focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] disabled:cursor-not-allowed disabled:opacity-50"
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
          data-testid="recipe-load-template"
          onClick={toggleMenu}
          aria-haspopup="menu"
          aria-expanded={menuOpen}
          className="inline-flex items-center gap-1.5 rounded px-2 py-1 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
        >
          <FileText className="h-3.5 w-3.5" aria-hidden="true" />
          Load recipe template
        </button>
        {menuOpen && (
          <div
            ref={menuListRef}
            role="menu"
            data-testid="recipe-load-template-menu"
            className="absolute right-0 z-50 mt-1 max-h-96 w-80 overflow-y-auto rounded-md border border-[var(--border-secondary)] bg-[var(--bg-primary)] p-1 shadow-xl"
          >
            {/* Curated presets — read-only code constants / backend. No
                destructive affordances; labelled "curated" to stay distinct. */}
            <p
              role="none"
              className="px-2 pb-1 pt-1.5 text-[0.65rem] font-semibold uppercase tracking-wide text-[var(--text-muted)]"
            >
              Curated presets
            </p>
            {curatedPresets.map((preset) => (
              <button
                key={preset.value}
                type="button"
                role="menuitem"
                data-testid="recipe-load-curated-item"
                onClick={() => handleLoadCurated(preset)}
                className="flex w-full min-w-0 flex-col items-start gap-0.5 rounded px-2 py-1.5 text-left text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
              >
                <span className="w-full truncate font-medium text-[var(--text-primary)]">
                  {preset.label}
                </span>
                <span className="num tabular-nums text-[var(--text-muted)]">
                  {preset.steps.length} {preset.steps.length === 1 ? 'step' : 'steps'} · curated
                </span>
              </button>
            ))}

            <div
              role="none"
              className="my-1 border-t border-[var(--border-secondary)]"
              aria-hidden="true"
            />

            {/* User-saved templates — carry their own formula + rename + delete. */}
            <p
              role="none"
              className="px-2 pb-1 pt-0.5 text-[0.65rem] font-semibold uppercase tracking-wide text-[var(--accent-text)]"
            >
              Your templates
            </p>
            {savedTemplates.length === 0 ? (
              <p role="none" className="px-2 py-2 text-xs text-[var(--text-muted)]">
                No saved recipe templates yet. Use “Save as template” to create one.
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
                      data-testid="recipe-rename-template-input"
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
                      aria-label={`Rename template: ${tmpl.name}`}
                      className="min-w-0 flex-1 rounded border border-[var(--border-secondary)] bg-[var(--bg-secondary)] px-2 py-1 text-xs text-[var(--text-primary)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
                    />
                    <button
                      type="button"
                      data-testid="recipe-rename-template-confirm"
                      onClick={() => commitRename(tmpl)}
                      aria-label="Confirm rename"
                      className="shrink-0 rounded p-1 text-[var(--success-text)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
                    >
                      <Check className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      onClick={() => setRenamingId(null)}
                      aria-label="Cancel rename"
                      className="shrink-0 rounded p-1 text-[var(--text-muted)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
                    >
                      <X className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                ) : (
                  <div
                    key={tmpl.id}
                    role="none"
                    className="flex items-center gap-1 rounded hover:bg-[var(--bg-hover)]"
                  >
                    <button
                      type="button"
                      role="menuitem"
                      data-testid="recipe-load-template-item"
                      onClick={() => handleLoad(tmpl)}
                      className="flex min-w-0 flex-1 flex-col items-start gap-0.5 rounded px-2 py-1.5 text-left text-xs text-[var(--text-secondary)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
                    >
                      <span className="w-full truncate font-medium text-[var(--text-primary)]">
                        {tmpl.name}
                      </span>
                      <span className="num tabular-nums text-[var(--text-muted)]">
                        {tmpl.steps.length} {tmpl.steps.length === 1 ? 'step' : 'steps'} · saved{' '}
                        {new Date(tmpl.savedAt).toLocaleDateString()}
                      </span>
                    </button>
                    <button
                      type="button"
                      data-testid="recipe-rename-template"
                      onClick={() => startRename(tmpl)}
                      aria-label={`Rename saved template: ${tmpl.name}`}
                      className="shrink-0 rounded p-1 text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
                    >
                      <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      data-testid="recipe-delete-template"
                      onClick={() => handleDelete(tmpl)}
                      aria-label={`Delete saved template: ${tmpl.name}`}
                      className="mr-1 shrink-0 rounded p-1 text-[var(--text-muted)] hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] hover:text-[var(--destructive-text)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                ),
              )
            )}
            {/* Move saved recipe templates to or from a JSON file. */}
            <TemplateTransfer kinds={['recipe']} onImported={refreshTemplates} />
          </div>
        )}
      </div>
    </>
  );
}
