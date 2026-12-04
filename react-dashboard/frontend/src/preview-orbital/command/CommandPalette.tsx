/**
 * CommandPalette — the global ⌘K / Ctrl-K command surface for /orbital-app.
 *
 * Mounted ONCE by the gallery (OrbitalPreviewApp), available in every variation ×
 * every theme. A window keydown opens it; Escape and a backdrop click close it.
 * Focus is trapped inside the dialog while open and restored to the trigger on
 * close. A single search field filters a grouped command list — full keyboard
 * navigation (Up/Down/Home/End/Enter) with an ARIA combobox + listbox and
 * aria-activedescendant so screen readers track the highlighted command.
 *
 * Commands read DIRECTLY from the real stores (no mock data):
 *   • JUMP TO  — every SECTIONS entry, navigated via useOrbitalNav.setActiveSection
 *   • THEME    — the 4 ORBITAL_THEMES, switched via useOrbitalTheme.setTheme
 *   • ACTIONS  — import results (importSanitize + resultsStore.importResultFromJSON),
 *                clear all (resultsStore.clearResults + workflowStore.clearWorkflowHistory),
 *                open onboarding (onboardingStore.openWizard).
 *
 * Institutional taste: flat glass, restrained emerald accent, tabular meta,
 * data-justified motion (honours prefers-reduced-motion). 100% token-driven so it
 * re-themes under any data-orbital-theme. No external assets, StrictMode-safe.
 */
import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
} from 'react';
import { createPortal } from 'react-dom';

import { toast } from '../../components/ui/toastStore';
import { useOnboardingStore } from '../../store/onboardingStore';
import { useResultsStore } from '../../store/resultsStore';
import { useWorkflowStore } from '../../store/workflowStore';
import { sanitizeResultJson } from '../../utils/importSanitize';
import { openResultImportPicker } from '../../utils/resultBundleImport';
import { SECTIONS } from '../sections';
import { ORBITAL_THEMES } from '../theme/types';
import { useOrbitalTheme } from '../theme/useOrbitalTheme';
import { useOrbitalNav } from '../useOrbitalNav';

import styles from './command-palette.module.css';


/* ---- Command model -------------------------------------------------------- */

type CommandKind = 'section' | 'theme' | 'action';

interface Command {
  id: string;
  kind: CommandKind;
  /** group heading the command is listed under. */
  group: string;
  label: string;
  /** secondary descriptor (section group, theme blurb, action hint). */
  description?: string;
  /** small right-aligned tag (e.g. the section's Workflow/Models group). */
  tag?: string;
  /** marks the currently-active section / theme. */
  current?: boolean;
  /** theme palette swatch colour (CSS), only for theme commands. */
  swatch?: string;
  /** extra haystack tokens beyond label/description for fuzzy match. */
  keywords?: string;
  run: () => void;
}

/* ---- Inline icons (no external assets) ------------------------------------ */

function SearchIcon(): React.JSX.Element {
  return (
    <svg
      className={styles.searchIcon}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <circle cx="11" cy="11" r="7" />
      <line x1="21" y1="21" x2="16.65" y2="16.65" />
    </svg>
  );
}

function SectionIcon(): React.JSX.Element {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
      <rect x="3" y="3" width="7" height="7" rx="1" />
      <rect x="14" y="3" width="7" height="7" rx="1" />
      <rect x="14" y="14" width="7" height="7" rx="1" />
      <rect x="3" y="14" width="7" height="7" rx="1" />
    </svg>
  );
}

function ActionIcon({ name }: { name: string }): React.JSX.Element {
  if (name === 'import') {
    return (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
        <polyline points="7 10 12 15 17 10" />
        <line x1="12" y1="15" x2="12" y2="3" />
      </svg>
    );
  }
  if (name === 'clear') {
    return (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <polyline points="3 6 5 6 21 6" />
        <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
        <path d="M10 11v6M14 11v6" />
        <path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2" />
      </svg>
    );
  }
  // onboarding / help
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <circle cx="12" cy="12" r="9" />
      <path d="M9.5 9a2.5 2.5 0 0 1 5 .2c0 1.7-2.5 1.8-2.5 3.8" />
      <line x1="12" y1="17" x2="12" y2="17" />
    </svg>
  );
}

function ThemeSwatch({ color }: { color: string }): React.JSX.Element {
  return <span className={styles.swatch} style={{ background: color }} aria-hidden="true" />;
}

/* A representative palette colour per theme for the swatch. Pure visual hint; the
 * real re-theme is driven entirely by data-orbital-theme + themes.css. */
const THEME_SWATCH: Record<string, string> = {
  ayuemerald: '#34d399',
  ayuowl: '#ffcc66',
  light: '#f8fafc',
  mono: '#94a3b8',
  nightowl: '#3b8eff',
};

/* ---- Fuzzy filter --------------------------------------------------------- */

/** Subsequence match (every query char appears in order). Cheap + forgiving. */
function subsequenceMatch(haystack: string, needle: string): boolean {
  if (!needle) return true;
  let i = 0;
  for (let j = 0; j < haystack.length && i < needle.length; j += 1) {
    if (haystack[j] === needle[i]) i += 1;
  }
  return i === needle.length;
}

/* ---- Component ------------------------------------------------------------ */

export interface CommandPaletteProps {
  /**
   * H-P1-3: optional header element to portal the hint button into, so it sits
   * in the header row instead of adding a stray row above it. Inline when omitted.
   */
  hintSlot?: HTMLElement | null;
}

export function CommandPalette({ hintSlot = null }: CommandPaletteProps = {}): React.JSX.Element {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);

  const baseId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const hintRef = useRef<HTMLButtonElement>(null);
  /** element focused before the palette opened, restored on close. */
  const restoreFocusRef = useRef<HTMLElement | null>(null);
  /** mirrors `open` for the global keydown handler so toggling reads the live
   * value without re-subscribing the window listener on every open/close. */
  const openRef = useRef(false);
  /** false until the palette has been opened at least once, so the focus-restore
   * effect never steals focus to the hint button on initial mount. */
  const hasOpenedRef = useRef(false);

  // Real navigation + theme + stores (read-only consumption).
  const { activeSectionId, setActiveSection } = useOrbitalNav();
  const theme = useOrbitalTheme((s) => s.theme);
  const setTheme = useOrbitalTheme((s) => s.setTheme);
  const importResultFromJSON = useResultsStore((s) => s.importResultFromJSON);
  const clearResults = useResultsStore((s) => s.clearResults);
  const clearWorkflowHistory = useWorkflowStore((s) => s.clearWorkflowHistory);
  const openWizard = useOnboardingStore((s) => s.openWizard);

  const close = useCallback(() => {
    setOpen(false);
  }, []);

  // Opening always resets the transient search/highlight state synchronously in
  // the same render pass (not via an effect) so the palette is always fresh and
  // there are no cascading effect renders.
  const openPalette = useCallback((trigger: HTMLElement | null) => {
    restoreFocusRef.current = trigger;
    setQuery('');
    setActiveIndex(0);
    setOpen(true);
  }, []);

  const togglePalette = useCallback(
    (trigger: HTMLElement | null) => {
      if (openRef.current) {
        close();
      } else {
        openPalette(trigger);
      }
    },
    [close, openPalette],
  );

  /* --- Actions ------------------------------------------------------------- */

  const handleImport = useCallback((): void => {
    close();
    openResultImportPicker({
      importResultFromJSON,
      sanitizeJson: sanitizeResultJson,
      onSuccess: (result) => {
        toast.success(
          'Results imported',
          `Loaded ${result.modelStats.length} model(s) from "${result.name}"`,
        );
      },
      onError: (title, detail) => {
        toast.error(title, detail);
      },
    });
  }, [close, importResultFromJSON]);

  const handleClearAll = useCallback((): void => {
    clearResults();
    clearWorkflowHistory();
    close();
    toast.success('Cleared all runs', 'Results and workflow history were reset.');
  }, [clearResults, clearWorkflowHistory, close]);

  const handleOnboarding = useCallback((): void => {
    close();
    openWizard();
  }, [close, openWizard]);

  /* --- Build the full command list ---------------------------------------- */

  const commands = useMemo<Command[]>(() => {
    const sectionCommands: Command[] = SECTIONS.map((s) => ({
      id: `section-${s.id}`,
      kind: 'section',
      group: 'Jump to',
      label: s.label,
      description: `${s.group} section`,
      tag: s.group,
      current: s.id === activeSectionId,
      keywords: `${s.id} ${s.group} go open navigate`,
      run: () => {
        setActiveSection(s.id);
        close();
      },
    }));

    const themeCommands: Command[] = ORBITAL_THEMES.map((t) => ({
      id: `theme-${t.id}`,
      kind: 'theme',
      group: 'Theme',
      label: t.name,
      description: t.blurb,
      tag: t.light ? 'Light' : 'Dark',
      current: t.id === theme,
      swatch: THEME_SWATCH[t.id] ?? 'var(--primary)',
      keywords: `palette colour color theme ${t.id} ${t.light ? 'light' : 'dark'}`,
      run: () => {
        setTheme(t.id);
        // Theme switches re-theme the whole shell in place; keep the palette
        // open so the user can preview multiple palettes without reopening.
        setQuery('');
      },
    }));

    const actionCommands: Command[] = [
      {
        id: 'action-import',
        kind: 'action',
        group: 'Actions',
        label: 'Import results from JSON or CSV…',
        description: 'Load a results export or save_result_bundle CSVs',
        keywords: 'import upload load json csv file results open bundle',
        run: handleImport,
      },
      {
        id: 'action-clear',
        kind: 'action',
        group: 'Actions',
        label: 'Clear all runs',
        description: 'Reset results and workflow history',
        keywords: 'clear delete reset remove wipe runs history',
        run: handleClearAll,
      },
      {
        id: 'action-onboarding',
        kind: 'action',
        group: 'Actions',
        label: 'Open onboarding wizard',
        description: 'Reopen the guided getting-started tour',
        keywords: 'onboarding wizard help tour guide getting started intro',
        run: handleOnboarding,
      },
    ];

    return [...sectionCommands, ...themeCommands, ...actionCommands];
  }, [
    activeSectionId,
    theme,
    setActiveSection,
    setTheme,
    close,
    handleImport,
    handleClearAll,
    handleOnboarding,
  ]);

  /* --- Filter + group ------------------------------------------------------ */

  const filtered = useMemo<Command[]>(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands;
    return commands.filter((c) => {
      const hay = `${c.label} ${c.description ?? ''} ${c.keywords ?? ''}`.toLowerCase();
      return hay.includes(q) || subsequenceMatch(hay, q);
    });
  }, [commands, query]);

  // Ordered group headings with their first-in-list flag, for rendering.
  const groupOrder = useMemo<string[]>(() => {
    const seen: string[] = [];
    for (const c of filtered) if (!seen.includes(c.group)) seen.push(c.group);
    return seen;
  }, [filtered]);

  // Derive (never store) an in-range highlight so the filtered set shrinking can
  // never leave the index dangling past the end — no clamping effect needed.
  const safeActiveIndex =
    filtered.length === 0 ? -1 : Math.min(activeIndex, filtered.length - 1);

  /* --- Open / close lifecycle --------------------------------------------- */

  // Keep the open-state mirror current for the (stable) global keydown handler.
  useEffect(() => {
    openRef.current = open;
  }, [open]);

  // Global ⌘K / Ctrl-K toggle. Registered once for the app lifetime.
  useEffect(() => {
    const onKeyDown = (e: globalThis.KeyboardEvent): void => {
      if ((e.metaKey || e.ctrlKey) && (e.key === 'k' || e.key === 'K')) {
        e.preventDefault();
        togglePalette((document.activeElement as HTMLElement) ?? null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [togglePalette]);

  // Focus the input after the dialog paints; restore focus to the trigger when
  // it closes. Pure DOM side-effects only — no React state is set here.
  useEffect(() => {
    if (open) {
      hasOpenedRef.current = true;
      const raf = requestAnimationFrame(() => inputRef.current?.focus());
      return () => cancelAnimationFrame(raf);
    }
    // Only restore focus on a genuine open→close transition — never on the
    // initial mount (which would otherwise steal focus to the hint button).
    if (!hasOpenedRef.current) return undefined;
    const el = restoreFocusRef.current;
    restoreFocusRef.current = null;
    if (el && typeof el.focus === 'function' && document.contains(el)) {
      el.focus();
    } else {
      hintRef.current?.focus();
    }
    return undefined;
  }, [open]);

  // Scroll the active option into view as the highlight moves.
  useEffect(() => {
    if (!open) return;
    const el = listRef.current?.querySelector<HTMLElement>('[data-active="true"]');
    el?.scrollIntoView({ block: 'nearest' });
  }, [safeActiveIndex, open]);

  /* --- Keyboard handling within the dialog -------------------------------- */

  const onDialogKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>): void => {
    if (e.key === 'Escape') {
      e.preventDefault();
      close();
      return;
    }

    // Focus trap: Tab cycles only the input (the only tabbable control), so we
    // simply keep focus on it. The list is driven by arrow keys, not Tab.
    if (e.key === 'Tab') {
      e.preventDefault();
      inputRef.current?.focus();
      return;
    }

    const count = filtered.length;
    if (count === 0) return;
    // Base arithmetic on the clamped highlight so a shrunk filter set can never
    // wrap from a stale out-of-range index.
    const cur = safeActiveIndex < 0 ? 0 : safeActiveIndex;

    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setActiveIndex((cur + 1) % count);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setActiveIndex((cur - 1 + count) % count);
    } else if (e.key === 'Home') {
      e.preventDefault();
      setActiveIndex(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      setActiveIndex(count - 1);
    } else if (e.key === 'Enter') {
      e.preventDefault();
      filtered[cur]?.run();
    }
  };

  const optionId = (index: number): string => `${baseId}-opt-${index}`;
  const listboxId = `${baseId}-listbox`;

  /* --- Render -------------------------------------------------------------- */

  return (
    <div data-orbital-command="">
      {(() => {
        const hint = (
          <button
            ref={hintRef}
            type="button"
            className={`${styles.hint} shell-hit`}
            onClick={() => openPalette(hintRef.current)}
            aria-haspopup="dialog"
            aria-expanded={open}
            aria-label="Search commands"
            title="Open command palette (⌘K)"
          >
            <SearchIcon />
            <span>Search</span>
            <kbd className={styles.kbd}>⌘K</kbd>
          </button>
        );
        return hintSlot ? createPortal(hint, hintSlot) : hint;
      })()}

      {open && (
        <div
          className={styles.overlay}
          role="presentation"
          onPointerDown={(e) => {
            // H-P1-7: pointerdown, not mousedown (iOS Safari does not synthesise
            // mouse events for taps on non-clickable elements).
            // Backdrop click closes; clicks inside the dialog do not.
            if (e.target === e.currentTarget) close();
          }}
        >
          <div
            ref={dialogRef}
            className={styles.dialog}
            role="dialog"
            aria-modal="true"
            aria-label="Command palette"
            onKeyDown={onDialogKeyDown}
          >
            <div className={styles.searchRow}>
              <SearchIcon />
              <input
                ref={inputRef}
                type="text"
                className={styles.input}
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setActiveIndex(0);
                }}
                placeholder="Jump to a section, switch theme, or run an action…"
                role="combobox"
                aria-expanded
                aria-controls={listboxId}
                aria-autocomplete="list"
                aria-activedescendant={
                  safeActiveIndex >= 0 ? optionId(safeActiveIndex) : undefined
                }
                aria-label="Search commands"
                autoComplete="off"
                spellCheck={false}
              />
              <span className={styles.searchHint}>
                <kbd className={styles.footerKbd}>esc</kbd>
              </span>
              {/* H-P1-7: an iPad without a keyboard has no Escape. */}
              <button
                type="button"
                className={`${styles.closeBtn} shell-hit`}
                onClick={close}
                aria-label="Close command palette"
              >
                Close
              </button>
            </div>

            <ul ref={listRef} className={styles.list} role="listbox" id={listboxId}>
              {filtered.length === 0 && (
                <li className={styles.empty} role="presentation">
                  No commands match “{query}”.
                </li>
              )}

              {groupOrder.map((group, groupIdx) => {
                const headId = `${baseId}-grp-${groupIdx}`;
                return (
                  <li key={group} role="presentation">
                    <div
                      id={headId}
                      className={groupIdx === 0 ? styles.groupHeadFirst : styles.groupHead}
                      role="presentation"
                    >
                      {group}
                    </div>
                    <ul
                      role="group"
                      aria-labelledby={headId}
                      style={{ listStyle: 'none', margin: 0, padding: 0 }}
                    >
                      {filtered.map((cmd, index) =>
                      cmd.group === group ? (
                        <li
                          key={cmd.id}
                          id={optionId(index)}
                          role="option"
                          aria-selected={index === safeActiveIndex}
                          data-active={index === safeActiveIndex}
                          className={
                            index === safeActiveIndex ? styles.optionActive : styles.option
                          }
                          onMouseMove={() => setActiveIndex(index)}
                          onClick={() => cmd.run()}
                        >
                          <span className={styles.optionIcon}>
                            {cmd.kind === 'section' && <SectionIcon />}
                            {cmd.kind === 'theme' && (
                              <ThemeSwatch color={cmd.swatch ?? 'var(--primary)'} />
                            )}
                            {cmd.kind === 'action' && (
                              <ActionIcon
                                name={
                                  cmd.id === 'action-import'
                                    ? 'import'
                                    : cmd.id === 'action-clear'
                                      ? 'clear'
                                      : 'help'
                                }
                              />
                            )}
                          </span>
                          <span className={styles.optionBody}>
                            <span className={styles.optionLabel}>{cmd.label}</span>
                            {cmd.description && (
                              <span className={styles.optionDesc}>{cmd.description}</span>
                            )}
                          </span>
                          <span className={styles.optionMeta}>
                            {cmd.current && (
                              <>
                                <span className={styles.currentDot} aria-hidden="true" />
                                <span className={styles.metaTag}>Current</span>
                              </>
                            )}
                            {!cmd.current && cmd.tag && (
                              <span className={styles.metaTag}>{cmd.tag}</span>
                            )}
                          </span>
                        </li>
                        ) : null,
                      )}
                    </ul>
                  </li>
                );
              })}
            </ul>

            <div className={styles.footer}>
              <span className={styles.footerHint}>
                <kbd className={styles.footerKbd}>↑</kbd>
                <kbd className={styles.footerKbd}>↓</kbd>
                <span>navigate</span>
              </span>
              <span className={styles.footerHint}>
                <kbd className={styles.footerKbd}>↵</kbd>
                <span>select</span>
              </span>
              <span className={styles.footerHint}>
                <kbd className={styles.footerKbd}>esc</kbd>
                <span>close</span>
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
