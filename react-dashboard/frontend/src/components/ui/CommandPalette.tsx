/**
 * Command Palette (⌘K / Ctrl+K) — GRAFT-COMMAND-SPINE (P2-4)
 *
 * The keyboard spine of the Adaptive Instrument: type a verb, jump to any
 * control or run any action — every section is reachable in one or two
 * keystrokes.
 *
 * Design contract:
 *  • Verbs map **1:1 to existing store setters** — NEVER a second write path
 *    (B's risk #3 / R4). Each action below calls exactly one existing setter,
 *    or scrolls to a section anchor.
 *  • Self-contained: owns its own global ⌘K keydown listener (useEffect) and
 *    renders its own overlay. The classic shell (App.tsx) mounts a bare
 *    <CommandPalette/> once, so it opens on every classic page and lists every
 *    page; the builder's section jumps and actions are added on Build & Execute.
 *  • a11y mirrors components/ui/Modal.tsx: focus trap (Tab/Shift+Tab wrap),
 *    Escape closes + restores focus to the trigger, role/aria semantics,
 *    auto-focus the search input on open.
 *  • Institutional, tokens-not-hex (F-28/F-31): dense divide-y rows, token
 *    scrim (NOT backdrop-blur), focus-visible --ring, no glow/gradient.
 *    Keyboard-invoked: the scrim and panel appear with no animation.
 */

import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { clsx } from 'clsx';
import {
  Search,
  Database,
  ChefHat,
  Cpu,
  Layers,
  Sliders,
  Play,
  Gauge,
  Sparkles,
  Eye,
  Network,
  Repeat,
  Trash2,
  type LucideIcon,
} from 'lucide-react';
import { useNavigationStore } from '../../store/navigationStore';
import { useWorkflowStore } from '../../store/workflowStore';
import { buildPageCommands, type Command } from './pageCommands';
import { toast } from './toastStore';

// ---------------------------------------------------------------------------
// Command model
// ---------------------------------------------------------------------------

// The scroll-spy section anchors (`section-<id>`) already exist in the
// monolith (discovered read-only); we only reference them, never create them.
type SectionId = 'data' | 'recipe' | 'model' | 'split' | 'tuning' | 'execute';

/**
 * Scroll to a scroll-spy section anchor. The anchors (`section-<id>`) already
 * exist in the monolith — discovered read-only. We never create them here.
 */
function scrollToSection(section: SectionId) {
  const el = document.getElementById(`section-${section}`);
  el?.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ---------------------------------------------------------------------------
// Command registry — every verb is one existing setter (or a scroll).
// ---------------------------------------------------------------------------

/** Builder commands: they scroll to, or set, controls that exist only on the Build page. */
function buildBuilderCommands(): Command[] {
  const cmds: Command[] = [];

  // --- Jump to a section ---------------------------------------------------
  // Each scrolls to the section anchor; the section's own "Customise" button
  // opens its panel.
  const jumps: Array<{
    section: SectionId;
    title: string;
    hint: string;
    keywords: string;
    icon: LucideIcon;
  }> = [
    {
      section: 'data',
      title: 'Go to Data',
      hint: 'Upload, columns, roles',
      keywords: 'data upload csv columns roles target outcome group date',
      icon: Database,
    },
    {
      section: 'recipe',
      title: 'Go to Data Preparation',
      hint: 'Recipe · steps, formula, features',
      keywords: 'recipe preprocessing steps formula features lag rolling preparation',
      icon: ChefHat,
    },
    {
      section: 'model',
      title: 'Go to Models',
      hint: 'Add / compare models',
      keywords: 'model models gallery add baseline xgboost arima linear compare engine',
      icon: Cpu,
    },
    {
      section: 'split',
      title: 'Go to Split',
      hint: 'How we measure accuracy · CV',
      keywords: 'split train test cross validation cv walk forward holdout accuracy',
      icon: Layers,
    },
    {
      section: 'tuning',
      title: 'Go to Tuning',
      hint: 'Auto-optimise hyperparameters',
      keywords: 'tuning tune optimise hyperparameter grid bayes genetic search effort',
      icon: Sliders,
    },
    {
      section: 'execute',
      title: 'Go to Run',
      hint: 'Execute the workflow',
      keywords: 'execute run start fit launch go',
      icon: Play,
    },
  ];
  for (const j of jumps) {
    cmds.push({
      id: `jump-${j.section}`,
      title: j.title,
      hint: j.hint,
      keywords: j.keywords,
      group: 'jump',
      icon: j.icon,
      run: () => {
        scrollToSection(j.section);
      },
    });
  }

  // The metric, fitting and execution options live in the Execute section.
  cmds.push({
    id: 'jump-advanced',
    title: 'Go to fitting options',
    hint: 'Execute · metrics, fitting & execution options',
    keywords: 'advanced fitting flatten folds metrics execution options n_jobs',
    group: 'jump',
    icon: Eye,
    run: () => {
      scrollToSection('execute');
    },
  });

  // --- Tuning method (setWorkflowSetConfig) --------------------------------
  // One setter; CP-6 resolution — `tune ...` from anywhere makes Tuning live.
  const tuningMethods: Array<{
    method: 'none' | 'grid' | 'random' | 'bayes' | 'genetic';
    title: string;
    keywords: string;
  }> = [
    { method: 'none', title: 'Turn tuning OFF', keywords: 'tuning off none disable defaults sensible' },
    { method: 'grid', title: 'Tune: Grid search', keywords: 'tune tuning grid search method balanced' },
    { method: 'random', title: 'Tune: Random search', keywords: 'tune tuning random search method fast' },
    { method: 'bayes', title: 'Tune: Bayesian', keywords: 'tune tuning bayes bayesian search method thorough' },
    { method: 'genetic', title: 'Tune: Genetic algorithm', keywords: 'tune tuning genetic algorithm ga search method' },
  ];
  for (const tm of tuningMethods) {
    cmds.push({
      id: `tuning-${tm.method}`,
      title: tm.title,
      hint: 'Tuning method',
      keywords: tm.keywords,
      group: 'action',
      icon: Sliders,
      run: () => {
        useWorkflowStore.getState().setWorkflowSetConfig({ tuningMethod: tm.method });
        scrollToSection('tuning');
        toast.success(tm.title);
      },
    });
  }

  // --- Advanced toggles (setWorkflowSetConfig) -----------------------------
  // Each reads current value and flips it via the SAME setter the panel uses.
  const toggle = (
    key: 'perGroupPrep' | 'flattenFolds' | 'verbose' | 'suppressWarnings',
    onLabel: string,
    offLabel: string,
    keywords: string,
    icon: LucideIcon
  ): Command => ({
    id: `toggle-${key}`,
    title: `Toggle ${onLabel}`,
    hint: 'Advanced fitting',
    keywords,
    group: 'action',
    icon,
    run: () => {
      const current = useWorkflowStore.getState().workflowSetConfig[key];
      const next = !current;
      useWorkflowStore.getState().setWorkflowSetConfig({ [key]: next });
      scrollToSection('execute');
      toast.success(`${next ? onLabel : offLabel} ${next ? 'on' : 'off'}`);
    },
  });
  cmds.push(
    toggle('perGroupPrep', 'Per-group prep', 'Per-group prep', 'per group prep leak safe fitting advanced', Network),
    toggle('flattenFolds', 'Flatten folds', 'Flatten folds', 'flatten folds nested parallel fitting advanced', Repeat),
    toggle('verbose', 'Verbose logging', 'Verbose logging', 'verbose logging progress fitting advanced', Eye),
    toggle('suppressWarnings', 'Suppress warnings', 'Suppress warnings', 'suppress warnings clean output fitting advanced', Eye)
  );

  // --- Parallel workers presets (setWorkflowSetConfig) ---------------------
  const workerPresets: Array<{ n: number; title: string; keywords: string }> = [
    { n: 1, title: 'Parallel workers: 1 (sequential)', keywords: 'parallel workers n_jobs sequential one 1 cores' },
    { n: -1, title: 'Parallel workers: all cores', keywords: 'parallel workers n_jobs all cores maximum -1' },
    { n: -2, title: 'Parallel workers: all but one', keywords: 'parallel workers n_jobs all but one -2 cores' },
  ];
  for (const wp of workerPresets) {
    cmds.push({
      id: `workers-${wp.n}`,
      title: wp.title,
      hint: 'Execution',
      keywords: wp.keywords,
      group: 'action',
      icon: Gauge,
      run: () => {
        useWorkflowStore.getState().setWorkflowSetConfig({ parallelWorkers: wp.n });
        toast.success(wp.title);
      },
    });
  }

  // --- Run (requestRun) ----------------------------------------------------
  // requestRun is the shared run-orchestration handoff; the Execute effect
  // observes pendingRun and starts (or scrolls to Execute) — one setter.
  cmds.push({
    id: 'action-run',
    title: 'Run workflow',
    hint: 'Start execution',
    keywords: 'run execute start go fit launch',
    group: 'action',
    icon: Play,
    run: () => {
      useWorkflowStore.getState().requestRun();
      toast.success('Run requested');
    },
  });

  // --- Clear All (resetWorkflowKeepData) -----------------------------------
  // Resets recipes/models/tuning to defaults while keeping uploaded data and
  // column roles — the single existing "start over" setter.
  cmds.push({
    id: 'action-clear',
    title: 'Clear All',
    hint: 'Reset config · keeps your data',
    keywords: 'clear all reset start over wipe config',
    group: 'action',
    icon: Trash2,
    run: () => {
      useWorkflowStore.getState().resetWorkflowKeepData();
      toast.success('Configuration cleared');
    },
  });

  return cmds;
}

// ---------------------------------------------------------------------------
// Fuzzy filter — simple subsequence + token match, deterministic order.
// ---------------------------------------------------------------------------

function matches(query: string, cmd: Command): boolean {
  if (!query) return true;
  const haystack = `${cmd.title} ${cmd.hint} ${cmd.keywords}`.toLowerCase();
  // Every whitespace-separated token in the query must appear in the haystack.
  return query
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean)
    .every((tok) => haystack.includes(tok));
}

const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';

const GROUP_LABELS: Record<Command['group'], string> = {
  page: 'Go to page',
  jump: 'Jump to builder section',
  action: 'Builder actions',
};

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

export function CommandPalette() {
  const [isOpen, setIsOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);

  const dialogRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  // Every page is listed on every page. The builder's own commands act on
  // controls that only exist on Build & Execute, so they are listed there only.
  const onBuildPage = useNavigationStore(
    (s) => s.mainSection === 'workflow' && s.workflowTab === 'build',
  );
  const commands = useMemo(
    () => (onBuildPage ? [...buildBuilderCommands(), ...buildPageCommands()] : buildPageCommands()),
    [onBuildPage],
  );

  const filtered = useMemo(
    () => commands.filter((c) => matches(query, c)),
    [commands, query]
  );

  const close = useCallback(() => {
    setIsOpen(false);
    setQuery('');
    setActiveIndex(0);
  }, []);

  const runCommand = useCallback(
    (cmd: Command | undefined) => {
      if (!cmd) return;
      // Close FIRST so focus restoration + scroll/setter run on a settled DOM.
      close();
      // Defer the action a tick so the overlay unmount/focus-restore completes
      // before we scroll the underlying page (avoids a focus fight).
      window.setTimeout(() => cmd.run(), 0);
    },
    [close]
  );

  // --- Self-contained global ⌘K / Ctrl+K listener --------------------------
  // Opens (or toggles) the palette. This is the ONLY thing the orchestrator
  // needs — no props, no external wiring.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const isK = e.key.toLowerCase() === 'k';
      if (isK && (e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey) {
        e.preventDefault();
        setIsOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // --- Focus management: save + restore (mirror Modal.tsx) ------------------
  useEffect(() => {
    if (isOpen) {
      previousFocusRef.current = document.activeElement as HTMLElement | null;
      // Auto-focus the search input shortly after mount.
      const timer = window.setTimeout(() => inputRef.current?.focus(), 50);
      return () => window.clearTimeout(timer);
    }
    if (previousFocusRef.current) {
      previousFocusRef.current.focus();
      previousFocusRef.current = null;
    }
    return undefined;
  }, [isOpen]);

  // Keep the active row in bounds whenever the filtered set changes.
  useEffect(() => {
    setActiveIndex((i) => Math.min(i, Math.max(0, filtered.length - 1)));
  }, [filtered.length]);

  // Scroll the active row into view as the user arrows through.
  useEffect(() => {
    if (!isOpen) return;
    const list = listRef.current;
    if (!list) return;
    const active = list.querySelector<HTMLElement>(`[data-cmd-index="${activeIndex}"]`);
    active?.scrollIntoView({ block: 'nearest' });
  }, [activeIndex, isOpen]);

  // --- Keydown inside the dialog: Escape, focus trap, arrow-nav, Enter ------
  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLDivElement>) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        close();
        return;
      }

      if (e.key === 'ArrowDown') {
        e.preventDefault();
        setActiveIndex((i) => (filtered.length === 0 ? 0 : (i + 1) % filtered.length));
        return;
      }
      if (e.key === 'ArrowUp') {
        e.preventDefault();
        setActiveIndex((i) =>
          filtered.length === 0 ? 0 : (i - 1 + filtered.length) % filtered.length
        );
        return;
      }
      if (e.key === 'Enter') {
        e.preventDefault();
        runCommand(filtered[activeIndex]);
        return;
      }

      // Focus trap — wrap Tab / Shift+Tab within the dialog (mirror Modal.tsx).
      if (e.key === 'Tab') {
        const focusable = dialogRef.current?.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR);
        if (!focusable || focusable.length === 0) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (e.shiftKey) {
          if (document.activeElement === first) {
            e.preventDefault();
            last.focus();
          }
        } else if (document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    },
    [filtered, activeIndex, close, runCommand]
  );

  // Render filtered commands grouped, preserving registry order, with a flat
  // index map so arrow-nav and Enter resolve to the right command.
  const groups = useMemo(() => {
    const order: Command['group'][] = ['jump', 'action', 'page'];
    let flatIndex = 0;
    return order
      .map((group) => {
        const items = filtered
          .filter((c) => c.group === group)
          .map((cmd) => ({ cmd, index: flatIndex++ }));
        return { group, items };
      })
      .filter((g) => g.items.length > 0);
  }, [filtered]);

  if (!isOpen) return null;

  return (
        <Fragment>
          {/* Scrim — token-based, NOT backdrop-blur (institutional). No motion: this UI is keyboard-invoked. */}
          <div
            onClick={close}
            className="fixed inset-0 z-[var(--z-modal)] bg-[var(--scrim,rgba(0,0,0,0.6))]"
            aria-hidden="true"
          />

          {/* Palette */}
          <div className="fixed inset-0 z-[var(--z-modal)] overflow-y-auto">
            <div className="flex min-h-full items-start justify-center p-4 pt-[12vh]">
              <div
                ref={dialogRef}
                role="dialog"
                aria-modal="true"
                aria-label="Command palette"
                onKeyDown={handleKeyDown}
                className={clsx(
                  'relative w-full max-w-xl overflow-hidden rounded-[var(--radius-lg)]',
                  'bg-[var(--surface)] border border-[var(--border)]',
                  'shadow-[var(--shadow-xl)]'
                )}
              >
                {/* Search input */}
                <div className="flex items-center gap-3 border-b border-[var(--border)] px-4">
                  <Search
                    className="h-4 w-4 flex-shrink-0 text-[var(--muted)]"
                    aria-hidden="true"
                  />
                  <input
                    ref={inputRef}
                    type="text"
                    role="combobox"
                    aria-expanded="true"
                    aria-controls="command-palette-list"
                    aria-activedescendant={
                      filtered[activeIndex] ? `command-item-${activeIndex}` : undefined
                    }
                    aria-label="Type a command or search"
                    placeholder="Type a command or search…"
                    value={query}
                    onChange={(e) => {
                      setQuery(e.target.value);
                      setActiveIndex(0);
                    }}
                    className={clsx(
                      'w-full bg-transparent py-3.5 text-sm text-[var(--on-surface)]',
                      'placeholder:text-[var(--muted)] focus:outline-none'
                    )}
                  />
                  <kbd
                    className={clsx(
                      'hidden flex-shrink-0 rounded border px-1.5 py-0.5 text-xs sm:inline-block',
                      'border-[var(--border)] bg-[var(--surface-2)] font-[var(--font-mono)] text-[var(--muted)]'
                    )}
                  >
                    ESC
                  </kbd>
                </div>

                {/* Results */}
                <ul
                  ref={listRef}
                  id="command-palette-list"
                  role="listbox"
                  aria-label="Commands"
                  className="max-h-[min(60vh,28rem)] divide-y divide-[var(--border)] overflow-y-auto"
                >
                  {filtered.length === 0 ? (
                    <li className="px-4 py-8 text-center text-sm text-[var(--on-surface-muted)]">
                      No commands match{' '}
                      <span className="font-[var(--font-mono)] text-[var(--accent-text)]">
                        {query}
                      </span>
                    </li>
                  ) : (
                    groups.map(({ group, items }) => (
                      <li key={group} role="presentation">
                        <div
                          className={clsx(
                            'flex items-center gap-2 px-4 pt-3 pb-1.5',
                            'text-xs font-medium uppercase tracking-wider text-[var(--muted)]'
                          )}
                        >
                          {GROUP_LABELS[group]}
                          <Sparkles className="h-3 w-3" aria-hidden="true" />
                        </div>
                        <ul role="presentation" className="divide-y divide-[var(--border)]">
                          {items.map(({ cmd, index }) => {
                            const Icon = cmd.icon;
                            const isActive = index === activeIndex;
                            return (
                              <li key={cmd.id} role="presentation">
                                <button
                                  type="button"
                                  id={`command-item-${index}`}
                                  data-cmd-index={index}
                                  role="option"
                                  aria-selected={isActive}
                                  onMouseEnter={() => setActiveIndex(index)}
                                  onClick={() => runCommand(cmd)}
                                  className={clsx(
                                    'flex w-full items-center gap-3 px-4 py-2.5 text-left',
                                    'transition-colors focus:outline-none',
                                    'focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[var(--ring)]',
                                    isActive
                                      ? 'bg-[var(--state-hover)]'
                                      : 'hover:bg-[var(--state-hover)]'
                                  )}
                                >
                                  <Icon
                                    className={clsx(
                                      'h-4 w-4 flex-shrink-0',
                                      isActive
                                        ? 'text-[var(--accent-text)]'
                                        : 'text-[var(--muted)]'
                                    )}
                                    aria-hidden="true"
                                  />
                                  <span className="min-w-0 flex-1">
                                    <span className="block truncate text-sm text-[var(--on-surface)]">
                                      {cmd.title}
                                    </span>
                                    <span className="block truncate text-xs text-[var(--on-surface-muted)]">
                                      {cmd.hint}
                                    </span>
                                  </span>
                                </button>
                              </li>
                            );
                          })}
                        </ul>
                      </li>
                    ))
                  )}
                </ul>

                {/* Footer hint */}
                <div
                  className={clsx(
                    'flex items-center justify-between gap-3 border-t border-[var(--border)] px-4 py-2',
                    'text-xs text-[var(--muted)]'
                  )}
                >
                  <span className="flex items-center gap-2">
                    <kbd className="rounded border border-[var(--border)] bg-[var(--surface-2)] px-1.5 py-0.5 font-[var(--font-mono)]">
                      ↑↓
                    </kbd>
                    navigate
                    <kbd className="rounded border border-[var(--border)] bg-[var(--surface-2)] px-1.5 py-0.5 font-[var(--font-mono)]">
                      ↵
                    </kbd>
                    select
                  </span>
                  <span className="tabular-nums">
                    {filtered.length} command{filtered.length === 1 ? '' : 's'}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </Fragment>
  );
}

export default CommandPalette;
