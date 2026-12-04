/**
 * BuilderHeader — the ONE sticky band of the Ledger redesign (2026-08).
 *
 * Replaces the previous two bands (a utility row + the section spine). Left to
 * right: the aggregate "Required N/3" caption · the six section pills (status
 * glyph + label; the micro-summary sits under the label at lg+) · Code toggle ·
 * Setup with AI · a ⋯ overflow menu carrying the secondary actions (Save
 * workflow as template, Clear all — destructive last).
 *
 * Status is never conveyed by colour alone (glyph + ARIA word); the pills are a
 * keyboard-navigable tablist; the sliding active underline (M1) animates only
 * `transform`/`width` and is disabled under prefers-reduced-motion (index.css).
 */
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { clsx } from 'clsx';
import { motion } from 'framer-motion';
import {
  CheckCircle,
  CircleDot,
  Code2,
  Download,
  MoreHorizontal,
  RotateCcw,
  Wand2,
} from 'lucide-react';
import { toast } from '../../../components/ui/toastStore';
import { SECTION_STATUS_META, WORKFLOW_SECTIONS, scrollMainToSection, type SectionStatus } from './sections';

export interface BuilderHeaderProps {
  activeSection: string;
  sectionState: Record<string, { status: SectionStatus; summary: string }>;
  onNavigate: (sectionId: string) => void;
  /** Execute pill gate (R-4): blocked until an outcome column is chosen. */
  executeGateReason?: string;
  requiredMet: number;
  requiredTotal: number;
  showCode: boolean;
  onToggleCode: () => void;
  onOpenWizard: () => void;
  onSaveTemplate: () => void;
  canSaveTemplate: boolean;
  onClearAll: () => void;
  /** Optional extra slot rendered before the overflow menu (tests / future). */
  extra?: ReactNode;
  /**
   * H-P1-17: the band shares a narrow pane (landscape with the Code pane open).
   * Tools drop to their own row so the section pills keep the full width.
   */
  compact?: boolean;
}

const UNDERLINE_SPRING = { type: 'spring', stiffness: 480, damping: 40 } as const;

const toolButton =
  'shell-hit inline-flex items-center gap-1.5 h-8 px-2.5 rounded-[var(--radius-md)] text-xs font-medium whitespace-nowrap border transition-colors duration-[var(--motion-base)] ease-[var(--ease-standard)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]';

export function BuilderHeader({
  activeSection,
  sectionState,
  onNavigate,
  executeGateReason,
  requiredMet,
  requiredTotal,
  showCode,
  onToggleCode,
  onOpenWizard,
  onSaveTemplate,
  canSaveTemplate,
  onClearAll,
  extra,
  compact = false,
}: BuilderHeaderProps) {
  // H-P2-10: the active underline is a framer `layoutId` element rendered inside
  // the active pill, so it travels on a spring and a retarget mid-flight continues
  // from the current position (same spring family as the Sidebar needle).
  const navRef = useRef<HTMLDivElement | null>(null);
  const pillRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  // ⋯ overflow menu (outside-click + Escape to dismiss).
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!menuOpen) return;
    const onDown = (e: PointerEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) setMenuOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenuOpen(false);
    };
    // H-P2-7: pointerdown covers touch and pen; iOS does not synthesise mousedown
    // for taps on non-clickable areas, so the menu could stay open.
    document.addEventListener('pointerdown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('pointerdown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [menuOpen]);

  const allMet = requiredMet === requiredTotal;

  // Roving-tabindex keyboard navigation across the pills (tablist semantics).
  const onPillKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, index: number) => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft' && e.key !== 'Home' && e.key !== 'End') return;
    e.preventDefault();
    const ids = WORKFLOW_SECTIONS.map((s) => s.id);
    let next = index;
    if (e.key === 'ArrowRight') next = (index + 1) % ids.length;
    if (e.key === 'ArrowLeft') next = (index - 1 + ids.length) % ids.length;
    if (e.key === 'Home') next = 0;
    if (e.key === 'End') next = ids.length - 1;
    pillRefs.current[ids[next]]?.focus();
  };

  return (
    <div
      className="sticky top-[var(--chrome-header)] z-20 -mx-[var(--pane-gutter,1rem)] border-b border-[var(--border-primary)] bg-[var(--bg-primary)]/95 px-[var(--pane-gutter,1rem)] py-1.5 backdrop-blur-sm"
      data-testid="builder-header"
    >
      {/* H-P1-17: one row in both orientations (portrait drops Code and AI into
          the overflow menu); `compact` stacks the tools under the pills. */}
      <div className={clsx('flex flex-row items-center gap-2 landscape:gap-3', compact && 'landscape:flex-col landscape:items-stretch landscape:gap-1')}>
        {/* Aggregate required-state caption. Always spelled out — portrait
            12.9 is under `xl`, so a width hide would drop the count. */}
        <span
          className="inline-flex shrink-0 items-center gap-1.5 text-[0.65rem] font-semibold uppercase tracking-wider text-[var(--text-muted)]"
          role="status"
          aria-label={`Workflow setup: ${requiredMet} of ${requiredTotal} required steps complete`}
        >
          {allMet
            ? <CheckCircle className="w-3.5 h-3.5 text-[var(--accent-text)]" aria-hidden="true" />
            : <CircleDot className="w-3.5 h-3.5" aria-hidden="true" />}
          Required <span className="tabular-nums num">{requiredMet}/{requiredTotal}</span>
        </span>

        {/* The spine. */}
        <div
          ref={navRef}
          role="tablist"
          aria-label="Section navigation"
          className="relative flex items-stretch gap-0.5 overflow-x-auto min-w-0 flex-1"
        >
          {WORKFLOW_SECTIONS.map((section, index) => {
            const gated = section.id === 'execute' && !!executeGateReason;
            const state = sectionState[section.id];
            const meta = SECTION_STATUS_META[state.status];
            const StatusIcon = meta.Icon;
            const active = activeSection === section.id;
            return (
              <button
                key={section.id}
                ref={(el) => { pillRefs.current[section.id] = el; }}
                role="tab"
                aria-selected={active}
                tabIndex={active ? 0 : -1}
                // H-P1-18: aria-disabled only, so a tap can explain itself.
                aria-disabled={gated || undefined}
                title={gated ? executeGateReason : state.summary}
                aria-label={
                  gated
                    ? `${section.label} section — ${meta.word} — ${executeGateReason}`
                    : `${section.label} section — ${meta.word} — ${state.summary}`
                }
                onKeyDown={(e) => onPillKeyDown(e, index)}
                onClick={() => {
                  if (!gated) {
                    onNavigate(section.id);
                    return;
                  }
                  // H-P1-18: touch has no title tooltip; say why and go to the fix.
                  scrollMainToSection('data');
                  toast.info(executeGateReason ?? 'Complete the required steps first');
                }}
                className={clsx(
                  'shell-hit group relative flex shrink-0 flex-col items-start justify-center gap-0 whitespace-nowrap rounded-[var(--radius-md)] px-2 py-1 text-left transition-colors duration-[var(--motion-base)] ease-[var(--ease-standard)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]',
                  active
                    ? 'text-[var(--accent-text)]'
                    : gated
                      ? 'text-[var(--text-faint)] opacity-60 cursor-not-allowed'
                      : 'text-[var(--on-surface-muted)] hover:bg-[var(--state-hover)] hover:text-[var(--on-surface)]',
                )}
              >
                <span className="flex items-center gap-1.5 text-xs font-medium leading-5">
                  <StatusIcon className={clsx('w-3.5 h-3.5 shrink-0', meta.tone)} aria-hidden="true" />
                  <span aria-hidden="true" className="hidden sm:inline">{section.icon}</span>
                  <span>{section.label}</span>
                </span>
                <span className="hidden 2xl:block num text-[0.65rem] font-normal leading-tight text-[var(--text-muted)] max-w-[9rem] truncate">
                  {state.summary}
                </span>
                {active && (
                  <motion.span
                    layoutId="builder-stepper-underline"
                    transition={UNDERLINE_SPRING}
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-x-0 bottom-0 h-0.5 rounded-[1px] bg-[var(--accent-text)]"
                  />
                )}
              </button>
            );
          })}
        </div>

        {/* Tools. */}
        <div className={clsx('flex items-center gap-1.5 shrink-0 pl-2 border-l border-[var(--border-primary)]', compact && 'landscape:justify-end landscape:border-l-0 landscape:pl-0')}>
          <button
            type="button"
            onClick={onToggleCode}
            aria-pressed={showCode}
            aria-label={showCode ? 'Hide live code preview' : 'Show live code preview'}
            className={clsx(
              toolButton,
              'ipad-portrait-hide',
              showCode
                ? 'bg-[var(--primary)] text-[var(--on-primary)] border-[var(--primary)]'
                : 'bg-[var(--bg-tertiary)] text-[var(--text-secondary)] border-[var(--border-primary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]',
            )}
          >
            <Code2 className="w-3.5 h-3.5" aria-hidden="true" />
            <span className="hidden landscape:min-[1024px]:inline">Code</span>
          </button>

          <button
            type="button"
            onClick={onOpenWizard}
            title="Setup workflow with AI wizard"
            aria-label="Setup workflow with AI wizard"
            className={clsx(
              toolButton,
              'ipad-portrait-hide',
              'border-[var(--primary)] bg-[color-mix(in_srgb,var(--primary)_12%,transparent)] text-[var(--accent-text)] hover:bg-[color-mix(in_srgb,var(--primary)_20%,transparent)]',
            )}
          >
            <Wand2 className="w-3.5 h-3.5" aria-hidden="true" />
            <span className="hidden landscape:min-[1024px]:inline">AI</span>
          </button>

          {extra}

          <div className="relative" ref={menuRef}>
            <button
              type="button"
              onClick={() => setMenuOpen((v) => !v)}
              aria-haspopup="menu"
              aria-expanded={menuOpen}
              aria-label="More workflow actions"
              className={clsx(
                toolButton,
                'px-2 bg-[var(--bg-tertiary)] text-[var(--text-secondary)] border-[var(--border-primary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]',
              )}
            >
              <MoreHorizontal className="w-4 h-4" aria-hidden="true" />
            </button>
            {menuOpen && (
              <div
                role="menu"
                className="absolute right-0 top-full mt-1 z-30 min-w-[13rem] origin-top-right rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--surface)] shadow-lg py-1"
              >
                {/* H-P1-17: portrait carries Code and AI here (the inline buttons are
                    .ipad-portrait-hide); both stay reachable in every orientation. */}
                <button
                  role="menuitem"
                  type="button"
                  onClick={() => { onToggleCode(); setMenuOpen(false); }}
                  className="ipad-portrait-show shell-hit w-full items-center gap-2 px-3 py-2 text-xs font-medium text-[var(--on-surface)] hover:bg-[var(--state-hover)]"
                >
                  <Code2 className="w-3.5 h-3.5" aria-hidden="true" />
                  {showCode ? 'Hide live code' : 'Show live code'}
                </button>
                <button
                  role="menuitem"
                  type="button"
                  onClick={() => { onOpenWizard(); setMenuOpen(false); }}
                  className="ipad-portrait-show shell-hit w-full items-center gap-2 px-3 py-2 text-xs font-medium text-[var(--on-surface)] hover:bg-[var(--state-hover)]"
                >
                  <Wand2 className="w-3.5 h-3.5" aria-hidden="true" />
                  Setup with AI
                </button>
                <button
                  role="menuitem"
                  type="button"
                  disabled={!canSaveTemplate}
                  onClick={() => { onSaveTemplate(); setMenuOpen(false); }}
                  aria-label="Save entire workflow configuration as a reusable template"
                  className="shell-hit flex w-full items-center gap-2 px-3 py-2 text-xs font-medium text-[var(--on-surface)] hover:bg-[var(--state-hover)] disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  Save workflow as template
                </button>
                <button
                  role="menuitem"
                  type="button"
                  onClick={() => { onClearAll(); setMenuOpen(false); }}
                  aria-label="Clear all workflow configuration and reset to defaults"
                  className="shell-hit flex w-full items-center gap-2 px-3 py-2 text-xs font-medium text-[var(--muted)] hover:bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] hover:text-[var(--destructive-text)]"
                >
                  <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                  Clear all
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
