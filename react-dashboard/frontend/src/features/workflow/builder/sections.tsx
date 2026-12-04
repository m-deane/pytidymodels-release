import {
  Database,
  ChefHat,
  Cpu,
  Play,
  Layers,
  CheckCircle,
  Circle,
  Sliders,
  Lock,
  CircleDot,
  } from 'lucide-react';
import { useToastStore } from '../../../components/ui/toastStore';

// ============================================
// Sticky Section Navigation
// ============================================

export interface SectionNavItem {
  id: string;
  label: string;
  icon: React.ReactNode;
}

export const WORKFLOW_SECTIONS: SectionNavItem[] = [
  { id: 'data', label: 'Data', icon: <Database className="w-4 h-4" /> },
  { id: 'recipe', label: 'Recipe', icon: <ChefHat className="w-4 h-4" /> },
  { id: 'model', label: 'Model', icon: <Cpu className="w-4 h-4" /> },
  { id: 'split', label: 'Split', icon: <Layers className="w-4 h-4" /> },
  { id: 'tuning', label: 'Tuning', icon: <Sliders className="w-4 h-4" /> },
  { id: 'execute', label: 'Execute', icon: <Play className="w-4 h-4" /> },
];

// ST-SPINE: the stepper is a completeness-carrying SPINE. Each section pill
// reports one of four states, conveyed by a NON-colour-only glyph (never colour
// alone) plus an ARIA word, so the wayfinding band doubles as the single home of
// "what is done / what is blocking" — folding in the old separate "Required N/3"
// rail. The four states map to institutional checklist semantics:
//   empty    ○  — nothing configured here yet (no harm, just untouched)
//   partial  ◐  — touched but a required input is still missing
//   complete ✓  — every required input for this stop is satisfied
//   blocked  🔒 — gated: an upstream required input must be set first
export type SectionStatus = 'empty' | 'partial' | 'complete' | 'blocked';

// ST-SPINE: glyph + ARIA word for each status. The glyph is the redundant,
// colour-independent signal (status is NOT conveyed by colour alone — T-a11y);
// `word` is read by screen readers and folded into each pill's aria-label.
export const SECTION_STATUS_META: Record<
  SectionStatus,
  { Icon: typeof Circle; word: string; tone: string }
> = {
  // CircleDot reads as a half/partial mark (◐) at small sizes — a filled centre
  // in an open ring — and is visually distinct from both the open Circle and the
  // checked CheckCircle without relying on hue.
  empty: { Icon: Circle, word: 'not started', tone: 'text-[var(--text-faint)]' },
  partial: { Icon: CircleDot, word: 'in progress', tone: 'text-[var(--on-surface-muted)]' },
  complete: { Icon: CheckCircle, word: 'complete', tone: 'text-[var(--accent-text)]' },
  blocked: { Icon: Lock, word: 'blocked', tone: 'text-[var(--text-faint)]' },
};

// F-01 / H-P0-6: the builder's scroll root is whichever shell hosts it. Classic
// marks <main id="main-content"> and the Spatial Hub marks SectionSurface's
// `.body` with `data-scroll-root`. Both scroll-spy and scroll-to must target it
// or the stepper is functionally dead. Centralised here so the active-section
// observer and the click handler agree on one scroller.
export function getMainScroller(): HTMLElement | null {
  const section = document.getElementById('section-data');
  const owning = section?.closest<HTMLElement>('[data-scroll-root]');
  return (
    owning ??
    document.querySelector<HTMLElement>('[data-scroll-root]') ??
    document.getElementById('main-content')
  );
}

// The chrome the builder band must clear. Classic: the floating 52px header.
// The hub scopes `--chrome-header: 0px` on its scrollport, so read the token
// from the scroller itself (it inherits) instead of from <html>.
export function builderChromeOffset(): number {
  const host = getMainScroller() ?? document.documentElement;
  const chrome = Number.parseFloat(getComputedStyle(host).getPropertyValue('--chrome-header'));
  return Number.isFinite(chrome) ? chrome : 52;
}

// Floating shell header (`--chrome-header`) plus the sticky builder band.
// Click jumps and the default helper share this one offset so a section
// lands below both, including when the band wraps to two rows.
// A sticky band sticks inside the scroller's padding box, so the scroller's
// own padding-top is part of the offset too. Classic's <main> has none; the
// hub's SectionSurface body has 20px, which used to leave the target section's
// heading 20px under the band.
export function builderScrollOffset(): number {
  const band = document.querySelector('[data-testid="builder-header"]');
  const bandPx = band instanceof HTMLElement ? band.getBoundingClientRect().height : 0;
  const scroller = getMainScroller();
  const padTop = scroller ? Number.parseFloat(getComputedStyle(scroller).paddingTop) : 0;
  return builderChromeOffset() + (Number.isFinite(padTop) ? padTop : 0) + bandPx;
}

// H-P1-23 / H-P1-36: a destructive single tap stays one tap and gains Undo.
// The toast carries the action; the caller supplies the restore.
export function toastWithUndo(title: string, onUndo: () => void) {
  useToastStore.getState().addToast({
    type: 'info',
    title,
    action: { label: 'Undo', onClick: onUndo },
  });
}

// H-P2-9: smooth scrolling is an animation; reduced motion jumps instead.
export function prefersReducedMotion(): boolean {
  return typeof window !== 'undefined' && typeof window.matchMedia === 'function'
    ? window.matchMedia('(prefers-reduced-motion: reduce)').matches
    : false;
}

// F-01: scroll the builder's scroller so the section header sits just below
// the sticky stepper and the floating shell header. Reads positions via
// getBoundingClientRect (offsetTop is relative to the offset parent, which is
// unreliable here) so it stays correct regardless of how the collapsible
// sections expand/collapse above the target.
export function scrollMainToSection(sectionId: string, headerOffset?: number) {
  const scroller = getMainScroller();
  const element = document.getElementById(`section-${sectionId}`);
  if (!scroller || !element) return;
  const offset = headerOffset ?? builderScrollOffset();
  const elementTop = element.getBoundingClientRect().top;
  const scrollerTop = scroller.getBoundingClientRect().top;
  const offsetPosition = scroller.scrollTop + (elementTop - scrollerTop) - offset;
  scroller.scrollTo({ top: offsetPosition, behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
}

// ============================================
// Template Selector Component
// ============================================

