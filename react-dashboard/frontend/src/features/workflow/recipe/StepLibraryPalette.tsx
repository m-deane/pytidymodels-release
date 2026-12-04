/**
 * StepLibraryPalette — the Step Library as a docked panel of the Recipe Studio.
 *
 * Opened from the toolbar's "+ Add step" button (or the Recipe section's
 * headline buttons), it renders the <Library> in a panel that is part of the
 * studio's layout, never an overlay:
 *
 *   - docked:  the studio is wide enough, so the panel is a column beside the
 *     pipeline (the studio makes that column stick under the builder header).
 *     It is no taller than the space between that header and the run bar, so
 *     the pipeline, the step just added and the Start button all stay in view.
 *     While a step's settings are open the studio shows them in this same
 *     column and passes `hidden`: the library stays mounted (search text and
 *     recommendations are kept) but out of sight until the settings close.
 *   - stacked: on a narrow studio the panel sits above the pipeline with a
 *     bounded height (60% of the visible area, a little more on a short
 *     screen), so the pipeline starts within reach below it.
 *
 * It has no z-index (it can never paint over the run bar) and it does NOT
 * close on an outside click: a press on a pipeline control while the library
 * is open acts on that control. It closes with ✕, Escape, or the "Add step"
 * toggle, and STAYS OPEN after an insert so several steps can be added in a
 * row (an inline live status confirms each insert).
 *
 * DEPENDENCY DIRECTION: leaf-ish — reads ./Library and the builder's scroll
 * helpers. Must NEVER import from UnifiedWorkflowBuilder.tsx.
 */
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type RefObject,
} from 'react';
import { X } from 'lucide-react';

import { getStepDefinition } from '../../../data/recipeSteps';
import { Library } from './Library';
import type { InsertStepOverrides } from './types';
import { useStepLibraryBounds } from './useStepLibraryBounds';

export interface StepLibraryPaletteProps {
  open: boolean;
  /** Close the palette (Escape, the ✕ button). */
  onClose: () => void;
  /**
   * Insert a step into the active recipe. `overrides` carries the suggested
   * params/columns of a recommended step. The palette stays open afterwards.
   */
  onInsert: (stepType: string, overrides?: InsertStepOverrides) => void;
  /** The toolbar trigger; focus returns there on close. */
  triggerRef: RefObject<HTMLButtonElement | null>;
  /** Forwarded to the Library: open the Recommend panel and request steps. */
  recommendRequest?: number;
  /** True when the panel is a column beside the pipeline. */
  docked?: boolean;
  /**
   * Keep the panel mounted but out of sight (its column is showing a step's
   * settings). Escape does not close a hidden library.
   */
  hidden?: boolean;
  /** Element id (the trigger's `aria-controls` target). */
  id?: string;
}

/**
 * Height of everything in the panel except the step list (status row, card
 * header, search, catalogue, recommend, recents, chips). Used until the real
 * value has been measured, and where nothing can be measured.
 */
const LIBRARY_CHROME_PX = 300;
/** The step list never shrinks below this (about three rows). */
const MIN_LIST_PX = 176;
/** A stacked library takes this share of the visible area ... */
const STACKED_SHARE = 0.6;
/** ... or, on a short screen, whatever gives its step list this much room. */
const STACKED_LIST_PX = 260;
/** The panel is never bounded below this. */
const MIN_PANEL_PX = 320;
/**
 * Most of the measured chrome that counts towards that short-screen rule. An
 * open Recommend panel adds hundreds of pixels to the chrome; it must scroll
 * inside the bound, not push the bound out.
 */
const STACKED_CHROME_CAP_PX = 400;

export function StepLibraryPalette({
  open,
  onClose,
  onInsert,
  triggerRef,
  recommendRequest,
  docked = false,
  hidden = false,
  id,
}: StepLibraryPaletteProps): React.JSX.Element | null {
  const dialogRef = useRef<HTMLDivElement>(null);
  const [lastAdded, setLastAdded] = useState<string | null>(null);
  // Keep the panel's height inside the space between the builder header and
  // the run bar.
  const bounds = useStepLibraryBounds(open);

  // The step list gets whatever height is left after the rest of the panel.
  // That rest changes (a "Recent" row appears, the Recommend panel opens), so
  // it is measured: content height minus the list's own height. The list is
  // the one part that gives way, so the panel stays inside its bound without a
  // second scroller around it.
  const bodyRef = useRef<HTMLDivElement>(null);
  const headRef = useRef<HTMLDivElement>(null);
  const [chromePx, setChromePx] = useState(LIBRARY_CHROME_PX);
  useEffect(() => {
    if (!open || hidden) return;
    const body = bodyRef.current;
    if (!body || typeof ResizeObserver === 'undefined') return;
    const measure = (): void => {
      const list = body.querySelector<HTMLElement>('[data-testid="library-step-list"]');
      const content = body.firstElementChild;
      if (!list || !(content instanceof HTMLElement) || content.offsetHeight === 0) return;
      const bodyStyle = getComputedStyle(body);
      const padding = Number.parseFloat(bodyStyle.paddingTop) + Number.parseFloat(bodyStyle.paddingBottom);
      const next = Math.ceil(
        (headRef.current?.offsetHeight ?? 0) + content.offsetHeight + (Number.isFinite(padding) ? padding : 0) - list.offsetHeight,
      );
      setChromePx((prev) => (Math.abs(prev - next) > 1 ? next : prev));
    };
    measure();
    const observer = new ResizeObserver(measure);
    if (body.firstElementChild) observer.observe(body.firstElementChild);
    return () => observer.disconnect();
  }, [open, hidden]);

  // Focus the Library's search box on open; return focus to the trigger on close.
  useEffect(() => {
    if (!open) return;
    const input = dialogRef.current?.querySelector<HTMLInputElement>(
      'input[aria-label="Search preprocessing steps"]',
    );
    input?.focus();
    const trigger = triggerRef.current;
    return () => {
      trigger?.focus();
    };
  }, [open, triggerRef]);

  // Dismissal: Escape only (plus the ✕ button and the toolbar toggle). Escape
  // in the search box FIRST clears a non-empty query (the Library's own
  // handler) — only an empty search box lets Escape close the palette, so a
  // typed query is never lost to an accidental close.
  useEffect(() => {
    if (!open || hidden) return;
    const onKeyDown = (e: KeyboardEvent): void => {
      if (e.key !== 'Escape') return;
      const target = e.target as HTMLElement | null;
      if (
        target instanceof HTMLInputElement &&
        target.getAttribute('aria-label') === 'Search preprocessing steps' &&
        target.value !== ''
      ) {
        return;
      }
      onClose();
    };
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [open, hidden, onClose]);

  const handleInsert = useCallback(
    (stepType: string, overrides?: InsertStepOverrides) => {
      onInsert(stepType, overrides);
      setLastAdded(getStepDefinition(stepType)?.name ?? stepType);
    },
    [onInsert],
  );

  if (!open) return null;

  // Docked: as tall as the gap between header and run bar. Stacked: a share
  // of the visible area (more on a short screen, so the step list keeps a few
  // rows), never more than that gap, so the pipeline below stays within
  // reach. The bound is firm: when the parts above the list alone outgrow it,
  // the body scrolls. Without a measurable scroller the Library keeps its own
  // default height.
  let maxHeight: number | undefined;
  if (bounds) {
    const wanted = docked
      ? bounds.available
      : Math.min(
          bounds.available,
          Math.max(
            Math.round(bounds.viewport * STACKED_SHARE),
            Math.min(chromePx, STACKED_CHROME_CAP_PX) + STACKED_LIST_PX,
          ),
        );
    maxHeight = Math.max(MIN_PANEL_PX, wanted);
  }
  const style: CSSProperties & Record<'--step-library-list-max-h', string | undefined> = {
    maxHeight,
    // Borders of the panel (2px) are not part of the measured content.
    '--step-library-list-max-h':
      maxHeight != null ? `${Math.max(MIN_LIST_PX, maxHeight - chromePx - 2)}px` : undefined,
  };

  return (
    <div
      ref={dialogRef}
      id={id}
      role="dialog"
      aria-modal="false"
      aria-label="Step library"
      data-testid="step-library-palette"
      data-layout={docked ? 'docked' : 'stacked'}
      hidden={hidden}
      style={style}
      // `contain: inline-size`: the panel takes its width from the studio and
      // never pushes it wider. Without it the library's widest unwrappable
      // row (the category chip strip) sets the studio's minimum width, which
      // on a phone is several times the screen.
      className={`min-w-0 flex-col rounded-lg border border-[var(--border-secondary)] bg-[var(--bg-primary)] shadow-sm [contain:inline-size] ${
        hidden ? 'hidden' : 'flex'
      }`}
    >
      <div
        ref={headRef}
        className="flex shrink-0 items-center gap-2 border-b border-[var(--border-secondary)] px-3 py-1.5"
      >
        {/* Inline confirmation of the last insert — the palette stays open. */}
        <p
          data-testid="step-library-palette-status"
          role="status"
          aria-live="polite"
          className="num min-w-0 flex-1 truncate text-xs text-[var(--text-muted)]"
        >
          {lastAdded ? `Added ${lastAdded} to the pipeline.` : 'Click a step to add it to the pipeline.'}
        </p>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close step library"
          className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>
      {/* The step list is the Library's own scroller (scroll-spy + sticky
          category headers are bound to it) and takes the height left over by
          the parts above it. This body scrolls only as a last resort, when
          those parts alone outgrow the panel (a long Recommend list on a short
          screen). */}
      <div ref={bodyRef} className="min-h-0 flex-1 overflow-y-auto p-1">
        <Library onInsert={handleInsert} recommendRequest={recommendRequest} compact={docked} />
      </div>
    </div>
  );
}
