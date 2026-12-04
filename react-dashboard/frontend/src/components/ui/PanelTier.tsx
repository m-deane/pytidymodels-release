/**
 * PanelTier — the shell every builder panel shares.
 *
 * A panel always shows its decision summary and, while the full controls are
 * closed, a headline row of the few controls that matter most. Two local
 * disclosure buttons open the rest in place:
 *
 *   "Customise settings"  → the decision controls
 *   "Advanced settings"   → the full / advanced parameters (offered once the
 *                           controls are open, or straight away when the panel
 *                           has no controls tier)
 *
 * Both start closed. There is one layout for every user; nothing outside the
 * panel decides how much of it is shown.
 *
 * Tokens only — no raw Tailwind hues. Reduced-motion-safe reveal
 * (grid-template-rows 0fr→1fr; the global prefers-reduced-motion block in
 * index.css collapses the transition to ~0).
 */

import { useState, type ReactNode, type CSSProperties } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';

export interface PanelTierProps {
  /** The decision summary (always shown). */
  decision: ReactNode;
  /** The decision controls. Shown once the "Customise" button is pressed. */
  controls?: ReactNode;
  /** Full / advanced parameters. Shown once the "Advanced" button is pressed. */
  advanced?: ReactNode;
  /**
   * HEADLINE row: the 1–3 controls that matter most for this decision (a
   * slider, a switch, a chip row). Rendered directly under the decision
   * sentence ONLY while the controls are closed. Once the full panel is in
   * view the headline would duplicate it, so it collapses away.
   */
  headline?: ReactNode;
  /**
   * Programmatic open request: each time this number changes to a new value
   * the controls open, exactly as if the user had pressed "Customise". Lets a
   * headline button ("+ Add step") open the panel. It only ever opens, never
   * closes.
   */
  revealRequest?: number;
  /**
   * Optional always-visible strip (e.g. a cost ledger) rendered between the
   * decision summary and the disclosed blocks, whatever is open.
   */
  cost?: ReactNode;
  /** Override the label of the button that opens the controls. */
  controlsHatchLabel?: string;
  /** Override the label of the button that opens the advanced block. */
  advancedHatchLabel?: string;
  /** Optional className on the outer wrapper. */
  className?: string;
  /** Test hook. */
  'data-testid'?: string;
}

const DEFAULT_CONTROLS_HATCH = 'Customise settings';
const DEFAULT_ADVANCED_HATCH = 'Advanced settings';

/**
 * A reduced-motion-safe inline reveal: an outer grid whose single row animates
 * 0fr → 1fr, with an inner `min-h-0 overflow-hidden` track so the children can
 * collapse to zero height without clipping when open. The global
 * prefers-reduced-motion block in index.css collapses the transition to ~0.
 *
 * When closed, the inner track is marked `inert` (React 19 native) so its
 * focusable controls are removed from the tab order and the accessibility tree
 * — avoiding a focusable-inside-aria-hidden violation while keeping children
 * mounted for the height animation.
 */
function Reveal({ open, children }: { open: boolean; children: ReactNode }) {
  const style: CSSProperties = {
    display: 'grid',
    gridTemplateRows: open ? '1fr' : '0fr',
    transitionProperty: 'grid-template-rows',
    transitionDuration: 'var(--motion-base)',
    transitionTimingFunction: 'var(--ease-standard)',
  };
  return (
    <div style={style}>
      {/* `inert` + `aria-hidden` when closed; both omitted when open. */}
      <div
        className="min-h-0 min-w-0 overflow-clip"
        {...(open ? {} : { inert: true, 'aria-hidden': true })}
      >
        {children}
      </div>
    </div>
  );
}

function HatchButton({
  label,
  expanded,
  onClick,
}: {
  label: string;
  expanded: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-expanded={expanded}
      className="shell-hit inline-flex items-center gap-1.5 rounded-[var(--radius-md)] border border-[color-mix(in_srgb,var(--accent-text)_38%,transparent)] bg-[var(--state-overlay)] px-2.5 py-1.5 text-xs font-semibold text-[var(--accent-text)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] hover:bg-[var(--state-overlay-strong)] hover:border-[var(--accent-text)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
    >
      {expanded
        ? <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
        : <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />}
      {label}
    </button>
  );
}

/**
 * Renders the decision summary, the controls and advanced blocks behind their
 * local disclosure buttons, and those buttons.
 */
export function PanelTier({
  decision,
  controls,
  advanced,
  cost,
  headline,
  revealRequest,
  controlsHatchLabel,
  advancedHatchLabel,
  className,
  'data-testid': dataTestId,
}: PanelTierProps) {
  // Local disclosure state; both blocks start closed.
  const [localControls, setLocalControls] = useState(false);
  const [localAdvanced, setLocalAdvanced] = useState(false);

  // Derive-during-render (no effect, no extra commit): a NEW revealRequest
  // value opens the controls. The previous value is tracked in
  // state so a re-render with the same request is a no-op.
  const [seenRequest, setSeenRequest] = useState<number | undefined>(0);
  if (revealRequest !== seenRequest) {
    setSeenRequest(revealRequest);
    if (revealRequest != null && revealRequest > 0 && !localControls) setLocalControls(true);
  }

  const hasControls = controls != null;
  const hasAdvanced = advanced != null;

  const controlsVisible = localControls && hasControls;
  // The advanced button is offered once the controls are open, or straight
  // away when the panel has no controls tier. Closing the controls hides the
  // advanced block with them, so nothing is shown without its button.
  const showControlsHatch = hasControls;
  const showAdvancedHatch = hasAdvanced && (controlsVisible || !hasControls);
  const advancedVisible = localAdvanced && showAdvancedHatch;

  const advancedLabel = advancedHatchLabel ?? DEFAULT_ADVANCED_HATCH;

  return (
    // No `space-y-*` here: the closed Reveal tracks are zero-height but would
    // still collect sibling margins (ghost gaps under the headline row), so each
    // block carries its own top margin instead.
    <div className={className} data-testid={dataTestId}>
      {/* Decision summary (always mounted). */}
      <div data-paneltier-decision>{decision}</div>

      {/* Headline row — only while the full controls are out of view. */}
      {headline != null && !controlsVisible && (
        <div data-paneltier-headline className="mt-2.5">{headline}</div>
      )}

      {/* Optional always-on strip (e.g. cost ledger). */}
      {cost != null && <div data-paneltier-cost className="mt-3">{cost}</div>}

      {/* Decision controls. */}
      {hasControls && (
        <Reveal open={controlsVisible}>
          <div data-paneltier-controls className="pt-4">{controls}</div>
        </Reveal>
      )}

      {/* Full / advanced parameters. */}
      {hasAdvanced && (
        <Reveal open={advancedVisible}>
          <div data-paneltier-advanced className="pt-4">{advanced}</div>
        </Reveal>
      )}

      {/* Local disclosure buttons. */}
      {(showControlsHatch || showAdvancedHatch) && (
        <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1">
          {showControlsHatch && (
            <HatchButton
              label={controlsHatchLabel ?? DEFAULT_CONTROLS_HATCH}
              expanded={localControls}
              onClick={() => setLocalControls((v) => !v)}
            />
          )}
          {showAdvancedHatch && (
            <HatchButton
              label={advancedLabel}
              expanded={localAdvanced}
              onClick={() => setLocalAdvanced((v) => !v)}
            />
          )}
        </div>
      )}
    </div>
  );
}

PanelTier.displayName = 'PanelTier';
