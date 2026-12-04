/**
 * TieredSection — the shell of one builder section.
 *
 * A section renders a permanently-visible header (icon + title + badge) and a
 * <PanelTier> body: the `decision` sentence, the `headline` controls, an
 * optional `always` block, and a "Customise →" button that opens the full
 * panel (`controls`), with any `advanced` slot behind its own button.
 *
 * The `headline` row carries the 1–3 controls that matter for the decision so
 * a user can act without opening the panel; it collapses away once the full
 * controls are in view. `revealRequest` lets a headline button open the
 * controls.
 */
import type { ReactNode } from 'react';
import { PanelTier } from '../../../components/ui/PanelTier';

export interface TieredSectionProps {
  title: string;
  icon: ReactNode;
  badge?: ReactNode;
  /** Decision summary (a plain line). */
  decision: ReactNode;
  /** Headline controls (shown only while `controls` is closed). */
  headline?: ReactNode;
  /** Block shown under the headline whatever is open (never collapsed). */
  always?: ReactNode;
  /** Decision controls (the working panel). */
  controls: ReactNode;
  /** Optional advanced slot. */
  advanced?: ReactNode;
  /** Bump to open the controls (see PanelTier.revealRequest). */
  revealRequest?: number;
  /** Override the label of the button that opens the controls (defaults to "Customise →"). */
  controlsHatchLabel?: string;
  /** Override the label of the button that opens the advanced slot. */
  advancedHatchLabel?: string;
  /** Optional right-aligned header actions (rendered after the badge). */
  headerActions?: ReactNode;
  /** Test hook on the outer wrapper. */
  'data-testid'?: string;
}

export function TieredSection({
  title,
  icon,
  badge,
  decision,
  headline,
  always,
  controls,
  advanced,
  revealRequest,
  controlsHatchLabel,
  advancedHatchLabel,
  headerActions,
  'data-testid': dataTestId,
}: TieredSectionProps) {
  return (
    <section
      aria-label={title}
      data-testid={dataTestId}
      // `overflow-clip`, not `overflow-hidden`: both clip the rounded corners,
      // but `hidden` makes the section a scroll container, and a sticky panel
      // inside it (the Recipe Studio's side column) would then stick to the
      // section — which never scrolls — instead of the builder's scroller.
      className="border border-[var(--border-primary)] rounded-lg overflow-clip bg-[var(--bg-primary)]"
    >
      <div className="w-full flex items-center gap-2.5 px-4 py-2.5 bg-[var(--bg-secondary)] border-b border-[var(--border-primary)]">
        <span className="text-[var(--text-muted)] shrink-0" aria-hidden="true">{icon}</span>
        <h3 className="section-title text-sm font-medium text-[var(--text-primary)] truncate">{title}</h3>
        <span className="ml-auto flex items-center gap-2 shrink-0">
          {badge}
          {headerActions}
        </span>
      </div>
      <div className="p-4">
        <PanelTier
          decision={decision}
          headline={headline}
          cost={always}
          controls={controls}
          advanced={advanced}
          revealRequest={revealRequest}
          controlsHatchLabel={controlsHatchLabel ?? 'Customise →'}
          advancedHatchLabel={advancedHatchLabel}
        />
      </div>
    </section>
  );
}
