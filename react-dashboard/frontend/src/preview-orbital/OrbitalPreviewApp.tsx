/**
 * OrbitalPreviewApp — the /orbital-app entry. FINALISED to the "Spatial Hub" design
 * (the chosen canonical Orbital dashboard style): a home/overview launchpad you
 * launch from and return to, hosting the real feature tabs as focused dives, with
 * the shared theme system + global ⌘K command palette + workflow pipeline + results.
 *
 * (Mission Control / Ambient + Chrome were the other two explored variations — retired
 * 2026-06-20 when Spatial Hub was chosen; recoverable in git history.)
 *
 * PRIMARY experience: as of the Spatial-Hub promotion this is the default shell for
 * `/` (and the `/orbital-app` alias). The classic dashboard is opt-in via its own
 * routes (`/classic`, `/workflow/*`, `/dashboard/*`, `/exploration`) — reachable from
 * the "Classic" link below.
 */
import { Suspense, lazy, useEffect, useState } from 'react';

import { PaletteMenu } from '../components/layout/PaletteMenu';
import { CommandPalette } from './command/CommandPalette';
import { useOrbitalTheme } from './theme/useOrbitalTheme';
import { locationToPath } from '../navigation/routes';
import { useNavigationStore } from '../store/navigationStore';
import { useAppPalette } from '../hooks/useAppPalette';
import { Modal } from '../components/ui/Modal';
import { useResultsStore } from '../store/resultsStore';
import { useWorkflowStore } from '../store/workflowStore';
import './theme/themes.css';

const BAR_H = 46;

const SpatialHub = lazy(() => import('./variations/hub'));

function ShellFallback() {
  return (
    <div
      role="status"
      aria-busy="true"
      className="flex h-full w-full items-center justify-center"
      style={{ background: 'var(--background)' }}
    >
      <div className="flex flex-col items-center gap-3">
        <span
          className="h-7 w-7 animate-spin rounded-full border-2 border-transparent"
          style={{ borderTopColor: 'var(--accent-text)', borderRightColor: 'var(--accent-text)' }}
        />
        <span className="text-sm" style={{ color: 'var(--muted)' }}>
          Loading Spatial Hub…
        </span>
      </div>
    </div>
  );
}

export default function OrbitalPreviewApp(): React.JSX.Element {
  // H-P1-46: leaving for Classic is a full-page load, so the live run's progress
  // is not carried over. Confirm first while a run is in flight (imported
  // results and the running job id are persisted by the stores).
  const runInProgress = useWorkflowStore((s) => s.executionStatus.status === 'running');
  // Classic hydrates saved runs in App.tsx; the hub shell never did, so tabs
  // that wait on `hydrated` (Comparison) sat on their skeleton forever.
  const hydrateFromHistory = useResultsStore((s) => s.hydrateFromHistory);
  useEffect(() => {
    void hydrateFromHistory();
  }, [hydrateFromHistory]);
  const [confirmLeave, setConfirmLeave] = useState(false);
  const [paletteSlot, setPaletteSlot] = useState<HTMLElement | null>(null);
  const theme = useOrbitalTheme((s) => s.theme);
  const goldHighlights = useOrbitalTheme((s) => s.goldHighlights);
  const mainSection = useNavigationStore((s) => s.mainSection);
  const workflowTab = useNavigationStore((s) => s.workflowTab);
  const dashboardTab = useNavigationStore((s) => s.dashboardTab);
  // "Classic" link keeps the current section (e.g. /feature-selection).
  const classicHref = locationToPath({ mainSection, workflowTab, dashboardTab });

  // Also stamp <html> on every palette switch (not just this component's own
  // root div): plotlyTheme.ts's getPlotlyThemeTokens() and any other code
  // reading document.documentElement directly would otherwise be stuck on
  // whatever palette main.tsx's one-time pre-paint anti-flash wrote, forever
  // -- charts inside the Hub (the default shell) never re-themed on switch.
  // Safe to mount alongside the div-level attribute below: main.tsx renders
  // exactly one of App/OrbitalPreviewApp per page load, so this never
  // double-writes against the classic app's own useAppPalette() call.
  useAppPalette();

  return (
    <div
      data-orbital-theme={theme}
      data-gold-highlights={goldHighlights ? '' : undefined}
      style={{
        // H-P1-3: a fixed dvh app shell. minHeight let the page grow and scroll
        // past the viewport; the hint now lives inside the header row.
        height: '100dvh',
        overflow: 'hidden',
        background: 'var(--background)',
        color: 'var(--on-surface)',
      }}
    >
      {/* Global ⌘K command palette. */}
      <CommandPalette hintSlot={paletteSlot} />
      <header
        data-testid="hub-top-bar"
        className="flex items-center gap-2 px-4 sm:gap-4"
        style={{
          height: BAR_H,
          borderBottom: '1px solid var(--border)',
          background: 'color-mix(in srgb, var(--surface) 72%, transparent)',
          backdropFilter: 'blur(8px)',
          position: 'sticky',
          top: 0,
          // Sticky-chrome tier, under modals and drawers: at 60 it drew over
          // the top of a modal (the getting-started guide's close button).
          zIndex: 'var(--z-sticky)',
        }}
      >
        {/* The title gives way first, so the controls and the way back to the
            classic shell stay on screen at phone width. */}
        <span
          className="min-w-0 select-none truncate text-xs font-semibold uppercase tracking-[0.06em]"
          style={{ color: 'var(--muted)', fontFamily: 'var(--font-sans, system-ui, sans-serif)' }}
        >
          Tidymodels Studio <span style={{ color: 'var(--accent-text)' }}>· Spatial Hub</span>
        </span>

        <span className="ml-auto flex shrink-0 items-center gap-3">
          <span ref={setPaletteSlot} className="inline-flex" />
          {/* One theme control, the same menu the classic header has: palettes,
              presets and the gold highlights option. */}
          <PaletteMenu />
          <a
            href={classicHref}
            onClick={(e) => {
              if (runInProgress) {
                e.preventDefault();
                setConfirmLeave(true);
              }
            }}
            data-testid="hub-classic-link"
            className="shell-hit inline-flex shrink-0 items-center whitespace-nowrap text-xs font-medium transition-colors"
            style={{ color: 'var(--on-surface-muted)' }}
          >
            ← Classic
          </a>
        </span>
      </header>

      <Modal
        isOpen={confirmLeave}
        onClose={() => setConfirmLeave(false)}
        title="Leave the Spatial Hub?"
        size="sm"
        footer={
          <>
            <button
              type="button"
              className="shell-hit rounded-md px-4 py-2 text-sm font-medium"
              style={{ border: '1px solid var(--border)', color: 'var(--on-surface)' }}
              onClick={() => setConfirmLeave(false)}
            >
              Stay here
            </button>
            <a
              href={classicHref}
              className="shell-hit inline-flex items-center rounded-md px-4 py-2 text-sm font-medium"
              style={{ background: 'var(--primary)', color: 'var(--on-primary)' }}
            >
              Open Classic anyway
            </a>
          </>
        }
      >
        <p className="text-sm" style={{ color: 'var(--on-surface-muted)' }}>
          A workflow run is still in progress. Classic loads as a new page, so the live progress
          display restarts there.
        </p>
      </Modal>

      <main style={{ height: `calc(100dvh - ${BAR_H}px)`, overflow: 'hidden' }}>
        <Suspense fallback={<ShellFallback />}>
          <SpatialHub />
        </Suspense>
      </main>
    </div>
  );
}
