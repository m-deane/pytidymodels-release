/**
 * PaletteMenu — the colour-palette picker for the CLASSIC dashboard header.
 *
 * Drives the SAME `useOrbitalTheme` store the Spatial Hub uses, so the palette is
 * one shared preference across both shells. Selecting a palette updates the store;
 * `useAppPalette` (mounted in App) applies it to <html> as `data-orbital-theme` and
 * syncs light/dark. This replaces the old binary light/dark toggle — the "Light"
 * palette IS light mode; the others are dark variants.
 *
 * A compact trigger (active swatch + name) opens a small popover menu of the
 * palettes. Accessible: the trigger is aria-haspopup="menu"/aria-expanded; the
 * menu is role="menu" with role="menuitemradio" items; Escape and an outside click
 * close it; focus returns to the trigger on close.
 */
import { useEffect, useRef, useState } from 'react';
import { clsx } from 'clsx';
import { Check, ChevronDown, Palette } from 'lucide-react';

import { useChartTheme } from '../../hooks/useChartTheme';
import { GoldHighlightToggle } from '../../preview-orbital/theme/GoldHighlightToggle';
import { ORBITAL_THEMES, type OrbitalThemeSwatch } from '../../preview-orbital/theme/types';
import { GOLD_HIGHLIGHT_THEMES, useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';
import { useThemeStore } from '../../store/themeStore';
import { THEME_PRESETS, getPreset } from '../../theme/presets';
import { selectDashboardPreset, selectOrbitalPalette } from '../../theme/selectPalette';

/** Two-tone swatch per palette, sourced from ORBITAL_THEMES's `swatch` field (the
 *  single source of truth shared with ThemeSwitcher — see types.ts). The control
 *  can't read each option's tokens live, so it shows the palette it WOULD switch to. */
function Swatch({
  swatch: s,
  size = 14,
}: {
  swatch: OrbitalThemeSwatch;
  size?: number;
}): React.JSX.Element {
  return (
    <span
      aria-hidden="true"
      className="inline-flex shrink-0 items-center justify-center rounded-full"
      style={{
        width: size,
        height: size,
        background: s.bg,
        boxShadow: `inset 0 0 0 1px ${s.ink}33`,
      }}
    >
      <span
        className="rounded-full"
        style={{ width: size * 0.55, height: size * 0.55, background: s.accent }}
      />
    </span>
  );
}

export function PaletteMenu(): React.JSX.Element {
  const theme = useOrbitalTheme((s) => s.theme);
  const presetId = useThemeStore((s) => s.presetId);
  const presetLocked = useThemeStore((s) => s.presetLocked);
  const { colors } = useChartTheme();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);

  const active = ORBITAL_THEMES.find((t) => t.id === theme) ?? ORBITAL_THEMES[0];
  // A locked preset is the theme on screen, so the control names it.
  const activeName = presetLocked ? getPreset(presetId).label : active.name;

  // Close on outside click + Escape; restore focus to the trigger on Escape.
  useEffect(() => {
    if (!open) return;
    const onPointer = (e: PointerEvent): void => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent): void => {
      if (e.key === 'Escape') {
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    // H-P1-47: pointerdown, not mousedown, so an outside tap closes on iOS.
    document.addEventListener('pointerdown', onPointer);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('pointerdown', onPointer);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  return (
    <div ref={rootRef} className="relative">
      <span hidden data-testid="chart-theme-probe" data-chart-accent={colors.accent} />
      <button
        ref={triggerRef}
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={`Colour palette: ${activeName}`}
        title="Colour palette"
        className="shell-hit inline-flex items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--surface-2)] px-2 py-1.5 text-[length:var(--text-xs)] font-medium text-[var(--on-surface-muted)] transition-colors hover:text-[var(--on-surface)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
      >
        <Palette className="h-3.5 w-3.5 sm:hidden" strokeWidth={1.75} aria-hidden="true" />
        <span className="hidden sm:inline-flex">
          <Swatch swatch={active.swatch} />
        </span>
        <span className="hidden md:inline">{activeName}</span>
        <ChevronDown className="h-3.5 w-3.5 opacity-70" strokeWidth={1.75} aria-hidden="true" />
      </button>

      {open && (
        <div
          role="menu"
          aria-label="Colour palette"
          className="popover-from-trigger absolute right-0 z-[var(--z-popover,50)] mt-1 min-w-[12rem] max-h-[70dvh] overflow-y-auto rounded-[var(--radius-lg)] border border-[var(--border)] bg-[var(--surface)] p-1 shadow-[var(--shadow-lg)]"
        >
          {ORBITAL_THEMES.map((t) => {
            const isActive = !presetLocked && t.id === theme;
            return (
              <button
                key={t.id}
                type="button"
                role="menuitemradio"
                aria-checked={isActive}
                onClick={() => {
                  selectOrbitalPalette(t.id);
                  setOpen(false);
                  triggerRef.current?.focus();
                }}
                className={clsx(
                  'shell-hit flex w-full items-center gap-2.5 rounded-[var(--radius-md)] px-2 py-1.5 text-left text-[length:var(--text-sm)] transition-colors',
                  'focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]',
                  isActive
                    ? 'bg-[var(--state-overlay)] text-[var(--on-surface)]'
                    : 'text-[var(--on-surface-muted)] hover:bg-[var(--surface-2)] hover:text-[var(--on-surface)]',
                )}
              >
                <Swatch swatch={t.swatch} size={16} />
                <span className="flex-1 truncate">{t.name}</span>
                {isActive && (
                  <Check className="h-4 w-4 text-[var(--accent-text)]" strokeWidth={2} aria-hidden="true" />
                )}
              </button>
            );
          })}
          <div role="separator" className="my-1 h-px bg-[var(--border)]" />
          <p className="px-2 py-1 text-[length:var(--text-xs)] font-medium uppercase tracking-wide text-[var(--muted)]">
            Presets
          </p>
          {THEME_PRESETS.map((preset) => {
            const isActive = presetLocked && presetId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                role="menuitemradio"
                data-testid={`theme-preset-${preset.id}`}
                aria-checked={isActive}
                onClick={() => {
                  selectDashboardPreset(preset.id);
                  setOpen(false);
                  triggerRef.current?.focus();
                }}
                className={clsx(
                  'shell-hit flex w-full items-center gap-2.5 rounded-[var(--radius-md)] px-2 py-1.5 text-left text-[length:var(--text-sm)] transition-colors',
                  'focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]',
                  isActive
                    ? 'bg-[var(--state-overlay)] text-[var(--on-surface)]'
                    : 'text-[var(--on-surface-muted)] hover:bg-[var(--surface-2)] hover:text-[var(--on-surface)]',
                )}
              >
                <span className="flex-1 truncate">{preset.label}</span>
                {isActive && (
                  <Check className="h-4 w-4 text-[var(--accent-text)]" strokeWidth={2} aria-hidden="true" />
                )}
              </button>
            );
          })}
          {/* Opt-in Ayu Owl gold-highlights overlay — only for the dark non-gold
              palettes (the toggle self-hides otherwise). */}
          {GOLD_HIGHLIGHT_THEMES.has(theme) && (
            <>
              <div role="separator" className="my-1 h-px bg-[var(--border)]" />
              <GoldHighlightToggle variant="menu" />
            </>
          )}
        </div>
      )}
    </div>
  );
}
