/**
 * GoldHighlightToggle — opt-in "Gold highlights" switch.
 *
 * Overlays Ayu Owl's gold accent on the dark non-gold palettes (Ayu Emerald /
 * Mono / Night Owl) by toggling `goldHighlights` in the shared theme store; the
 * orbital root + classic <html> then carry `data-gold-highlights` and themes.css
 * re-skins the accent + scene-highlight tokens to gold. Auto-hides for Ayu Owl
 * (already gold) and Light (gold on bright reads poorly) — i.e. it only renders
 * for the palettes in GOLD_HIGHLIGHT_THEMES.
 *
 * Two presentations: `inline` (a compact pill for the orbital header next to the
 * ThemeSwitcher) and `menu` (a full-width checkbox row for the classic PaletteMenu).
 */
import { clsx } from 'clsx';
import { Check } from 'lucide-react';

import { GOLD_HIGHLIGHT_THEMES, useOrbitalTheme } from './useOrbitalTheme';

const GOLD = '#ffcc66';
const GOLD_INK = '#1c1400';

export function GoldHighlightToggle({
  variant = 'inline',
}: {
  variant?: 'inline' | 'menu';
}): React.JSX.Element | null {
  const theme = useOrbitalTheme((s) => s.theme);
  const goldHighlights = useOrbitalTheme((s) => s.goldHighlights);
  const toggle = useOrbitalTheme((s) => s.toggleGoldHighlights);

  // Only meaningful on the dark non-gold palettes.
  if (!GOLD_HIGHLIGHT_THEMES.has(theme)) return null;

  if (variant === 'menu') {
    return (
      <button
        type="button"
        role="menuitemcheckbox"
        aria-checked={goldHighlights}
        onClick={toggle}
        className={clsx(
          'shell-hit flex w-full items-center gap-2.5 rounded-[var(--radius-md)] px-2 py-1.5 text-left text-[length:var(--text-sm)] transition-colors',
          'focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]',
          goldHighlights
            ? 'bg-[var(--state-overlay)] text-[var(--on-surface)]'
            : 'text-[var(--on-surface-muted)] hover:bg-[var(--surface-2)] hover:text-[var(--on-surface)]',
        )}
      >
        <span
          aria-hidden="true"
          className="inline-flex h-4 w-4 shrink-0 rounded-full"
          style={{
            background: GOLD,
            opacity: goldHighlights ? 1 : 0.4,
            boxShadow: 'inset 0 0 0 1px rgba(0,0,0,0.3)',
          }}
        />
        <span className="flex-1 truncate">Gold highlights</span>
        {goldHighlights && (
          <Check className="h-4 w-4 text-[var(--accent-text)]" strokeWidth={2} aria-hidden="true" />
        )}
      </button>
    );
  }

  // inline pill (orbital header)
  return (
    <button
      type="button"
      aria-pressed={goldHighlights}
      aria-label="Gold highlights"
      title="Overlay Ayu Owl gold highlights"
      onClick={toggle}
      className="shell-hit inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs font-medium leading-none transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
      style={{
        border: '1px solid var(--border)',
        background: goldHighlights ? GOLD : 'var(--surface-2)',
        color: goldHighlights ? GOLD_INK : 'var(--on-surface-muted)',
      }}
    >
      <span
        aria-hidden="true"
        className="inline-block h-2.5 w-2.5 rounded-full"
        style={{ background: goldHighlights ? GOLD_INK : GOLD }}
      />
      Gold
    </button>
  );
}
