/**
 * Design-system token contract (UI redesign Phase 1a — keystone).
 *
 * Locks in the canonical token roles + the binding accessibility rules from the
 * redesign roadmap (§2 / §6) so they cannot silently regress:
 *  - canonical colour roles exist for BOTH themes (incl. --on-primary slate-900,
 *    --accent-text, --ring, --header-bg emerald-700, --muted dark #b8c5d6,
 *    --text-faint, re-hued --success, --series-1..8)
 *  - legacy bg / text / border / accent names ALIAS the new roles (migration safety)
 *  - the z-index / spacing / radius / type / motion / icon scales are tokenised
 *  - NEVER white/light text on an emerald-500 fill (the 2.54:1 active-tab/
 *    primary-button fail must be gone)
 *  - the Toast container sits at --z-toast (above the modal layer)
 */

import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { Button } from '../ui/Button';
import { TabNav } from '../layout/TabNav';
import { ToastContainer } from '../ui/Toast';

const here = dirname(fileURLToPath(import.meta.url));
const indexCss = readFileSync(resolve(here, '../../index.css'), 'utf8');

/** Extract the body of the first `:root { ... }` block (dark theme defaults). */
function rootBlock(css: string): string {
  const start = css.indexOf(':root {');
  expect(start).toBeGreaterThan(-1);
  let depth = 0;
  for (let i = css.indexOf('{', start); i < css.length; i++) {
    if (css[i] === '{') depth++;
    else if (css[i] === '}') {
      depth--;
      if (depth === 0) return css.slice(start, i + 1);
    }
  }
  return '';
}

/** Extract the `[data-theme='light'] { ... }` block. */
function lightBlock(css: string): string {
  const start = css.indexOf("[data-theme='light'] {");
  expect(start).toBeGreaterThan(-1);
  let depth = 0;
  for (let i = css.indexOf('{', start); i < css.length; i++) {
    if (css[i] === '{') depth++;
    else if (css[i] === '}') {
      depth--;
      if (depth === 0) return css.slice(start, i + 1);
    }
  }
  return '';
}

function channel(c: number): number {
  const s = c / 255;
  return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
}

function contrast(hexA: string, hexB: string): number {
  const lum = (hex: string) => {
    const n = parseInt(hex.slice(1), 16);
    const r = channel((n >> 16) & 255);
    const g = channel((n >> 8) & 255);
    const b = channel(n & 255);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const a = lum(hexA);
  const b = lum(hexB);
  const [hi, lo] = a > b ? [a, b] : [b, a];
  return (hi + 0.05) / (lo + 0.05);
}

const dark = rootBlock(indexCss);
const light = lightBlock(indexCss);

describe('Phase 1a — canonical colour roles (both themes)', () => {
  it('declares the core surface + text roles in dark and light', () => {
    for (const block of [dark, light]) {
      for (const role of [
        '--background',
        '--surface',
        '--surface-2',
        '--on-surface',
        '--on-surface-muted',
        '--muted',
        '--text-faint',
        '--border',
        '--border-strong',
        '--primary',
        '--on-primary',
        '--primary-hover',
        '--accent-text',
        '--ring',
        '--ring-on-accent',
        '--header-bg',
        '--destructive',
        '--success',
        '--warning',
        '--info',
      ]) {
        expect(block).toContain(`${role}:`);
      }
    }
  });

  it('sets --on-primary to slate-900 (#0f172a) — slate-900 on emerald-500 = 7.04:1', () => {
    expect(dark).toMatch(/--on-primary:\s*#0f172a/i);
    expect(light).toMatch(/--on-primary:\s*#0f172a/i);
  });

  it('darkens --header-bg to emerald-700 (#047857) — white on it reaches AA (5.48:1)', () => {
    expect(dark).toMatch(/--header-bg:\s*#047857/i);
    expect(light).toMatch(/--header-bg:\s*#047857/i);
  });

  it('uses --muted colours that clear 4.5:1 on raised surfaces', () => {
    expect(dark).toMatch(/--muted:\s*#b8c5d6/i);
    expect(light).toMatch(/--muted:\s*#546274/i);
    for (const block of [dark, light]) {
      const muted = block.match(/--muted:\s*(#[0-9a-f]{6})/i)?.[1];
      const surface2 = block.match(/--surface-2:\s*(#[0-9a-f]{6})/i)?.[1];
      const surface = block.match(/--surface:\s*(#[0-9a-f]{6})/i)?.[1];
      const background = block.match(/--background:\s*(#[0-9a-f]{6})/i)?.[1];
      expect(muted).toBeTruthy();
      for (const bg of [surface2, surface, background]) {
        expect(contrast(muted!, bg!)).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  it('does not lock the root font size, and keeps captions at 12px on a 16px root', () => {
    expect(indexCss).not.toMatch(/font-size:\s*14px/);
    expect(indexCss).toMatch(/--text-xs:\s*0\.75rem/);
    expect(indexCss).toMatch(/transition-duration:\s*180ms/);
  });

  it('sets --accent-text to emerald-400 in dark and emerald-700 in light (never emerald-500 as text)', () => {
    expect(dark).toMatch(/--accent-text:\s*#34d399/i);
    expect(light).toMatch(/--accent-text:\s*#047857/i);
  });

  it('re-hues --success off the emerald accent so it is not confused with --primary', () => {
    // dark success = green-400 (#4ade80), not emerald-500/600
    expect(dark).toMatch(/--success:\s*#4ade80/i);
    expect(dark).not.toMatch(/--success:\s*#10b981/i);
  });

  it('declares the colour-blind-safe Okabe-Ito series palette --series-1..8', () => {
    for (let i = 1; i <= 8; i++) {
      expect(dark).toContain(`--series-${i}:`);
      expect(light).toContain(`--series-${i}:`);
    }
  });
});

describe('Phase 1a — legacy aliases keep existing consumers working', () => {
  it('aliases old --bg-*/--text-*/--border-*/--accent-* names onto the new roles', () => {
    for (const block of [dark, light]) {
      expect(block).toMatch(/--bg-primary:\s*var\(--background\)/);
      expect(block).toMatch(/--bg-secondary:\s*var\(--surface\)/);
      expect(block).toMatch(/--bg-tertiary:\s*var\(--surface-2\)/);
      expect(block).toMatch(/--text-primary:\s*var\(--on-surface\)/);
      expect(block).toMatch(/--text-secondary:\s*var\(--on-surface-muted\)/);
      expect(block).toMatch(/--text-muted:\s*var\(--muted\)/);
      expect(block).toMatch(/--border-primary:\s*var\(--border\)/);
      expect(block).toMatch(/--accent-primary:\s*var\(--primary\)/);
      expect(block).toMatch(/--error:\s*var\(--destructive\)/);
    }
  });
});

describe('Phase 1a — scale tokens', () => {
  it('declares the z-index scale with toast (60) ABOVE modal (50)', () => {
    expect(indexCss).toMatch(/--z-modal:\s*50/);
    expect(indexCss).toMatch(/--z-toast:\s*60/);
    expect(indexCss).toMatch(/--z-tooltip:\s*70/);
  });

  it('declares spacing, radius, type, icon and motion scale tokens', () => {
    expect(indexCss).toMatch(/--space-4:\s*16px/);
    expect(indexCss).toMatch(/--radius-md:\s*6px/);
    expect(indexCss).toMatch(/--radius-pill:\s*9999px/);
    expect(indexCss).toMatch(/--text-2xl:/);
    expect(indexCss).toMatch(/--font-mono:/);
    expect(indexCss).toMatch(/--num:\s*tabular-nums/);
    expect(indexCss).toMatch(/--icon-sm:\s*16px/);
    expect(indexCss).toMatch(/--motion-base:\s*200ms/);
    expect(indexCss).toMatch(/--ease-standard:/);
  });

  it('adds --shadow-xl (e4) and maps the four elevation roles', () => {
    expect(indexCss).toMatch(/--shadow-xl:/);
    expect(indexCss).toMatch(/--elevation-4:\s*var\(--shadow-xl\)/);
  });

  it('fixes the misleading "8.24:1" contrast comment', () => {
    expect(indexCss).not.toContain('8.24:1');
  });
});

describe('Phase 1a — no white-on-emerald-500 on the most-used surfaces', () => {
  it('primary Button uses --primary fill + --on-primary text, not bg-emerald-500/text-white', () => {
    render(<Button>Run</Button>);
    const btn = screen.getByRole('button', { name: 'Run' });
    expect(btn.className).toContain('bg-[var(--primary)]');
    expect(btn.className).toContain('text-[var(--on-primary)]');
    expect(btn.className).not.toContain('bg-emerald-500');
    expect(btn.className).not.toMatch(/\btext-white\b/);
  });

  it('active pill tab uses --accent-text label, not bg-emerald-500/text-white', () => {
    const tabs = [
      { id: 'a', label: 'Alpha' },
      { id: 'b', label: 'Beta' },
    ];
    const { rerender } = render(
      <TabNav tabs={tabs} activeTab="a" onChange={() => {}} variant="pills" />
    );
    const active = screen.getByRole('tab', { selected: true });
    expect(active.className).toContain('text-[var(--accent-text)]');
    expect(active.className).not.toContain('bg-emerald-500');
    expect(active.className).not.toMatch(/\btext-white\b/);

    // active underline (default) variant retargets the light-mode 2.54:1 fail
    rerender(<TabNav tabs={tabs} activeTab="a" onChange={() => {}} />);
    const activeUnderline = screen.getByRole('tab', { selected: true });
    expect(activeUnderline.className).toContain('text-[var(--accent-text)]');
    expect(activeUnderline.className).not.toContain('text-emerald-400');
  });

  it('focus rings are tokenised to --ring (not hard-coded emerald-500)', () => {
    render(<Button>Focus</Button>);
    const btn = screen.getByRole('button', { name: 'Focus' });
    expect(btn.className).toContain('focus:ring-[var(--ring)]');
    expect(btn.className).not.toContain('focus:ring-emerald-500');
  });
});

describe('Phase 1a — Toast elevation + stacking', () => {
  it('Toast container sits at --z-toast (above the modal layer)', () => {
    const { container } = render(<ToastContainer />);
    const region = container.querySelector('div.fixed') as HTMLElement;
    expect(region).not.toBeNull();
    expect(region.className).toContain('z-[var(--z-toast)]');
    expect(region.className).not.toContain('z-50');
  });
});
