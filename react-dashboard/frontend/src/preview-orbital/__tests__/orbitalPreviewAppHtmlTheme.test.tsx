/**
 * OrbitalPreviewApp — <html> must stay in sync with the active palette.
 *
 * Before this fix, OrbitalPreviewApp only stamped `data-orbital-theme` on its
 * OWN root div. Anything reading `document.documentElement` directly (e.g.
 * plotlyTheme.ts's getPlotlyThemeTokens, used by every chart via SafePlot)
 * was stuck on whatever palette main.tsx's one-time pre-paint anti-flash
 * wrote — it never picked up a later in-Hub palette switch. useAppPalette
 * (already the classic app's mechanism for this) is now also mounted here.
 */
import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { render, act, cleanup } from '@testing-library/react';
import { useOrbitalTheme } from '../theme/useOrbitalTheme';
import OrbitalPreviewApp from '../OrbitalPreviewApp';

// The Spatial Hub itself (WebGL scene, command palette wiring, etc.) is
// irrelevant to this test and heavy to mount in jsdom -- stub the lazy import.
vi.mock('../variations/hub', () => ({
  default: () => <div data-testid="stub-hub" />,
}));

beforeEach(() => {
  document.documentElement.removeAttribute('data-orbital-theme');
  document.documentElement.removeAttribute('data-gold-highlights');
  useOrbitalTheme.setState({ theme: 'ayuemerald', goldHighlights: false });
});

afterEach(() => {
  cleanup();
});

describe('OrbitalPreviewApp keeps <html> in sync with the active palette', () => {
  it('stamps <html> with the current theme on mount', async () => {
    render(<OrbitalPreviewApp />);
    // useAppPalette applies via useEffect -- flush it.
    await act(async () => {});
    expect(document.documentElement.getAttribute('data-orbital-theme')).toBe('ayuemerald');
  });

  it('re-stamps <html> when the palette is switched (not just the component root div)', async () => {
    render(<OrbitalPreviewApp />);
    await act(async () => {});
    expect(document.documentElement.getAttribute('data-orbital-theme')).toBe('ayuemerald');

    act(() => {
      useOrbitalTheme.getState().setTheme('mono');
    });
    await act(async () => {});

    expect(document.documentElement.getAttribute('data-orbital-theme')).toBe('mono');
  });

  it('reflects goldHighlights on <html> too', async () => {
    render(<OrbitalPreviewApp />);
    await act(async () => {});

    act(() => {
      useOrbitalTheme.getState().setGoldHighlights(true);
    });
    await act(async () => {});

    expect(document.documentElement.hasAttribute('data-gold-highlights')).toBe(true);
  });
});
