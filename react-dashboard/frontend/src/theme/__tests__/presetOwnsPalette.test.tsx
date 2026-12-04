/**
 * A dashboard preset is the source of truth for the theme: the shared palette
 * follows it, so the status colours match the page, and the header control
 * names the preset.
 *
 * The real stores, palette hook and header control run here.
 */
import { beforeEach, describe, expect, it } from 'vitest';
import '@testing-library/jest-dom';
import { act, render, screen } from '@testing-library/react';

import { PaletteMenu } from '../../components/layout/PaletteMenu';
import { useAppPalette } from '../../hooks/useAppPalette';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';
import { useThemeStore } from '../../store/themeStore';
import { paletteForPresetMode, selectDashboardPreset, selectOrbitalPalette } from '../selectPalette';

function Shell() {
  useAppPalette();
  return <PaletteMenu />;
}

const orbitalAttr = () => document.documentElement.getAttribute('data-orbital-theme');

describe('a preset owns the palette', () => {
  beforeEach(() => {
    localStorage.clear();
    document.documentElement.removeAttribute('data-theme-preset');
    document.documentElement.removeAttribute('data-orbital-theme');
    useThemeStore.setState({ presetId: 'dark', theme: 'dark', presetLocked: false, hydrated: true });
    useOrbitalTheme.setState({ theme: 'ayuemerald', goldHighlights: false });
  });

  it('keeps a palette of the right lightness and swaps one of the wrong lightness', () => {
    expect(paletteForPresetMode('light', 'ayuemerald')).toBe('light');
    expect(paletteForPresetMode('light', 'light')).toBe('light');
    expect(paletteForPresetMode('dark', 'light')).toBe('ayuemerald');
    expect(paletteForPresetMode('dark', 'nightowl')).toBe('nightowl');
  });

  it('moves a dark palette to the light one when the Light preset is chosen', () => {
    render(<Shell />);
    act(() => selectDashboardPreset('light'));
    expect(useOrbitalTheme.getState().theme).toBe('light');
    expect(orbitalAttr()).toBe('light');
    expect(document.documentElement.getAttribute('data-theme-preset')).toBe('light');
    expect(screen.getByRole('button', { name: 'Colour palette: Light' })).toBeInTheDocument();
  });

  it('moves the light palette to a dark one when the Dark preset is chosen after it', () => {
    render(<Shell />);
    act(() => selectOrbitalPalette('light'));
    expect(orbitalAttr()).toBe('light');
    act(() => selectDashboardPreset('dark'));
    expect(useOrbitalTheme.getState().theme).toBe('ayuemerald');
    expect(orbitalAttr()).toBe('ayuemerald');
    expect(screen.getByRole('button', { name: 'Colour palette: Dark' })).toBeInTheDocument();
  });

  it('keeps the chosen dark palette under the Dark preset', () => {
    render(<Shell />);
    act(() => selectOrbitalPalette('nightowl'));
    act(() => selectDashboardPreset('dark'));
    expect(useOrbitalTheme.getState().theme).toBe('nightowl');
    expect(screen.getByRole('button', { name: 'Colour palette: Dark' })).toBeInTheDocument();
  });

  it('repairs a saved pair that disagrees, and a preset locked without the menu', () => {
    // What a reload found: the Dark preset locked beside the light palette.
    useThemeStore.setState({ presetId: 'dark', theme: 'dark', presetLocked: true });
    useOrbitalTheme.setState({ theme: 'light' });
    render(<Shell />);
    expect(useOrbitalTheme.getState().theme).toBe('ayuemerald');
    expect(orbitalAttr()).toBe('ayuemerald');

    // The keyboard shortcut and the hub toggle lock a preset directly.
    act(() => useThemeStore.getState().toggleTheme());
    expect(useThemeStore.getState().presetId).toBe('light');
    expect(useOrbitalTheme.getState().theme).toBe('light');
    expect(orbitalAttr()).toBe('light');
  });

  it('names the palette again once a palette is chosen', () => {
    render(<Shell />);
    act(() => selectDashboardPreset('bp'));
    expect(screen.getByRole('button', { name: 'Colour palette: BP' })).toBeInTheDocument();
    act(() => selectOrbitalPalette('nightowl'));
    expect(screen.getByRole('button', { name: /^Colour palette: Night Owl/ })).toBeInTheDocument();
    expect(useThemeStore.getState().presetLocked).toBe(false);
  });
});
