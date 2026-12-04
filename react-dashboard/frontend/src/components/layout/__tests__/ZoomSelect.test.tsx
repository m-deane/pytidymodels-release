/**
 * Zoom setting: a native select in the top bar that sets the root font size
 * and remembers the level under `ui-zoom`.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';

import { ZoomSelect } from '../ZoomSelect';
import { ZOOM_LEVELS, coerceZoom, useZoomStore } from '../../../store/zoomStore';

const rootFontSize = () => document.documentElement.style.fontSize;

describe('ZoomSelect', () => {
  beforeEach(() => {
    localStorage.removeItem('ui-zoom');
    act(() => useZoomStore.setState({ zoom: 100 }));
  });

  afterEach(() => {
    act(() => useZoomStore.setState({ zoom: 100 }));
    localStorage.removeItem('ui-zoom');
  });

  it('starts at 100% and leaves the root font size alone', () => {
    render(<ZoomSelect />);
    const select = screen.getByRole('combobox', { name: 'Zoom' });
    expect(select).toHaveValue('100');
    expect(rootFontSize()).toBe('');
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual(
      ZOOM_LEVELS.map((level) => `${level}%`),
    );
  });

  it('choosing 80% sets the root font size and stores the level', () => {
    render(<ZoomSelect />);
    fireEvent.change(screen.getByRole('combobox', { name: 'Zoom' }), { target: { value: '80' } });

    expect(rootFontSize()).toBe('80%');
    expect(screen.getByRole('combobox', { name: 'Zoom' })).toHaveValue('80');
    expect(JSON.parse(localStorage.getItem('ui-zoom') ?? '{}').state.zoom).toBe(80);
  });

  it('going back to 100% clears the root font size', () => {
    render(<ZoomSelect />);
    const select = screen.getByRole('combobox', { name: 'Zoom' });
    fireEvent.change(select, { target: { value: '125' } });
    expect(rootFontSize()).toBe('125%');
    fireEvent.change(select, { target: { value: '100' } });
    expect(rootFontSize()).toBe('');
  });

  it('unmounting restores the root font size', () => {
    const { unmount } = render(<ZoomSelect />);
    fireEvent.change(screen.getByRole('combobox', { name: 'Zoom' }), { target: { value: '90' } });
    expect(rootFontSize()).toBe('90%');
    unmount();
    expect(rootFontSize()).toBe('');
  });

  it('a stored level that is not offered falls back to 100%', async () => {
    localStorage.setItem('ui-zoom', JSON.stringify({ state: { zoom: 300 }, version: 0 }));
    await act(async () => {
      await useZoomStore.persist.rehydrate();
    });
    expect(useZoomStore.getState().zoom).toBe(100);

    localStorage.setItem('ui-zoom', JSON.stringify({ state: { zoom: 110 }, version: 0 }));
    await act(async () => {
      await useZoomStore.persist.rehydrate();
    });
    expect(useZoomStore.getState().zoom).toBe(110);
  });

  it('coerceZoom accepts only the offered levels', () => {
    expect(coerceZoom('80')).toBe(80);
    expect(coerceZoom(125)).toBe(125);
    expect(coerceZoom(85)).toBe(100);
    expect(coerceZoom('')).toBe(100);
    expect(coerceZoom(null)).toBe(100);
    expect(coerceZoom('big')).toBe(100);
  });
});
