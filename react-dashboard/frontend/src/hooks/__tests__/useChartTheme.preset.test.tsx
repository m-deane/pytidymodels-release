import { act, renderHook } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';

import { useThemeStore } from '../../store/themeStore';
import { getPreset } from '../../theme/presets';
import { useChartTheme } from '../useChartTheme';

describe('useChartTheme presets', () => {
  beforeEach(() => {
    localStorage.clear();
    useThemeStore.setState({ presetId: 'dark', theme: 'dark', presetLocked: false });
  });

  it('follows the active preset accent instead of a single dark/light pair', () => {
    const { result } = renderHook(() => useChartTheme());
    expect(result.current.colors.accent).toBe(getPreset('dark').tokens.chartAccent);

    act(() => {
      useThemeStore.getState().setPreset('light');
    });
    expect(result.current.colors.accent).toBe('#059669');
    expect(result.current.isDark).toBe(false);

    act(() => {
      useThemeStore.getState().setPreset('bp');
    });
    expect(result.current.colors.accent).toBe('#3f3f46');
    expect(result.current.colors.text).toBe('#18181b');
    expect(result.current.theme).toBe('light');
  });
});
