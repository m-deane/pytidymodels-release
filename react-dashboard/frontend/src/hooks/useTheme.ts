import { useThemeStore, type Theme } from '../store/themeStore';

export function useTheme() {
  const { theme, setTheme, toggleTheme } = useThemeStore();

  const isDark = theme === 'dark';
  const isLight = theme === 'light';

  return {
    theme,
    isDark,
    isLight,
    setTheme,
    toggleTheme,
  };
}

export type { Theme };
