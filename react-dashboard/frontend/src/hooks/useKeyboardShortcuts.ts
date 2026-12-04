/**
 * Keyboard Shortcuts Hook
 * Provides global keyboard shortcuts for the application
 */

import { useEffect, useCallback, useMemo } from 'react';
import { useOnboardingStore } from '../store/onboardingStore';
import { useThemeStore } from '../store/themeStore';

export interface KeyboardShortcut {
  key: string;
  modifiers?: ('ctrl' | 'alt' | 'shift' | 'meta')[];
  description: string;
  category: 'navigation' | 'actions' | 'help';
  action: () => void;
}

interface UseKeyboardShortcutsProps {
  onNavigate?: (section: 'workflow' | 'exploration' | 'dashboard' | 'featureSelection' | 'recipes') => void;
  onTabChange?: (tabId: string) => void;
  onSave?: () => void;
  onExport?: () => void;
  mainSection?: 'workflow' | 'exploration' | 'dashboard' | 'featureSelection' | 'recipes';
}

export function useKeyboardShortcuts({
  onNavigate,
  onTabChange,
  onSave,
  onExport,
  mainSection,
}: UseKeyboardShortcutsProps = {}) {
  const { openWizard } = useOnboardingStore();
  const { toggleTheme } = useThemeStore();

  const shortcuts: KeyboardShortcut[] = useMemo(() => [
    // Navigation
    {
      key: '1',
      modifiers: ['alt'],
      description: 'Switch to Workflow',
      category: 'navigation',
      action: () => onNavigate?.('workflow'),
    },
    {
      key: '2',
      modifiers: ['alt'],
      description: 'Switch to Dashboard',
      category: 'navigation',
      action: () => onNavigate?.('dashboard'),
    },
    ...(mainSection === 'workflow' || mainSection === 'dashboard' ? [{
      key: 'd',
      modifiers: ['alt' as const],
      description: mainSection === 'workflow' ? 'Go to Data tab' : 'Go to Model Details',
      category: 'navigation' as const,
      action: () => onTabChange?.(mainSection === 'workflow' ? 'data' : 'details'),
    },
    {
      key: 'b',
      modifiers: ['alt' as const],
      description: mainSection === 'workflow' ? 'Go to Build & Execute' : 'Go to Model Comparison',
      category: 'navigation' as const,
      action: () => onTabChange?.(mainSection === 'workflow' ? 'build' : 'comparison'),
    }] : []),
    // Actions
    {
      key: 'k',
      modifiers: ['meta'],
      description: 'Open command palette',
      category: 'actions',
      // The CommandPalette component owns its own global ⌘K/Ctrl+K listener and
      // toggles itself (it is self-contained). This entry exists for two
      // reasons only: (1) discoverability in the Shift+? KeyboardShortcutsPanel,
      // and (2) so the input/textarea early-return below can exempt ⌘K (the
      // palette must open while the user is typing in a field). The action is
      // therefore intentionally a no-op — re-dispatching open here would
      // double-toggle against the palette's own listener.
      action: () => {},
    },
    {
      key: 's',
      modifiers: ['ctrl'],
      description: 'Save workflow configuration',
      category: 'actions',
      action: () => onSave?.(),
    },
    {
      key: 'e',
      modifiers: ['ctrl'],
      description: 'Export results',
      category: 'actions',
      action: () => onExport?.(),
    },
    {
      key: 't',
      modifiers: ['alt'],
      description: 'Toggle light/dark theme',
      category: 'actions',
      action: () => toggleTheme(),
    },
    // Help
    {
      key: '?',
      modifiers: ['shift'],
      description: 'Show keyboard shortcuts',
      category: 'help',
      action: () => {
        // This will be handled by the KeyboardShortcutsPanel
      },
    },
    {
      key: 'h',
      modifiers: ['alt'],
      description: 'Open Getting Started guide',
      category: 'help',
      action: () => openWizard(),
    },
  ], [onNavigate, onTabChange, onSave, onExport, mainSection, openWizard, toggleTheme]);

  const handleKeyDown = useCallback(
    (event: KeyboardEvent) => {
      // Don't trigger shortcuts when typing in inputs — EXCEPT the command
      // palette (⌘K / Ctrl+K), which must open even while a field is focused so
      // the keyboard spine is reachable from anywhere (P2-4). ⌘K is exempted
      // from this early-return; all other bindings still bail in a text field.
      const isCommandPalette =
        event.key.toLowerCase() === 'k' &&
        (event.metaKey || event.ctrlKey) &&
        !event.altKey &&
        !event.shiftKey;
      const target = event.target as HTMLElement;
      if (
        !isCommandPalette &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.isContentEditable)
      ) {
        return;
      }

      for (const shortcut of shortcuts) {
        const modifiersMatch =
          (!shortcut.modifiers?.includes('ctrl') || event.ctrlKey || event.metaKey) &&
          (!shortcut.modifiers?.includes('alt') || event.altKey) &&
          (!shortcut.modifiers?.includes('shift') || event.shiftKey) &&
          (!shortcut.modifiers?.includes('meta') || event.metaKey);

        // Check if only the required modifiers are pressed
        const hasCtrl = shortcut.modifiers?.includes('ctrl') || shortcut.modifiers?.includes('meta');
        const hasAlt = shortcut.modifiers?.includes('alt');
        const hasShift = shortcut.modifiers?.includes('shift');

        const modifiersExact =
          (hasCtrl ? (event.ctrlKey || event.metaKey) : !event.ctrlKey && !event.metaKey) &&
          (hasAlt ? event.altKey : !event.altKey) &&
          (hasShift ? event.shiftKey : !event.shiftKey);

        if (modifiersMatch && modifiersExact && event.key.toLowerCase() === shortcut.key.toLowerCase()) {
          event.preventDefault();
          shortcut.action();
          return;
        }
      }
    },
    [shortcuts]
  );

  useEffect(() => {
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [handleKeyDown]);

  return { shortcuts };
}

/**
 * Format keyboard shortcut for display
 */
export function formatShortcut(shortcut: KeyboardShortcut): string {
  const parts: string[] = [];
  const isMac = typeof navigator !== 'undefined' && /Mac|iPod|iPhone|iPad/.test(navigator.platform);

  if (shortcut.modifiers?.includes('ctrl') || shortcut.modifiers?.includes('meta')) {
    parts.push(isMac ? '⌘' : 'Ctrl');
  }
  if (shortcut.modifiers?.includes('alt')) {
    parts.push(isMac ? '⌥' : 'Alt');
  }
  if (shortcut.modifiers?.includes('shift')) {
    parts.push(isMac ? '⇧' : 'Shift');
  }

  parts.push(shortcut.key.toUpperCase());

  return parts.join(isMac ? '' : '+');
}
