/**
 * Keyboard Shortcuts Panel
 * Shows available keyboard shortcuts in a modal
 * Press "?" (Shift + /) to toggle
 */

import { useEffect, useState } from 'react';
import { X, Command } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import { sheetSpring } from '../../motion/springs';
import { type KeyboardShortcut, formatShortcut } from '../../hooks/useKeyboardShortcuts';
import { useDialogA11y } from '../../hooks/useDialogA11y';

interface KeyboardShortcutsPanelProps {
  shortcuts: KeyboardShortcut[];
}

export function KeyboardShortcutsPanel({ shortcuts }: KeyboardShortcutsPanelProps) {
  const [isOpen, setIsOpen] = useState(false);

  // Accessible-dialog behaviour: focus trap + restore + Escape (roadmap Phase 4 #6).
  const { dialogRef } = useDialogA11y<HTMLDivElement>({
    isOpen,
    onClose: () => setIsOpen(false),
  });

  // Listen for "?" key to toggle (Escape-to-close is owned by useDialogA11y).
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // Check for "?" (shift + /)
      if (e.shiftKey && e.key === '?') {
        const target = e.target as HTMLElement;
        if (
          target.tagName !== 'INPUT' &&
          target.tagName !== 'TEXTAREA' &&
          !target.isContentEditable
        ) {
          e.preventDefault();
          setIsOpen((prev) => !prev);
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  // Group shortcuts by category
  const groupedShortcuts = shortcuts.reduce(
    (acc, shortcut) => {
      if (!acc[shortcut.category]) {
        acc[shortcut.category] = [];
      }
      acc[shortcut.category].push(shortcut);
      return acc;
    },
    {} as Record<string, KeyboardShortcut[]>
  );

  const categoryLabels: Record<string, string> = {
    navigation: 'Navigation',
    actions: 'Actions',
    help: 'Help',
  };

  // Modal only - activated by "?" keyboard shortcut
  return (
    <AnimatePresence>
        {isOpen && (
          <>
            {/* Backdrop */}
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setIsOpen(false)}
              transition={sheetSpring}
              className="fixed inset-0 z-[var(--z-modal)] bg-[var(--scrim)] backdrop-blur-sm"
              aria-hidden="true"
            />

            {/* Panel */}
            <div className="fixed inset-0 z-[var(--z-modal)] overflow-y-auto">
              <div className="overlay-safe-pad flex min-h-full items-center justify-center">
                <motion.div
                  ref={dialogRef}
                  role="dialog"
                  aria-modal="true"
                  aria-labelledby="shortcuts-title"
                  tabIndex={-1}
                  initial={{ opacity: 0, scale: 0.96, y: 0 }}
                  animate={{ opacity: 1, scale: 1, y: 0 }}
                  exit={{ opacity: 0, scale: 0.96, y: 0 }}
                  transition={sheetSpring}
                  className="glass-modal relative w-full max-w-md rounded-[var(--radius-sheet,20px)] focus:outline-none"
                >
                  {/* Header */}
                  <div className="flex items-center justify-between px-6 py-4 border-b border-[var(--border-primary)]">
                    <div className="flex items-center gap-3">
                      <div className="p-2 rounded-lg bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)]">
                        <Command className="w-5 h-5 text-[var(--accent-text)]" />
                      </div>
                      <h2
                        id="shortcuts-title"
                        className="text-lg font-semibold text-[var(--text-primary)]"
                      >
                        Keyboard Shortcuts
                      </h2>
                    </div>
                    <button
                      onClick={() => setIsOpen(false)}
                      className="shell-hit inline-flex items-center justify-center p-2 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)] transition-colors"
                      aria-label="Close"
                    >
                      <X className="w-5 h-5" />
                    </button>
                  </div>

                  {/* Content */}
                  <div className="p-6 space-y-6">
                    {Object.entries(groupedShortcuts).map(([category, categoryShortcuts]) => (
                      <div key={category}>
                        <h3 className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider mb-3">
                          {categoryLabels[category] || category}
                        </h3>
                        <div className="space-y-2">
                          {categoryShortcuts.map((shortcut, idx) => (
                            <div
                              key={idx}
                              className="flex items-center justify-between py-2 px-3 rounded-lg bg-[var(--bg-tertiary)]"
                            >
                              <span className="text-sm text-[var(--text-secondary)]">
                                {shortcut.description}
                              </span>
                              <kbd className="inline-flex items-center gap-1 px-2 py-1 rounded bg-[var(--bg-primary)] border border-[var(--border-primary)] text-xs font-mono text-[var(--text-primary)]">
                                {formatShortcut(shortcut)}
                              </kbd>
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Footer */}
                  <div className="px-6 py-4 border-t border-[var(--border-primary)] bg-[var(--bg-tertiary)] rounded-b-xl">
                    <p className="text-xs text-[var(--text-muted)] text-center">
                      Press <kbd className="px-1.5 py-0.5 rounded bg-[var(--bg-primary)] border border-[var(--border-primary)] font-mono">?</kbd> to toggle this panel
                    </p>
                  </div>
                </motion.div>
              </div>
            </div>
          </>
        )}
    </AnimatePresence>
  );
}
