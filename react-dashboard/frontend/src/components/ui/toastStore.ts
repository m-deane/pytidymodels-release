import { create } from 'zustand';

export type ToastType = 'success' | 'error' | 'warning' | 'info';

export interface ToastAction {
  label: string;
  onClick: () => void;
}

export interface Toast {
  id: string;
  type: ToastType;
  title: string;
  message?: string;
  duration?: number;
  action?: ToastAction;
  /** How many times this same message was raised while it was on screen. */
  count?: number;
}

interface ToastState {
  toasts: Toast[];
  addToast: (toast: Omit<Toast, 'id'>) => void;
  removeToast: (id: string) => void;
  clearToasts: () => void;
}

/** Default lifetime per type. Error toasts are STICKY (0 = no auto-dismiss) so a
 *  failure can't silently vanish before the user reads it (WCAG 2.2.1, doc 04 §4.1). */
export function defaultDuration(type: ToastType): number {
  return type === 'error' ? 0 : 5000;
}

export const useToastStore = create<ToastState>((set) => ({
  toasts: [],
  addToast: (toast) => {
    const id = `toast-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;
    // The dismiss timer is owned by ToastItem so it can pause on hover/focus.
    set((state) => {
      // A message that is already on screen is counted, not stacked again.
      // Toasts with an action are never merged: each carries its own callback.
      const twin = toast.action
        ? undefined
        : state.toasts.find(
            (t) =>
              !t.action &&
              t.type === toast.type &&
              t.title === toast.title &&
              t.message === toast.message,
          );
      if (twin) {
        return {
          toasts: [
            ...state.toasts.filter((t) => t.id !== twin.id),
            { ...twin, count: (twin.count ?? 1) + 1 },
          ],
        };
      }
      return { toasts: [...state.toasts, { ...toast, id }] };
    });
  },
  removeToast: (id) => {
    set((state) => ({
      toasts: state.toasts.filter((t) => t.id !== id),
    }));
  },
  clearToasts: () => set({ toasts: [] }),
}));

// Helper functions for easy toast creation
export const toast = {
  success: (title: string, message?: string) =>
    useToastStore.getState().addToast({ type: 'success', title, message }),
  error: (title: string, message?: string, action?: ToastAction) =>
    useToastStore.getState().addToast({ type: 'error', title, message, action }),
  warning: (title: string, message?: string) =>
    useToastStore.getState().addToast({ type: 'warning', title, message }),
  info: (title: string, message?: string) =>
    useToastStore.getState().addToast({ type: 'info', title, message }),
};
