/**
 * Custom Translation Hook
 *
 * Wraps react-i18next's useTranslation with type safety and helper methods
 * for pluralization and interpolation
 */

import { useTranslation as useI18nTranslation } from 'react-i18next';
import type { UseTranslationOptions } from 'react-i18next';
import type { TFunction } from 'i18next';

// Translation key paths (dot notation)
export type TranslationKey = string;

// Pluralization options
export interface PluralOptions {
  count: number;
  [key: string]: unknown;
}

// Custom translation hook with helpers
export function useTranslation(ns?: string | string[], options?: UseTranslationOptions<undefined>) {
  const { t, i18n, ready } = useI18nTranslation(ns, options);

  /**
   * Translate with type safety
   * @param key - Translation key in dot notation (e.g., 'common.loading')
   * @param options - Interpolation options
   * @returns Translated string
   */
  const translate = (key: TranslationKey, options?: Record<string, unknown>): string => {
    return t(key, options);
  };

  /**
   * Translate with pluralization
   * @param key - Translation key
   * @param count - Count for pluralization
   * @param options - Additional interpolation options
   * @returns Translated string with correct plural form
   */
  const plural = (key: TranslationKey, count: number, options?: Record<string, unknown>): string => {
    return t(key, { count, ...options });
  };

  /**
   * Check if a translation key exists
   * @param key - Translation key to check
   * @returns True if the key exists
   */
  const exists = (key: TranslationKey): boolean => {
    return i18n.exists(key);
  };

  /**
   * Get current language code
   */
  const currentLanguage = i18n.language;

  /**
   * Change language
   * @param lng - Language code (e.g., 'en', 'es')
   */
  const changeLanguage = async (lng: string): Promise<TFunction> => {
    return i18n.changeLanguage(lng);
  };

  /**
   * Get available languages
   */
  const languages = i18n.languages;

  return {
    t: translate,
    plural,
    exists,
    currentLanguage,
    changeLanguage,
    languages,
    i18n,
    ready,
    // Also export the original t function for compatibility
    tOriginal: t,
  };
}

/**
 * Type-safe translation keys helper
 * Use this to get autocomplete for translation keys in your IDE
 */
export const TranslationKeys = {
  // Common
  common: {
    loading: 'common.loading' as const,
    save: 'common.save' as const,
    cancel: 'common.cancel' as const,
    close: 'common.close' as const,
    delete: 'common.delete' as const,
    edit: 'common.edit' as const,
    add: 'common.add' as const,
    remove: 'common.remove' as const,
    clear: 'common.clear' as const,
    // ... add more as needed
  },
  // Header
  header: {
    title: 'header.title' as const,
    subtitle: 'header.subtitle' as const,
  },
  // Navigation
  navigation: {
    workflow: {
      data: 'navigation.workflow.data' as const,
      build: 'navigation.workflow.build' as const,
    },
    dashboard: {
      details: 'navigation.dashboard.details' as const,
      comparison: 'navigation.dashboard.comparison' as const,
      exploration: 'navigation.dashboard.exploration' as const,
    },
  },
  // Data Upload
  dataUpload: {
    title: 'dataUpload.title' as const,
    dragDropText: 'dataUpload.dragDropText' as const,
    errors: {
      invalidFileType: 'dataUpload.errors.invalidFileType' as const,
      noFileSelected: 'dataUpload.errors.noFileSelected' as const,
    },
  },
  // Recipe
  recipe: {
    title: 'recipe.title' as const,
    addStep: 'recipe.addStep' as const,
  },
  // Model
  model: {
    title: 'model.title' as const,
    selectModel: 'model.selectModel' as const,
  },
  // Workflow
  workflow: {
    title: 'workflow.title' as const,
    execute: 'workflow.execute' as const,
    executing: 'workflow.executing' as const,
  },
  // Results
  results: {
    title: 'results.title' as const,
    noResults: 'results.noResults' as const,
  },
  // Errors
  errors: {
    generic: 'errors.generic' as const,
    networkError: 'errors.networkError' as const,
    serverError: 'errors.serverError' as const,
  },
  // Tooltips
  tooltips: {
    addStep: 'tooltips.addStep' as const,
    removeStep: 'tooltips.removeStep' as const,
  },
} as const;

export default useTranslation;
