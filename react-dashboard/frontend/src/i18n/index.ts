/**
 * i18n Configuration
 *
 * Sets up internationalization support using i18next and react-i18next
 * with automatic language detection and localStorage persistence
 */

import i18n from 'i18next';
import { initReactI18next } from 'react-i18next';
import LanguageDetector from 'i18next-browser-languagedetector';

// Import translation resources
import en from './locales/en.json';
import es from './locales/es.json';

// Available languages
export const LANGUAGES = {
  en: { code: 'en', name: 'English', flag: '🇺🇸' },
  es: { code: 'es', name: 'Español', flag: '🇪🇸' },
} as const;

export type LanguageCode = keyof typeof LANGUAGES;

// Translation resources
const resources = {
  en: { translation: en },
  es: { translation: es },
};

// Initialize i18next
i18n
  // Detect user language
  .use(LanguageDetector)
  // Pass the i18n instance to react-i18next
  .use(initReactI18next)
  // Initialize i18next
  .init({
    resources,
    fallbackLng: 'en',
    debug: import.meta.env.DEV,

    // Language detection options
    detection: {
      // Order of detection methods
      order: ['localStorage', 'navigator', 'htmlTag'],
      // Keys to look for in localStorage
      lookupLocalStorage: 'i18nextLng',
      // Cache user language
      caches: ['localStorage'],
    },

    interpolation: {
      // React already escapes values
      escapeValue: false,
    },

    // Return empty string for missing keys instead of key name
    returnEmptyString: false,

    // Namespace configuration
    defaultNS: 'translation',
    ns: ['translation'],

    // React options
    react: {
      // Wait for translations to load before rendering
      useSuspense: false,
    },
  });

export default i18n;
