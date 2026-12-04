import js from '@eslint/js'
import globals from 'globals'
import reactHooks from 'eslint-plugin-react-hooks'
import reactRefresh from 'eslint-plugin-react-refresh'
import tseslint from 'typescript-eslint'
import { defineConfig, globalIgnores } from 'eslint/config'

export default defineConfig([
  // Generated / build output. These directories are gitignored (see
  // .gitignore: dist, .vite) — they hold bundled, minified vendor code, not
  // source, and must never be linted. `.vite` is Vite's dependency pre-bundle
  // cache; linting it surfaced phantom "rule definition not found" errors and
  // unused-directive warnings from comments baked into vendored bundles.
  globalIgnores(['dist', '.vite', 'coverage']),
  {
    files: ['**/*.{ts,tsx}'],
    extends: [
      js.configs.recommended,
      tseslint.configs.recommended,
      reactHooks.configs.flat.recommended,
      reactRefresh.configs.vite,
    ],
    languageOptions: {
      ecmaVersion: 2020,
      globals: globals.browser,
    },
    rules: {
      // Honour the codebase's leading-underscore convention for intentionally
      // unused bindings (params, destructures, caught errors). This is the
      // conventional no-unused-vars configuration and clears the deliberate
      // `_group` / `_idx` / `_error` placeholders without touching any logic.
      '@typescript-eslint/no-unused-vars': [
        'error',
        {
          argsIgnorePattern: '^_',
          varsIgnorePattern: '^_',
          caughtErrorsIgnorePattern: '^_',
          destructuredArrayIgnorePattern: '^_',
        },
      ],
    },
  },

  // ------------------------------------------------------------------------
  // F-31 RAW-HUE GUARDRAIL (P1-9) — Build & Execute token discipline
  // ------------------------------------------------------------------------
  // P0/P1/P2 moved the Build & Execute surface onto the semantic design
  // tokens (--primary / --on-primary / --accent-text / --surface /
  // --warning / --error / --info / --success — see src/index.css). This
  // block prevents NEW raw Tailwind-hue regressions from creeping back into
  // the files that are already clean. It is deliberately SCOPED, not global:
  // it only errors inside the cleaned Build & Execute components, so the
  // rest of the repo (which still carries pre-existing raw hues outside the
  // scope of this token sweep) is unaffected and gains zero new errors.
  //
  // What it catches: any Tailwind color-utility class with a numeric shade
  // (e.g. `bg-emerald-500`, `text-blue-400`, `border-amber-300`, `gray-50`,
  // `ring-rose-500`, `from-sky-200`) appearing in a string OR template
  // literal — which is where className values live. Token-driven utilities
  // such as `bg-[var(--primary)]` / `text-[var(--accent-text)]` are NOT
  // matched (they carry no `<hue>-<shade>` pair), so the correct, tokenised
  // form always passes.
  //
  // Scope note: the entire Build & Execute surface has been tokenised (the
  // 2026-06 token-sweep migrated the previously-deferred semantic status hues
  // — red=error, amber=warning, emerald=success/accent, blue/cyan/violet=info),
  // so the rule now applies to ALL files below with NO `ignores` exceptions.
  // The LiveCodePreview syntax-highlight theme uses custom `py-*` CSS classes
  // (not Tailwind hues), so it is already clean and needs no exception.
  {
    files: [
      'src/features/workflow/**/*.{ts,tsx}',
      'src/components/workflow/**/*.{ts,tsx}',
      'src/components/ui/PanelTier.tsx',
      'src/components/ui/CommandPalette.tsx',
      'src/components/ui/RunLedger.tsx',
      'src/components/ui/GuidedEmptyState.tsx',
    ],
    rules: {
      'no-restricted-syntax': [
        'error',
        {
          selector:
            "Literal[value=/\\b(bg|text|border|ring|from|via|to|divide|outline|decoration|fill|stroke|shadow|accent|caret|ring-offset)-(red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose|gray|slate|zinc|neutral|stone)-[0-9]{2,3}\\b/]",
          message:
            'Raw Tailwind hue detected (F-31). Use a semantic design token instead: --primary / --on-primary (action fill + label), --accent-text (emerald text/icon), --surface (panels), --warning / --error / --info / --success (status). e.g. bg-emerald-500 -> bg-[var(--primary)], text-amber-400 -> text-[var(--warning)].',
        },
        {
          selector:
            "TemplateElement[value.raw=/\\b(bg|text|border|ring|from|via|to|divide|outline|decoration|fill|stroke|shadow|accent|caret|ring-offset)-(red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose|gray|slate|zinc|neutral|stone)-[0-9]{2,3}\\b/]",
          message:
            'Raw Tailwind hue detected (F-31). Use a semantic design token instead: --primary / --on-primary (action fill + label), --accent-text (emerald text/icon), --surface (panels), --warning / --error / --info / --success (status). e.g. bg-emerald-500 -> bg-[var(--primary)], text-amber-400 -> text-[var(--warning)].',
        },
      ],
    },
  },
])
