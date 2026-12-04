/**
 * One-shot vitest config for the frontend perf baseline harness.
 *
 * The harness lives outside react-dashboard/frontend (under .claude_plans), so
 * the project's own vitest.config.ts `include` glob never discovers it. This
 * config sets `root` to the frontend (so @vitejs/plugin-react, jsdom and the
 * frontend's node_modules resolve exactly as in the real test suite) while
 * pointing `include` at the absolute harness path.
 *
 * Run from react-dashboard/frontend:
 *   npx vitest run --config \
 *     "../../.claude_plans/perf_recipe_grid_2026-06-25/vitest.bench.config.ts"
 */
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
import { createRequire } from 'node:module';
import path from 'node:path';

const HARNESS_DIR =
  '/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/.claude_plans/perf_recipe_grid_2026-06-25';
const FRONTEND_DIR =
  '/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/react-dashboard/frontend';

// The harness file lives outside FRONTEND_DIR, so Vite cannot walk up to the
// frontend's node_modules to resolve bare specifiers (react, the JSX runtime,
// testing-library). Resolve them explicitly against the frontend's install so
// there is exactly one copy of React in play.
const frontendRequire = createRequire(path.join(FRONTEND_DIR, 'package.json'));
const resolveFrontend = (id: string) => frontendRequire.resolve(id);

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      'react/jsx-dev-runtime': resolveFrontend('react/jsx-dev-runtime'),
      'react/jsx-runtime': resolveFrontend('react/jsx-runtime'),
      'react-dom/client': resolveFrontend('react-dom/client'),
      'react-dom': resolveFrontend('react-dom'),
      react: resolveFrontend('react'),
      '@testing-library/react': path.dirname(
        resolveFrontend('@testing-library/react/package.json')
      ),
    },
  },
  test: {
    globals: true,
    environment: 'jsdom',
    setupFiles: [],
    testTimeout: 60000,
    hookTimeout: 60000,
    include: [`${HARNESS_DIR}/**/*.test.tsx`],
  },
});
