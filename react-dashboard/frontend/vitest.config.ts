import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  test: {
    globals: true,
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    // The heavier suites render the real wired builder shell (e.g. Recipe Studio
    // at ?recipe=studio), where a single render + interaction legitimately takes
    // 5-9s in jsdom. The 5s default flakes those on slower/CI machines; 30s gives
    // headroom without masking a genuine hang.
    testTimeout: 30000,
    hookTimeout: 30000,
    // Playwright specs live in e2e/ and are run with `npm run test:e2e`.
    exclude: ['e2e/**', '**/node_modules/**', '**/dist/**'],
  },
});
