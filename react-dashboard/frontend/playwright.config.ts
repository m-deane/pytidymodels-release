import { defineConfig, devices } from '@playwright/test';

// Default to dedicated e2e ports so local Vite/uvicorn on 5173/8000 do not collide.
const FRONTEND_PORT = Number(process.env.E2E_FRONTEND_PORT || 5174);
const BACKEND_PORT = Number(process.env.E2E_BACKEND_PORT || 8010);
const baseURL = process.env.E2E_BASE_URL || `http://127.0.0.1:${FRONTEND_PORT}`;

/**
 * Chromium-first Studio E2E (FEAT-E2E).
 *
 * Starts FastAPI + Vite when not already running. Firefox/WebKit matrix axes
 * are intentionally deferred — leave as a follow-up.
 */
export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  workers: 1,
  timeout: 120_000,
  expect: { timeout: 15_000 },
  reporter: [['list'], ['html', { open: 'never', outputFolder: 'playwright-report' }]],
  use: {
    baseURL,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    video: 'retain-on-failure',
  },
  projects: [
    {
      name: 'chromium',
      use: { ...devices['Desktop Chrome'] },
    },
    // Follow-up matrix (uncomment when expanding browsers):
    // { name: 'firefox', use: { ...devices['Desktop Firefox'] } },
  ],
  webServer: [
    {
      command: `python -m uvicorn main:app --host 127.0.0.1 --port ${BACKEND_PORT}`,
      cwd: '../backend',
      url: `http://127.0.0.1:${BACKEND_PORT}/health`,
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
      stdout: 'pipe',
      stderr: 'pipe',
      env: {
        ...process.env,
        PYTHONPATH: process.env.PYTHONPATH || '',
      },
    },
    {
      command: `npm run dev -- --host 127.0.0.1 --port ${FRONTEND_PORT}`,
      url: baseURL,
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
      env: {
        ...process.env,
        VITE_BACKEND_PORT: String(BACKEND_PORT),
      },
    },
  ],
});
