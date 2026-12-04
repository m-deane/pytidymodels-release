import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  define: {
    // Polyfill for Node.js globals used by plotly.js and other deps
    global: 'globalThis',
  },
  resolve: {
    alias: {
      // Polyfill Node.js buffer module for browser (used by plotly.js)
      buffer: 'buffer/',
    },
  },
  optimizeDeps: {
    // Include buffer in dependency optimization
    include: ['buffer'],
  },
  // Dev server: forward /api to the FastAPI backend.
  // Backend defaults to :8000 (CLAUDE.md). If another project occupies :8000,
  // start the backend with --port 8001 and set VITE_BACKEND_PORT=8001 or
  // update the target below before restarting the dev server.
  server: {
    proxy: {
      '/api': { target: `http://localhost:${process.env.VITE_BACKEND_PORT || 8000}`, changeOrigin: true },
      '/health': { target: `http://localhost:${process.env.VITE_BACKEND_PORT || 8000}`, changeOrigin: true },
    },
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          // Vendor chunks - split large libraries
          'vendor-react': ['react', 'react-dom', 'react-router-dom'],
          'vendor-plotly': ['plotly.js', 'react-plotly.js'],
          'vendor-ui': ['framer-motion', 'lucide-react', 'clsx'],
          'vendor-state': ['zustand'],
        },
      },
    },
    // Increase chunk size warning limit since we're intentionally splitting
    chunkSizeWarningLimit: 1000,
  },
})
