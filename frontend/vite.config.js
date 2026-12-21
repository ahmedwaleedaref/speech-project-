import { defineConfig } from 'vite';
import { resolve } from 'node:path';

// Two pages: the cinematic landing (/) and the app (/app.html).
export default defineConfig({
  build: {
    rollupOptions: {
      input: { main: resolve(import.meta.dirname, 'index.html'), app: resolve(import.meta.dirname, 'app.html') },
    },
  },
  // In dev the API is proxied to the mock (npm run mock), so the page behaves as in single-link mode (D6).
  server: { port: 5173, proxy: { '/health': 'http://localhost:8787', '/v1': 'http://localhost:8787' } },
});
