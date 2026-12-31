import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// During development the page runs on 5173 and the Python API on 8000.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': 'http://127.0.0.1:8000' } },
});
