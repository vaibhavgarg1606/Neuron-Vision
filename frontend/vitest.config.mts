import path from 'path';
import { defineConfig } from 'vitest/config';

// Unit tests run in Node: the API client, controller and presentational components need no DOM.
export default defineConfig({
  resolve: { alias: { '@': path.resolve(import.meta.dirname, 'src') } },
  test: {
    environment: 'node',
    include: ['src/**/*.test.{ts,tsx}'],
  },
});
