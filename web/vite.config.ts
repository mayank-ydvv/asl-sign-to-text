/// <reference types="vitest/config" />
import { defineConfig } from 'vite';

// BASE_PATH is set in CI for GitHub Pages (e.g. "/sign-language-recognition/").
export default defineConfig({
  base: process.env.BASE_PATH ?? '/',
  test: {
    include: ['tests/**/*.test.ts'],
  },
});
