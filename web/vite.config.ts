/// <reference types="vitest/config" />
import { statSync } from 'node:fs';
import { defineConfig } from 'vite';

// Uncompressed size of the files the app downloads at start (labels + 3 models), so the loading bar
// is right even when the server gzips them (Content-Length is then the compressed size).
const MODEL_FILES = ['labels.json', 'pose_landmarker_lite.task', 'hand_landmarker.task', 'slr.onnx'];
const modelBytes = MODEL_FILES.reduce((s, f) => s + statSync(new URL(`public/models/${f}`, import.meta.url)).size, 0);

// BASE_PATH is set in CI for GitHub Pages (e.g. "/asl-sign-to-text/").
export default defineConfig({
  base: process.env.BASE_PATH ?? '/',
  define: { __MODEL_BYTES__: JSON.stringify(modelBytes) },
  test: {
    include: ['tests/**/*.test.ts'],
  },
});
