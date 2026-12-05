// Copy the MediaPipe wasm runtime into public/mediapipe/ so it is self-hosted (no third-party CDN
// at runtime). Runs before `dev` and `build`; the copy is git-ignored. onnxruntime-web's wasm needs
// no copy: Vite emits it as a hashed asset from the onnxruntime-web/wasm bundle.
import { copyFileSync, mkdirSync } from 'node:fs';

const src = new URL('../node_modules/@mediapipe/tasks-vision/wasm/', import.meta.url);
const dst = new URL('../public/mediapipe/', import.meta.url);
mkdirSync(dst, { recursive: true });
for (const f of ['vision_wasm_internal.js', 'vision_wasm_internal.wasm']) {
  copyFileSync(new URL(f, src), new URL(f, dst));
}
console.log('copied mediapipe wasm into public/mediapipe/');
