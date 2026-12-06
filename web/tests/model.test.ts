import { readFileSync } from 'node:fs';
import * as ort from 'onnxruntime-web';
import { describe, expect, it } from 'vitest';
import { FEAT_DIM, N_OUT, T } from '../src/config';

const { fixtures } = JSON.parse(
  readFileSync(new URL('./fixtures/parity.json', import.meta.url), 'utf8'),
) as { fixtures: { feats: number[][]; logits: number[] }[] };

describe('slr.onnx in onnxruntime-web (wasm)', () => {
  it('matches the Python onnxruntime logits within 1e-3', async () => {
    ort.env.wasm.numThreads = 1;
    const model = readFileSync(new URL('../public/models/slr.onnx', import.meta.url));
    const session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
    let maxDiff = 0;
    for (const f of fixtures) {
      const x = new ort.Tensor('float32', Float32Array.from(f.feats.flat()), [1, T, FEAT_DIM]);
      const out = (await session.run({ x })).logits.data as Float32Array;
      expect(out.length).toBe(N_OUT); // the words, then "not a sign"
      for (let k = 0; k < N_OUT; k++) maxDiff = Math.max(maxDiff, Math.abs(out[k] - f.logits[k]));
    }
    expect(maxDiff).toBeLessThan(1e-3);
  }, 60_000);
});
