import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { FEAT_DIM, T } from '../src/config';
import { prep } from '../src/features';

interface Fixture {
  raw: number[][];
  frames: number;
  feats: number[][];
  logits: number[];
}
const { fixtures } = JSON.parse(
  readFileSync(new URL('./fixtures/parity.json', import.meta.url), 'utf8'),
) as { fixtures: Fixture[] };

describe('features parity with Python', () => {
  it('has the fixtures', () => expect(fixtures.length).toBeGreaterThanOrEqual(20));

  it.each(fixtures.map((f, i) => [i, f] as const))('fixture %i: prep(raw) matches feats within 1e-4', (_, f) => {
    const raw = Float32Array.from(f.raw.flat());
    const out = new Float32Array(T * FEAT_DIM);
    expect(prep(raw, f.frames, out)).toBe(true);
    const want = f.feats.flat();
    let maxDiff = 0;
    for (let k = 0; k < want.length; k++) maxDiff = Math.max(maxDiff, Math.abs(out[k] - want[k]));
    expect(maxDiff).toBeLessThanOrEqual(1e-4);
  });
});
