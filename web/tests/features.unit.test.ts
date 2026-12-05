import { describe, expect, it } from 'vitest';
import { FEAT_DIM, POS_DIM, T } from '../src/config';
import { prep, range, resampleIdx, trimRange } from '../src/features';

describe('features (unit)', () => {
  it('resampleIdx rounds half to even', () => {
    const out = new Int32Array(3);
    resampleIdx(4, 3, out);
    expect([...out]).toEqual([0, 2, 3]);
    resampleIdx(6, 3, out);
    expect([...out]).toEqual([0, 2, 5]);
    const o32 = new Int32Array(T);
    resampleIdx(100, T, o32);
    expect(o32[0]).toBe(0);
    expect(o32[T - 1]).toBe(99);
  });

  it('trimRange finds first/last hand frame', () => {
    const raw = new Float32Array(5 * POS_DIM);
    raw[1 * POS_DIM + 30] = 1;
    raw[3 * POS_DIM + 100] = 1;
    expect(trimRange(raw, 5)).toBe(true);
    expect([...range]).toEqual([1, 3]);
    expect(trimRange(new Float32Array(2 * POS_DIM), 2)).toBe(false);
  });

  it('prep returns false without hands and fills T*294 otherwise', () => {
    const out = new Float32Array(T * FEAT_DIM);
    expect(prep(new Float32Array(3 * POS_DIM), 3, out)).toBe(false);
    const raw = new Float32Array(3 * POS_DIM).map((_, i) => 100 + (i % 97));
    expect(prep(raw, 3, out)).toBe(true);
    expect(out.slice(POS_DIM, FEAT_DIM).every((v) => v === 0)).toBe(true); // first velocity
  });
});
