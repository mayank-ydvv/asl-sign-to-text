import { describe, expect, it } from 'vitest';
import { POS_DIM } from '../src/config';
import { RingBuffer } from '../src/ringbuffer';

const frame = (v: number) => new Float32Array(POS_DIM).fill(v);

describe('RingBuffer', () => {
  it('copies the time window oldest first', () => {
    const rb = new RingBuffer(8);
    for (let i = 0; i < 5; i++) rb.push(frame(i), i * 100);
    const out = new Float32Array(8 * POS_DIM);
    expect(rb.copyWindow(200, out)).toBe(3);
    expect([out[0], out[POS_DIM], out[2 * POS_DIM]]).toEqual([2, 3, 4]);
  });

  it('wraps around and keeps only the newest capacity frames', () => {
    const rb = new RingBuffer(4);
    for (let i = 0; i < 10; i++) rb.push(frame(i), i);
    expect(rb.size).toBe(4);
    const out = new Float32Array(4 * POS_DIM);
    expect(rb.copyWindow(-Infinity, out)).toBe(4);
    expect([0, 1, 2, 3].map((k) => out[k * POS_DIM])).toEqual([6, 7, 8, 9]);
    expect(out[POS_DIM - 1]).toBe(6); // whole frame copied
  });

  it('clear empties it', () => {
    const rb = new RingBuffer(4);
    rb.push(frame(1), 0);
    rb.clear();
    expect(rb.copyWindow(-Infinity, new Float32Array(4 * POS_DIM))).toBe(0);
  });
});
