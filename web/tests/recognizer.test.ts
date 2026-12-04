import { describe, expect, it } from 'vitest';
import { POS_DIM } from '../src/config';
import { type Guess, NONE, Recognizer } from '../src/recognizer';

const HAND = new Float32Array(POS_DIM).fill(1);
const EMPTY = new Float32Array(POS_DIM);

/** Runs frames at 30 fps; script gives the (class, p) the classifier returns per prediction. */
function run(script: Array<[number, number]>, frames: Float32Array[], settings = {}) {
  let call = 0;
  const classify = (_w: Float32Array, _n: number, top: Guess[]) => {
    const [idx, p] = script[Math.min(call++, script.length - 1)];
    top[0].idx = idx;
    top[0].p = p;
    return true;
  };
  const r = new Recognizer(classify, { threshold: 0.6, votes: 3, predictEvery: 4, windowS: 1.6, ...settings });
  const accepted: number[] = [];
  frames.forEach((f, i) => {
    r.step(f, (i * 1000) / 30);
    if (r.accepted !== NONE) accepted.push(r.accepted);
  });
  return accepted;
}

const hands = (n: number) => Array(n).fill(HAND);
const empty = (n: number) => Array(n).fill(EMPTY);

describe('Recognizer', () => {
  it('needs a full window before predicting, then 3 agreeing confident votes', () => {
    // predictions run every 4th frame; the first full window (16 frames) is frame 16,
    // so confident votes land at frames 16, 20, 24
    expect(run([[5, 0.9]], hands(23))).toEqual([]);
    expect(run([[5, 0.9]], hands(24))).toEqual([5]);
  });

  it('ignores votes below the threshold', () => {
    expect(run([[5, 0.5]], hands(60))).toEqual([]);
  });

  it('requires unanimity across the last votes', () => {
    const alternating = Array.from({ length: 20 }, (_, i): [number, number] => [i % 2 ? 6 : 5, 0.9]);
    expect(run(alternating, hands(80))).toEqual([]);
  });

  it('accepts a different word without the hands leaving', () => {
    const script: Array<[number, number]> = [[5, 0.9], [5, 0.9], [5, 0.9], [7, 0.9]];
    expect(run(script, hands(24 + 16 + 8))).toEqual([5, 7]);
  });

  it('repeat rule: same word again only after hands leave for >= 10 frames', () => {
    expect(run([[5, 0.9]], hands(80))).toEqual([5]);
    expect(run([[5, 0.9]], [...hands(24), ...empty(9), ...hands(40)])).toEqual([5]);
    expect(run([[5, 0.9]], [...hands(24), ...empty(10), ...hands(40)])).toEqual([5, 5]);
  });

  it('votes NONE when the window has no hands', () => {
    let calls = 0;
    const r = new Recognizer(() => (calls++, true));
    for (let i = 0; i < 40; i++) r.step(EMPTY, i * 33);
    expect(calls).toBe(0);
  });
});
