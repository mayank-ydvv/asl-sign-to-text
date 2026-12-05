import { describe, expect, it } from 'vitest';
import { POS_DIM } from '../src/config';
import { bestGuess, DEFAULT_SETTINGS, NONE, Recognizer } from '../src/recognizer';

const HAND = new Float32Array(POS_DIM).fill(1);
const EMPTY = new Float32Array(POS_DIM);

/** Runs frames at 30 fps; script gives the (class, p) the classifier returns per prediction. */
function run(script: Array<[number, number]>, frames: Float32Array[], settings = {}) {
  let call = 0;
  const r = new Recognizer({ threshold: 0.6, votes: 3, predictEvery: 4, windowS: 1.6, ...settings });
  const accepted: number[] = [];
  frames.forEach((f, i) => {
    if (r.step(f, (i * 1000) / 30) !== 'classify') return;
    const [idx, p] = script[Math.min(call++, script.length - 1)];
    const a = r.decide({ idx, p });
    if (a !== NONE) accepted.push(a);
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

  it('never asks to classify a window without hands', () => {
    const r = new Recognizer();
    const kinds = new Set(Array.from({ length: 40 }, (_, i) => r.step(EMPTY, i * 33)));
    expect(kinds.has('classify')).toBe(false);
    expect(kinds.has('nohands')).toBe(true);
  });

  it('forgetLast allows the same word again without the hands leaving', () => {
    const r = new Recognizer();
    const got: number[] = [];
    for (let i = 0; i < 80; i++) {
      if (r.step(HAND, (i * 1000) / 30) === 'classify') {
        const a = r.decide({ idx: 5, p: 0.9 });
        if (a !== NONE) {
          got.push(a);
          r.forgetLast();
        }
      }
    }
    expect(got.length).toBeGreaterThan(1);
  });

  it('finish + decideFinal: a confident last guess is accepted when the input ends', () => {
    const r = new Recognizer({ threshold: 0.6, votes: 3, predictEvery: 4, windowS: 1.6 });
    hands(18).forEach((f, i) => r.step(f, (i * 1000) / 30));
    expect(r.finish()).toBe('classify');
    expect(r.windowFrames).toBe(18);
    expect(r.decideFinal({ idx: 7, p: 0.5 })).toBe(NONE);
    expect(r.decideFinal({ idx: 7, p: 0.9 })).toBe(7);
  });

  it('finish: nothing to decide without hands or with too few frames', () => {
    const r = new Recognizer({ threshold: 0.6, votes: 3, predictEvery: 4, windowS: 1.6 });
    hands(10).forEach((f, i) => r.step(f, (i * 1000) / 30));
    expect(r.finish()).toBe('nohands');
    empty(60).forEach((f, i) => r.step(f, ((10 + i) * 1000) / 30)); // > 1.6 s: hands out of the window
    expect(r.finish()).toBe('nohands');
  });

  it('decideFinal does not repeat the word just accepted', () => {
    const r = new Recognizer({ threshold: 0.6, votes: 3, predictEvery: 4, windowS: 1.6 });
    let accepted = NONE;
    hands(24).forEach((f, i) => {
      if (r.step(f, (i * 1000) / 30) === 'classify') accepted = r.decide({ idx: 5, p: 0.9 });
    });
    expect(accepted).toBe(5);
    hands(20).forEach((f, i) => r.step(f, ((24 + i) * 1000) / 30));
    expect(r.finish()).toBe('classify');
    expect(r.decideFinal({ idx: 5, p: 0.9 })).toBe(NONE);
    expect(r.decideFinal({ idx: 6, p: 0.9 })).toBe(6);
  });

  it('restart: the same word can be accepted again from a new source', () => {
    const r = new Recognizer({ threshold: 0.6, votes: 3, predictEvery: 4, windowS: 1.6 });
    const play = () => {
      hands(18).forEach((f, i) => r.step(f, (i * 1000) / 30));
      return r.finish() === 'classify' ? r.decideFinal({ idx: 3, p: 0.9 }) : NONE;
    };
    expect(play()).toBe(3);
    r.reset();
    expect(play()).toBe(NONE); // same source continuing: no repeat of the last word
    r.restart();
    expect(play()).toBe(3); // new source: accepted again
  });
});

describe('bestGuess', () => {
  it('votes with the best word unless "not a sign" is at least as likely', () => {
    const top = [{ idx: 4, p: 0.5 }, { idx: 1, p: 0.2 }, { idx: 2, p: 0.1 }];
    expect(bestGuess(top, 0.3)).toBe(top[0]);
    expect(bestGuess(top, 0.5)).toEqual({ idx: NONE, p: 0.5 });
    const r = new Recognizer({ ...DEFAULT_SETTINGS, votes: 1 });
    expect(r.decide(bestGuess(top, 0.9))).toBe(NONE); // a confident "not a sign" adds nothing
  });
});
