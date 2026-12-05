import { describe, expect, it } from 'vitest';
import { Practice } from '../src/practice';

describe('Practice', () => {
  it('grades, tracks the streak and target confidence', () => {
    const seq = [0.05, 0.05, 0.5];
    const p = new Practice(10, () => seq.shift() ?? 0.9);
    expect(p.next()).toBe(0);
    p.observe(Float32Array.from({ length: 10 }, (_, i) => (i === 0 ? 0.7 : 0.03)));
    expect(p.grade(0)).toEqual({ pass: true, targetP: expect.closeTo(0.7, 5) });
    expect(p.next()).toBe(1); // same index drawn again -> moved to the next word
    expect(p.grade(1).pass).toBe(true);
    expect(p.streak).toBe(2);
    p.next();
    expect(p.grade(3)).toEqual({ pass: false, targetP: 0 });
    expect([p.streak, p.bestStreak]).toEqual([0, 2]);
  });

  it('skip resets the streak', () => {
    const p = new Practice(5, () => 0.4);
    p.next();
    p.grade(p.target);
    p.skip();
    expect(p.streak).toBe(0);
  });
});
