import { describe, expect, it } from 'vitest';
import { FEAT_DIM, MIRROR, N_POINTS, POS_DIM, POSE_IDX } from '../src/config';

describe('config', () => {
  it('has consistent sizes', () => {
    expect(POSE_IDX).toHaveLength(7);
    expect(POS_DIM).toBe(N_POINTS * 3);
    expect(FEAT_DIM).toBe(2 * POS_DIM);
  });

  it('MIRROR is a permutation that undoes itself', () => {
    expect([...MIRROR].sort((a, b) => a - b)).toEqual([...Array(N_POINTS).keys()]);
    expect(MIRROR.map((j) => MIRROR[j])).toEqual([...Array(N_POINTS).keys()]);
  });
});
