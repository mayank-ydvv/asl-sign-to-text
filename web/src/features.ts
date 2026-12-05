// Port of ml/features.py (trim, normalize, resample, feats). Must match Python within 1e-4.
// Math runs in doubles and results are stored as float32, like Python (float64 math, float32 out).
// Works on module-level scratch buffers: no allocation per call once they are big enough.

import { CLIP_MAX, FEAT_DIM, N_POINTS, POS_DIM, T } from './config';

const HAND_START = 7 * 3; // first hand value in a 147-value frame
let norm = new Float32Array(96 * POS_DIM); // normalized, trimmed clip
const idx = new Int32Array(T);
/** [first, last] hand frame found by the latest trimRange() call. */
export const range = new Int32Array(2);

function ensure(frames: number): void {
  if (norm.length < frames * POS_DIM) norm = new Float32Array(frames * POS_DIM);
}

function frameHasHand(raw: Float32Array, f: number): boolean {
  const base = f * POS_DIM;
  for (let k = HAND_START; k < POS_DIM; k++) if (raw[base + k] !== 0) return true;
  return false;
}

function pointPresent(raw: Float32Array, o: number): boolean {
  return raw[o] !== 0 || raw[o + 1] !== 0 || raw[o + 2] !== 0;
}

/** Find the first and last frame with any hand point into `range` (ml: trim). False if none. */
export function trimRange(raw: Float32Array, nFrames: number): boolean {
  let first = -1;
  let last = -1;
  for (let f = 0; f < nFrames; f++) {
    if (frameHasHand(raw, f)) {
      if (first < 0) first = f;
      last = f;
    }
  }
  range[0] = first;
  range[1] = last;
  return first >= 0;
}

function clip(v: number): number {
  return v > CLIP_MAX ? CLIP_MAX : v < -CLIP_MAX ? -CLIP_MAX : v;
}

/** Normalize frames [from, to] of raw into out (starting at frame 0). ml: normalize. */
export function normalize(raw: Float32Array, from: number, to: number, out: Float32Array): void {
  let cx = 0, cy = 0, wsum = 0, nShoulder = 0;
  for (let f = from; f <= to; f++) {
    const l = f * POS_DIM + 3, r = f * POS_DIM + 6; // rows 1 and 2
    if (pointPresent(raw, l) && pointPresent(raw, r)) {
      cx += raw[l] + raw[r];
      cy += raw[l + 1] + raw[r + 1];
      wsum += Math.hypot(raw[l] - raw[r], raw[l + 1] - raw[r + 1]);
      nShoulder++;
    }
  }
  let w: number;
  if (nShoulder > 0) {
    cx /= 2 * nShoulder;
    cy /= 2 * nShoulder;
    w = wsum / nShoulder + 1e-6;
  } else {
    let n = 0, minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let f = from; f <= to; f++) {
      for (let o = f * POS_DIM + HAND_START; o < (f + 1) * POS_DIM; o += 3) {
        if (!pointPresent(raw, o)) continue;
        const x = raw[o], y = raw[o + 1];
        cx += x;
        cy += y;
        n++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    cx /= n;
    cy /= n;
    w = Math.max(maxX - minX, maxY - minY) / 3 + 1e-6;
  }
  for (let f = from; f <= to; f++) {
    const src = f * POS_DIM, dst = (f - from) * POS_DIM;
    for (let p = 0; p < N_POINTS; p++) {
      const o = src + 3 * p, d = dst + 3 * p;
      if (!pointPresent(raw, o)) {
        out[d] = out[d + 1] = out[d + 2] = 0;
        continue;
      }
      out[d] = clip((raw[o] - cx) / w);
      out[d + 1] = clip((raw[o + 1] - cy) / w);
      out[d + 2] = clip(raw[o + 2] / w);
    }
  }
}

/** round(linspace(0, n-1, t)) with round-half-to-even, in exact integer arithmetic. */
export function resampleIdx(n: number, t: number, out: Int32Array): void {
  if (t === 1) {
    out[0] = 0;
    return;
  }
  const den = t - 1;
  for (let i = 0; i < t; i++) {
    const num = i * (n - 1);
    const q = Math.floor(num / den), r = num - q * den;
    out[i] = q + (2 * r > den || (2 * r === den && q % 2 === 1) ? 1 : 0);
  }
}

/** Resampled positions + velocities of a normalized clip into out (T * 294). ml: feats(resample). */
export function feats(clip: Float32Array, nFrames: number, out: Float32Array): void {
  resampleIdx(nFrames, T, idx);
  for (let t = 0; t < T; t++) {
    const src = idx[t] * POS_DIM, prev = idx[t > 0 ? t - 1 : 0] * POS_DIM, row = t * FEAT_DIM;
    for (let k = 0; k < POS_DIM; k++) {
      out[row + k] = clip[src + k];
      out[row + POS_DIM + k] = clip[src + k] - clip[prev + k];
    }
  }
}

/** Raw window (nFrames * 147) -> model input (T * 294) in out. False if no frame has a hand. */
export function prep(raw: Float32Array, nFrames: number, out: Float32Array): boolean {
  if (!trimRange(raw, nFrames)) return false;
  const n = range[1] - range[0] + 1;
  ensure(n);
  normalize(raw, range[0], range[1], norm);
  feats(norm, n, out);
  return true;
}
