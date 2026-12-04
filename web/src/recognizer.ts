// Per-frame recognition state machine (spec 8.6): window -> classify -> threshold -> votes -> accept.
// The classifier is injected, so this logic is testable without a model. No allocation per frame.

import {
  MIN_WINDOW_FRAMES, POS_DIM, PREDICT_EVERY, REPEAT_GAP_FRAMES, RING_CAPACITY, THRESHOLD, VOTES,
  WINDOW_S,
} from './config';
import { RingBuffer } from './ringbuffer';

export const NONE = -1;
const MAX_VOTES = 8;

export interface Guess {
  idx: number;
  p: number;
}

/** Classifier: fills `top` (best first) from a raw window; false if it could not run. */
export type Classify = (window: Float32Array, nFrames: number, top: Guess[]) => boolean;

export interface RecognizerSettings {
  threshold: number;
  votes: number;
  predictEvery: number;
  windowS: number;
}

export const DEFAULT_SETTINGS: RecognizerSettings = {
  threshold: THRESHOLD,
  votes: VOTES,
  predictEvery: PREDICT_EVERY,
  windowS: WINDOW_S,
};

export type StepKind = 'wait' | 'nohands' | 'predicted';

export class Recognizer {
  settings: RecognizerSettings;
  /** Top guesses of the latest prediction (valid when step() returned 'predicted'). */
  readonly top: Guess[] = [{ idx: NONE, p: 0 }, { idx: NONE, p: 0 }, { idx: NONE, p: 0 }];
  /** Class accepted on the latest step, or NONE. */
  accepted = NONE;

  private readonly ring = new RingBuffer(RING_CAPACITY);
  private readonly window = new Float32Array(RING_CAPACITY * POS_DIM);
  private readonly votes = new Int32Array(MAX_VOTES);
  private nVotes = 0;
  private frameCount = 0;
  private noHandStreak = 0;
  private lastAccepted = NONE;
  private handsLeftSinceAccept = true;

  constructor(private readonly classify: Classify, settings: RecognizerSettings = DEFAULT_SETTINGS) {
    this.settings = { ...settings };
  }

  step(frame: Float32Array, timestampMs: number): StepKind {
    this.accepted = NONE;
    this.ring.push(frame, timestampMs);
    this.frameCount++;
    if (hasHand(frame)) {
      this.noHandStreak = 0;
    } else if (++this.noHandStreak >= REPEAT_GAP_FRAMES) {
      this.handsLeftSinceAccept = true;
    }
    if (this.frameCount % this.settings.predictEvery !== 0) return 'wait';

    const n = this.ring.copyWindow(timestampMs - this.settings.windowS * 1000, this.window);
    if (n < MIN_WINDOW_FRAMES || !windowHasHand(this.window, n)) {
      this.vote(NONE);
      return 'nohands';
    }
    if (!this.classify(this.window, n, this.top)) {
      this.vote(NONE);
      return 'nohands';
    }
    const best = this.top[0];
    const v = best.p > this.settings.threshold ? best.idx : NONE;
    this.vote(v);
    if (this.unanimous(v) && (v !== this.lastAccepted || this.handsLeftSinceAccept)) {
      this.accepted = v;
      this.lastAccepted = v;
      this.handsLeftSinceAccept = false;
      this.reset();
    }
    return 'predicted';
  }

  /** Clear the buffer and votes (after an acceptance, or when the camera restarts). */
  reset(): void {
    this.ring.clear();
    this.nVotes = 0;
  }

  private vote(v: number): void {
    const k = Math.min(this.settings.votes, MAX_VOTES);
    if (this.nVotes < k) {
      this.votes[this.nVotes++] = v;
      return;
    }
    this.votes.copyWithin(0, 1, k);
    this.votes[k - 1] = v;
    this.nVotes = k;
  }

  private unanimous(v: number): boolean {
    const k = Math.min(this.settings.votes, MAX_VOTES);
    if (v === NONE || this.nVotes < k) return false;
    for (let i = this.nVotes - k; i < this.nVotes; i++) if (this.votes[i] !== v) return false;
    return true;
  }
}

export function hasHand(frame: Float32Array, offset = 0): boolean {
  for (let k = offset + 21; k < offset + POS_DIM; k++) if (frame[k] !== 0) return true;
  return false;
}

function windowHasHand(window: Float32Array, n: number): boolean {
  for (let f = 0; f < n; f++) if (hasHand(window, f * POS_DIM)) return true;
  return false;
}
