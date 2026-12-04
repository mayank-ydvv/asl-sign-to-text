// Fixed-capacity ring buffer of landmark frames (147 floats each) with timestamps.
// O(1) push; copyWindow copies the frames newer than a timestamp, oldest first. No allocation.

import { POS_DIM } from './config';

export class RingBuffer {
  readonly capacity: number;
  private readonly frames: Float32Array;
  private readonly times: Float64Array;
  private head = 0; // next write slot
  private count = 0;

  constructor(capacity: number) {
    this.capacity = capacity;
    this.frames = new Float32Array(capacity * POS_DIM);
    this.times = new Float64Array(capacity);
  }

  get size(): number {
    return this.count;
  }

  push(frame: Float32Array, timestampMs: number): void {
    this.frames.set(frame.subarray(0, POS_DIM), this.head * POS_DIM);
    this.times[this.head] = timestampMs;
    this.head = (this.head + 1) % this.capacity;
    if (this.count < this.capacity) this.count++;
  }

  /** Copy frames with timestamp >= fromTs into out, oldest first. Returns the frame count. */
  copyWindow(fromTs: number, out: Float32Array): number {
    let n = 0;
    while (n < this.count && this.times[this.slot(this.count - 1 - n)] >= fromTs) n++;
    for (let i = 0; i < n; i++) {
      const s = this.slot(this.count - n + i) * POS_DIM;
      out.set(this.frames.subarray(s, s + POS_DIM), i * POS_DIM);
    }
    return n;
  }

  clear(): void {
    this.head = 0;
    this.count = 0;
  }

  /** Slot of the i-th oldest stored frame. */
  private slot(i: number): number {
    return (this.head - this.count + i + this.capacity) % this.capacity;
  }
}
