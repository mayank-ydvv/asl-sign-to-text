// MediaPipe Tasks Pose (lite) + Hand (2 hands) landmarkers in VIDEO mode -> one 147-float frame,
// laid out exactly like ml/features.py:to_array (pixel-proportional coords, same L/R assignment).

import { FilesetResolver, HandLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision';
import type { NormalizedLandmark } from '@mediapipe/tasks-vision';
import { HANDEDNESS_LEFT_LABEL, POS_DIM, POSE_IDX } from './config';

const N_POSE = 7;
const N_HAND = 21;
const LEFT = 0;
const RIGHT = 1;

export type Delegate = 'GPU' | 'CPU';

export class Landmarks {
  /** Latest frame: 49 points x (x, y, z), zeros where missing. Reused every call. */
  readonly frame = new Float32Array(POS_DIM);
  handsVisible = false;
  private readonly slots = new Int8Array(2);
  private lastTs = -1;

  private constructor(
    private readonly pose: PoseLandmarker,
    private readonly hand: HandLandmarker,
    readonly delegate: Delegate,
  ) {}

  /** Create both landmarkers from model bytes; GPU delegate (by default) with CPU fallback. */
  static async create(wasmBase: string, poseModel: Uint8Array, handModel: Uint8Array,
                      preferred: Delegate = 'GPU'): Promise<Landmarks> {
    const fileset = await FilesetResolver.forVisionTasks(wasmBase);
    const make = async (delegate: Delegate) => {
      const pose = await PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetBuffer: poseModel, delegate },
        runningMode: 'VIDEO',
        numPoses: 1,
      });
      const hand = await HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetBuffer: handModel, delegate },
        runningMode: 'VIDEO',
        numHands: 2,
      });
      return new Landmarks(pose, hand, delegate);
    };
    if (preferred === 'CPU') return make('CPU');
    try {
      return await make('GPU');
    } catch (e) {
      console.warn('MediaPipe GPU delegate failed, using CPU', e);
      return make('CPU');
    }
  }

  /** Run both landmarkers on the current video frame and fill `frame`. Never mirrors pixels. */
  detect(video: HTMLVideoElement, timestampMs: number): Float32Array {
    const ts = timestampMs > this.lastTs ? timestampMs : this.lastTs + 1; // strictly increasing
    this.lastTs = ts;
    const w = video.videoWidth, h = video.videoHeight;
    const f = this.frame;
    f.fill(0);

    const pose = this.pose.detectForVideo(video, ts).landmarks[0];
    if (pose) {
      for (let k = 0; k < N_POSE; k++) write(f, k, pose[POSE_IDX[k]], w, h);
    }
    const res = this.hand.detectForVideo(video, ts);
    const hands = res.landmarks;
    const n = Math.min(hands.length, 2);
    this.handsVisible = n > 0;
    if (n === 0) return f;

    if (pose) {
      assignByPose(f, hands, n, w, h, this.slots);
    } else {
      for (let i = 0; i < n; i++) {
        this.slots[i] = res.handedness[i]?.[0]?.categoryName === HANDEDNESS_LEFT_LABEL ? LEFT : RIGHT;
      }
      if (n === 2 && this.slots[0] === this.slots[1]) {
        // same label twice: the hand further right in the (unmirrored) image is the signer's left
        const left = hands[0][0].x * w >= hands[1][0].x * w ? 0 : 1;
        this.slots[left] = LEFT;
        this.slots[1 - left] = RIGHT;
      }
    }
    for (let i = 0; i < n; i++) {
      const base = N_POSE + this.slots[i] * N_HAND;
      for (let j = 0; j < N_HAND; j++) write(f, base + j, hands[i][j], w, h);
    }
    return f;
  }

  close(): void {
    this.pose.close();
    this.hand.close();
  }
}

function write(f: Float32Array, row: number, lm: NormalizedLandmark, w: number, h: number): void {
  f[3 * row] = lm.x * w;
  f[3 * row + 1] = lm.y * h;
  f[3 * row + 2] = lm.z * w;
}

/** Greedy minimum-distance match of hand wrists to pose wrists (rows 5 = left, 6 = right). */
function assignByPose(f: Float32Array, hands: NormalizedLandmark[][], n: number, w: number, h: number,
                      slots: Int8Array): void {
  let best = Infinity, bh = 0, bs = 0;
  for (let i = 0; i < n; i++) {
    const hx = hands[i][0].x * w, hy = hands[i][0].y * h;
    for (let s = 0; s < 2; s++) {
      const d = Math.hypot(hx - f[3 * (5 + s)], hy - f[3 * (5 + s) + 1]);
      if (d < best) {
        best = d;
        bh = i;
        bs = s;
      }
    }
  }
  slots[bh] = bs;
  if (n === 2) slots[1 - bh] = 1 - bs;
}
