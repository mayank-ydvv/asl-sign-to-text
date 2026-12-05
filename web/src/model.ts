// onnxruntime-web session for slr.onnx: one reused input tensor, softmax and top-3 in TS.
// Uses the wasm backend only: inference on this 1.4M-parameter model takes 2-4 ms with wasm, and
// the WebGPU build of the runtime would add ~3 MB (gzipped) to the first load.

import * as ort from 'onnxruntime-web/wasm';
import { FEAT_DIM, N_CLASSES, N_OUT, NONE_CLASS, T } from './config';
import type { Guess } from './recognizer';

export class Model {
  /** Fill this with features (T * 294), then call predict(). */
  readonly input = new Float32Array(T * FEAT_DIM);
  /** Softmax over the words and, last, "not a sign". */
  readonly probs = new Float32Array(N_OUT);
  private readonly wordProbs = this.probs.subarray(0, N_CLASSES);
  readonly top: Guess[] = [{ idx: 0, p: 0 }, { idx: 0, p: 0 }, { idx: 0, p: 0 }];
  lastMs = 0;
  private readonly tensor: ort.Tensor;
  private readonly feeds: Record<string, ort.Tensor>;

  private constructor(private readonly session: ort.InferenceSession) {
    this.tensor = new ort.Tensor('float32', this.input, [1, T, FEAT_DIM]);
    this.feeds = { x: this.tensor };
  }

  static async create(bytes: Uint8Array): Promise<Model> {
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    const m = new Model(session);
    await m.predict(); // warm-up
    return m;
  }

  /** Probability of "not a sign" from the last predict(). */
  get pNone(): number {
    return this.probs[NONE_CLASS];
  }

  /** Run the model on `input`; fills probs and top (best three words, best first). */
  async predict(): Promise<Guess[]> {
    const t0 = performance.now();
    const out = await this.session.run(this.feeds);
    const logits = out.logits.data as Float32Array;
    softmax(logits, this.probs);
    top3(this.wordProbs, this.top);
    out.logits.dispose();
    this.lastMs = performance.now() - t0;
    return this.top;
  }
}

export function softmax(logits: ArrayLike<number>, out: Float32Array): void {
  let max = -Infinity;
  for (let i = 0; i < out.length; i++) if (logits[i] > max) max = logits[i];
  let sum = 0;
  for (let i = 0; i < out.length; i++) sum += out[i] = Math.exp(logits[i] - max);
  for (let i = 0; i < out.length; i++) out[i] /= sum;
}

export function top3(p: Float32Array, out: Guess[]): void {
  for (let k = 0; k < out.length; k++) {
    out[k].idx = -1;
    out[k].p = -1;
  }
  for (let i = 0; i < p.length; i++) {
    const v = p[i];
    if (v > out[2].p) {
      let k = 2;
      while (k > 0 && v > out[k - 1].p) {
        out[k].idx = out[k - 1].idx;
        out[k].p = out[k - 1].p;
        k--;
      }
      out[k].idx = i;
      out[k].p = v;
    }
  }
}
