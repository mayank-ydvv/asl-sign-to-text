// Dev-only end-to-end checks (e2e.html), decoding videos frame by frame in the browser:
// - default: run landmarks -> prep -> model on whole test clips and compare with Python
//   (ml/make_e2e_cases.py);
// - ?live=<dir>: replay labelled clips (<dir>list.json: [{word, file, dur}]) through the live
//   recognizer at LIVE_FPS, like the app does with a video file, and report the words it adds.
//   Seeking works in background tabs, unlike real-time playback.

import { MODEL_URLS, POS_DIM } from './config';
import { prep } from './features';
import { hasHand } from './recognizer';
import { Landmarks, type Delegate } from './landmarks';
import { Model } from './model';
import { bestGuess, DEFAULT_SETTINGS, NONE, Recognizer } from './recognizer';

interface Case { id: string; label: number; fps: number; py_pred: number; py_p: number; py_raw: number[][] }
interface Result {
  id: string; label: number; py: number; pyP: number; web: number | 'no hands'; agree: boolean;
  p: number; frames: number; handFramesWeb: number; handFramesPy: number; landmarkMs: number; prepMs: number; inferMs: number; xyDiff: number;
}

const BASE = import.meta.env.BASE_URL;
// ?delegate=CPU to force the CPU path; default GPU like the app (falls back to CPU)
const DELEGATE = (new URLSearchParams(location.search).get('delegate') ?? 'GPU') as Delegate;
const out = document.getElementById('out')!;
const video = document.getElementById('v') as HTMLVideoElement;
const bytes = async (url: string) => new Uint8Array(await (await fetch(url)).arrayBuffer());

function seek(t: number): Promise<void> {
  return new Promise((resolve) => {
    video.addEventListener('seeked', () => resolve(), { once: true });
    video.currentTime = t;
  });
}

/** Mean |dx|, |dy| over points both sides found, as a fraction of the frame size. */
function xyDiff(web: Float32Array, py: number[][], w: number, h: number): number {
  let sum = 0, n = 0;
  py.forEach((row, f) => {
    for (let k = 0; k < POS_DIM; k += 3) {
      const o = f * POS_DIM + k;
      if (row[k] === 0 || web[o] === 0) continue;
      sum += Math.abs(web[o] - row[k]) / w + Math.abs(web[o + 1] - row[k + 1]) / h;
      n += 2;
    }
  });
  return n ? sum / n : NaN;
}

async function runCase(c: Case, lm: Landmarks, model: Model): Promise<Result> {
  video.src = `${BASE}e2e-data/${c.id}.mp4`;
  await new Promise((r) => video.addEventListener('loadeddata', r, { once: true }));
  const n = c.py_raw.length;
  const raw = new Float32Array(n * POS_DIM);
  let lmMs = 0;
  for (let i = 0; i < n; i++) {
    await seek((i + 0.5) / c.fps);
    const t0 = performance.now();
    raw.set(lm.detect(video, (i * 1000) / c.fps), i * POS_DIM);
    lmMs += performance.now() - t0;
  }
  const t0 = performance.now();
  const ok = prep(raw, n, model.input);
  const prepMs = performance.now() - t0;
  const best = ok ? (await model.predict())[0] : null;
  const web = best ? best.idx : 'no hands';
  let handFramesWeb = 0;
  for (let i = 0; i < n; i++) if (hasHand(raw, i * POS_DIM)) handFramesWeb++;
  const handFramesPy = c.py_raw.filter((row) => row.slice(21).some((v) => v !== 0)).length;
  return {
    id: c.id, label: c.label, py: c.py_pred, pyP: c.py_p, web, agree: web === c.py_pred, p: best ? best.p : 0, frames: n, handFramesWeb, handFramesPy,
    landmarkMs: lmMs / n, prepMs, inferMs: ok ? model.lastMs : 0,
    xyDiff: xyDiff(raw, c.py_raw, video.videoWidth, video.videoHeight),
  };
}

async function main(): Promise<void> {
  const cases = (await (await fetch(`${BASE}e2e-data/cases.json`)).json()) as Case[];
  const [pose, hand, slr] = await Promise.all([MODEL_URLS.pose, MODEL_URLS.hand, MODEL_URLS.slr].map(bytes));
  const results: Result[] = [];
  let lmDelegate = '';
  for (const c of cases) {
    // fresh landmarkers per clip: VIDEO mode tracks across frames, like Python's per-clip Detector
    const lm = await Landmarks.create(`${BASE}mediapipe`, pose, hand, DELEGATE);
    const model = await Model.create(slr);
    lmDelegate = lm.delegate;
    results.push(await runCase(c, lm, model));
    lm.close();
    out.textContent = results.map((r) => JSON.stringify(r)).join('\n');
  }
  const agree = results.filter((r) => r.agree).length;
  const noHands = results.filter((r) => r.web === 'no hands').length;
  const summary = `${lmDelegate}: ${agree}/${results.length} agree with Python, ${noHands} decoded without hands`;
  out.textContent += `\n${summary}`;
  (window as unknown as { __res: unknown }).__res = { summary, results };
}

const LIVE_FPS = 25; // frames the app processed per second in real-time runs on an M4 (FPS chip)

interface LiveCase { word: string; file: string; dur: number }

async function liveCase(dir: string, c: LiveCase, lm: Landmarks, model: Model, labels: string[]) {
  video.src = dir + c.file;
  await new Promise((r) => video.addEventListener('loadeddata', r, { once: true }));
  const rec = new Recognizer(DEFAULT_SETTINGS);
  const words: string[] = [];
  const classify = async (final: boolean) => {
    prep(rec.window, rec.windowFrames, model.input);
    const best = bestGuess(await model.predict(), model.pNone);
    const a = final ? rec.decideFinal(best) : rec.decide(best);
    if (a !== NONE) words.push(labels[a]);
  };
  const n = Math.floor(video.duration * LIVE_FPS);
  for (let i = 0; i < n; i++) {
    const ts = (i * 1000) / LIVE_FPS;
    await seek((i + 0.5) / LIVE_FPS);
    if (rec.step(lm.detect(video, ts), ts) === 'classify') await classify(false);
  }
  if (rec.finish() === 'classify') await classify(true);
  return { word: c.word, file: c.file, dur: c.dur, words, hit: words.includes(c.word), first: words[0] ?? null };
}

async function live(dir: string): Promise<void> {
  const list = (await (await fetch(dir + 'list.json')).json()) as LiveCase[];
  const [pose, hand, slr, labelBytes] = await Promise.all(
    [MODEL_URLS.pose, MODEL_URLS.hand, MODEL_URLS.slr, MODEL_URLS.labels].map(bytes));
  const labels = JSON.parse(new TextDecoder().decode(labelBytes)) as string[];
  const model = await Model.create(slr);
  const results = [];
  for (const c of list) {
    const lm = await Landmarks.create(`${BASE}mediapipe`, pose, hand, DELEGATE);
    results.push(await liveCase(dir, c, lm, model, labels));
    lm.close();
    out.textContent = results.map((r) => JSON.stringify(r)).join('\n');
    (window as unknown as { __live: unknown }).__live = { done: false, results };
  }
  (window as unknown as { __live: unknown }).__live = { done: true, results };
}

const liveDir = new URLSearchParams(location.search).get('live');
(liveDir ? live(liveDir) : main()).catch((e) => {
  out.textContent = `failed: ${e}`;
  (window as unknown as { __res: unknown }).__res = { error: String(e) };
});
