// App entry: loads models, wires camera -> landmarks -> recognizer -> model -> UI, and the views.
import './styles.css';
import { Camera, CameraError } from './camera';
import { MODEL_URLS } from './config';
import { prep } from './features';
import { Landmarks } from './landmarks';
import { Model } from './model';
import { Practice } from './practice';
import { bestGuess, DEFAULT_SETTINGS, NONE, Recognizer } from './recognizer';
import {
  $, buildWordList, currentView, drawSkeleton, hideLoading, loadingError, loadSettings, saveSettings,
  setLoading, showView, type Settings, type SignWord, Ui,
} from './ui';
import { misfits, toEnglish } from './grammar';

const BASE = import.meta.env.BASE_URL;
const DEBUG = new URLSearchParams(location.search).has('debug');
const DEFAULTS: Settings = { ...DEFAULT_SETTINGS, skeleton: true, deviceId: '' };
const LOW_FPS = 15;

const settings = loadSettings(DEFAULTS);
const recognizer = new Recognizer(settings);
const signs: SignWord[] = [];
let labels: string[] = [];
let ui: Ui;
let landmarks: Landmarks;
let model: Model;
let camera: Camera;
let practice: Practice;
let practiceTimer = 0;
let practiceWaiting = false; // a pass was just shown; ignore signs until the next word appears
const inPractice = () => currentView() === 'practice';

// ---------------- model download with progress ----------------
async function fetchAll(urls: string[]): Promise<Uint8Array[]> {
  const responses = await Promise.all(urls.map(async (u) => {
    const r = await fetch(u);
    if (!r.ok) throw new Error(`${u} returned ${r.status}`);
    return r;
  }));
  // Count decompressed bytes against the known uncompressed total (Content-Length would be the
  // compressed size when the server gzips); grow the total if the files changed size.
  let total = __MODEL_BYTES__;
  let received = 0;
  return Promise.all(responses.map(async (r) => {
    const reader = r.body!.getReader();
    const chunks: Uint8Array[] = [];
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      total = Math.max(total, received);
      setLoading(received, total);
    }
    const out = new Uint8Array(chunks.reduce((s, c) => s + c.length, 0));
    let o = 0;
    for (const c of chunks) {
      out.set(c, o);
      o += c.length;
    }
    return out;
  }));
}

async function load(): Promise<void> {
  const [labelBytes, poseBytes, handBytes, slrBytes] = await fetchAll([
    MODEL_URLS.labels, MODEL_URLS.pose, MODEL_URLS.hand, MODEL_URLS.slr,
  ]);
  labels = JSON.parse(new TextDecoder().decode(labelBytes)) as string[];
  setLoading(1, 1, 'Starting the landmark and sign models…');
  [landmarks, model] = await Promise.all([
    Landmarks.create(`${BASE}mediapipe`, poseBytes, handBytes),
    Model.create(slrBytes),
  ]);
}

// ---------------- per-frame loop ----------------
let busy: Promise<void> | null = null; // the prediction in flight, if any
let frames = 0;
let fpsT0 = performance.now();
let fps = 0;
let lowFpsSeconds = 0;
let paused = false;
/** Bumped whenever the source stops or the recognizer state is thrown away; a prediction that
 * started under an older generation is dropped when it resolves. */
let generation = 0;
const timing = { lm: 0, prep: 0, infer: 0 };
const ema = (old: number, v: number) => (old ? old * 0.9 + v * 0.1 : v);

function onFrame(video: HTMLVideoElement, ts: number): void {
  if (paused || video.videoWidth === 0) return;
  const t0 = performance.now();
  const frame = landmarks.detect(video, ts);
  const t1 = performance.now();
  timing.lm = ema(timing.lm, t1 - t0);
  drawSkeleton($('overlay') as HTMLCanvasElement, frame, video.videoWidth, video.videoHeight, settings.skeleton);
  ui.setHands(landmarks.handsVisible);

  const kind = recognizer.step(frame, ts);
  if (kind === 'nohands') ui.showIdle(landmarks.handsVisible ? 'Keep signing…' : 'No hands in view');
  if (kind === 'classify' && !busy) {
    const p0 = performance.now();
    prep(recognizer.window, recognizer.windowFrames, model.input);
    timing.prep = ema(timing.prep, performance.now() - p0);
    busy = classify(false).finally(() => {
      busy = null;
    });
  }
  countFrame();
}

/** Run the model on model.input; `final` = the input has ended, decide without more votes. */
async function classify(final: boolean): Promise<void> {
  const gen = generation;
  try {
    const top = await model.predict();
    if (gen !== generation) return;
    timing.infer = ema(timing.infer, model.lastMs);
    const best = bestGuess(top, model.pNone);
    ui.showPrediction(top, settings.threshold, best.idx === NONE ? best.p : null);
    if (inPractice()) practice.observe(model.probs);
    const accepted = final ? recognizer.decideFinal(best) : recognizer.decide(best);
    if (accepted === NONE) return;
    if (inPractice()) gradePractice(accepted);
    else addWord(labels[accepted], top.filter((g) => g.idx !== accepted).slice(0, 2).map((g) => labels[g.idx]));
  } catch (e) {
    console.error(e);
    ui.setModelState('error', 'error');
  }
}

/** A video file ended: decide on the frames still in the window (a sign may end with the clip). */
async function finishFile(): Promise<void> {
  await busy;
  if (recognizer.finish() !== 'classify') return;
  prep(recognizer.window, recognizer.windowFrames, model.input);
  await classify(true);
}

function countFrame(): void {
  frames++;
  const now = performance.now();
  if (now - fpsT0 < 1000) return;
  fps = (frames * 1000) / (now - fpsT0);
  frames = 0;
  fpsT0 = now;
  ui.setFps(fps);
  lowFpsSeconds = fps < LOW_FPS ? lowFpsSeconds + 1 : 0;
  $('hint').hidden = lowFpsSeconds < 3;
  if (DEBUG) {
    $('debug').textContent =
      `fps        ${fps.toFixed(1)}\nlandmarks  ${timing.lm.toFixed(1)} ms (${landmarks.delegate})\n` +
      `prep       ${timing.prep.toFixed(2)} ms\ninference  ${timing.infer.toFixed(2)} ms (wasm)`;
  }
}

// ---------------- sentence ----------------
const english = (): string => toEnglish(signs.map((s) => s.word));

function renderSentence(animateLast: boolean): void {
  const glosses = signs.map((s) => s.word);
  ui.renderSentence(signs, animateLast, english(), misfits(glosses), fixWord);
}

function addWord(w: string, alts: string[]): void {
  signs.push({ word: w, alts });
  renderSentence(true);
}

/** Replace sign i with one of its other guesses (the old word becomes a guess). */
function fixWord(i: number, w: string): void {
  const s = signs[i];
  signs[i] = { word: w, alts: [s.word, ...s.alts.filter((a) => a !== w)] };
  renderSentence(false);
}

function undo(): void {
  if (!signs.length) return;
  signs.pop();
  recognizer.forgetLast();
  renderSentence(false);
}

function clear(): void {
  signs.length = 0;
  recognizer.forgetLast();
  renderSentence(false);
}

async function copy(): Promise<void> {
  if (!signs.length) return ui.toast('Nothing to copy yet');
  try {
    await navigator.clipboard.writeText(english());
    ui.toast('Copied');
  } catch {
    ui.toast('Copy failed: the browser blocked clipboard access');
  }
}

const canSpeak = 'speechSynthesis' in window;
function speak(): void {
  if (!canSpeak || !signs.length) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(english());
  u.lang = 'en-US';
  speechSynthesis.speak(u);
}

// ---------------- practice ----------------
function renderPractice(msg: string, cls = ''): void {
  $('practice-word').textContent = labels[practice.target] ?? '—';
  const r = $('practice-result');
  r.textContent = msg;
  r.className = `practice-result ${cls}`;
  $('practice-streak').textContent = `Streak ${practice.streak} · Best ${practice.bestStreak}`;
}

function nextPracticeWord(skip = false): void {
  clearTimeout(practiceTimer);
  practiceWaiting = false;
  if (skip) practice.skip();
  else practice.next();
  recognizer.reset();
  recognizer.forgetLast();
  renderPractice(camera?.active ? 'Sign the word when ready.' : 'Start the camera, then sign the word.');
}

function gradePractice(accepted: number): void {
  if (practiceWaiting) return;
  const a = practice.grade(accepted);
  const pct = a.targetP < 0.01 ? '<1%' : `${Math.round(a.targetP * 100)}%`;
  const conf = `${pct} confidence for “${labels[practice.target]}”`;
  if (a.pass) {
    renderPractice(`✓ Correct! ${conf}`, 'pass');
    practiceWaiting = true;
    practiceTimer = window.setTimeout(() => nextPracticeWord(), 1500);
  } else {
    renderPractice(`✗ That looked like “${labels[accepted]}”. Best ${conf}. Try again.`, 'fail');
    recognizer.forgetLast();
  }
}

// ---------------- camera ----------------
function setCover(state: 'idle' | 'running' | 'error', msg = ''): void {
  const cover = $('video-cover');
  const btn = $<HTMLButtonElement>('btn-camera');
  const running = state === 'running';
  cover.classList.toggle('minimal', running);
  cover.classList.toggle('error', state === 'error');
  btn.textContent = !running ? 'Start camera' : camera.kind === 'file' ? 'Stop video' : 'Stop camera';
  btn.classList.toggle('primary', !running);
  $('btn-file').hidden = running;
  // a recorded video is shown as recorded; only the live webcam is mirrored
  $('video-wrap').classList.toggle('file', running && camera.kind === 'file');
  if (msg) $('video-msg').textContent = msg;
}

function sourceStarted(): void {
  generation++;
  recognizer.restart(); // a new video must not inherit the previous one's last word
  setCover('running');
  if (inPractice()) renderPractice('Sign the word when ready.');
}

async function startCamera(): Promise<void> {
  const btn = $<HTMLButtonElement>('btn-camera');
  btn.disabled = true;
  try {
    let started: boolean;
    try {
      started = await camera.start(settings.deviceId || undefined);
    } catch (e) {
      if (!settings.deviceId) throw e;
      settings.deviceId = ''; // saved camera gone: fall back to the default one
      saveSettings(settings);
      started = await camera.start();
    }
    if (!started) return; // another source (or Stop) took over while this one was starting
    sourceStarted();
    await fillCameraList();
  } catch (e) {
    setCover('error', e instanceof CameraError ? e.message : `Could not start the camera: ${String(e)}`);
  } finally {
    btn.disabled = false;
  }
}

async function startFile(file: File): Promise<void> {
  if (!file.type.startsWith('video/') && !/\.(mp4|webm|mov|m4v|ogv)$/i.test(file.name)) {
    ui.toast('That is not a video file');
    return;
  }
  const btn = $<HTMLButtonElement>('btn-camera');
  btn.disabled = true;
  try {
    if (!(await camera.startFile(file))) return;
    sourceStarted();
    ui.toast(`Playing ${file.name}`);
  } catch (e) {
    setCover('error', e instanceof CameraError ? e.message : `Could not play the video: ${String(e)}`);
  } finally {
    btn.disabled = false;
  }
}

function stopCamera(idleText = 'Camera off'): void {
  camera.stop();
  generation++;
  recognizer.reset();
  ui.setHands(false);
  ui.showIdle(idleText);
  ui.setFps(0);
  if (DEBUG) $('debug').textContent = 'debug: start the camera or a video to see timings';
  drawSkeleton($('overlay') as HTMLCanvasElement, new Float32Array(147), 1, 1, false);
  setCover('idle', 'Your video stays on this device.');
}

function toggleCamera(): void {
  if (camera.active) stopCamera();
  else void startCamera();
}

async function fillCameraList(): Promise<void> {
  const select = $<HTMLSelectElement>('set-camera');
  const cams = await Camera.list();
  const current = camera.deviceId ?? settings.deviceId;
  select.replaceChildren(new Option('Default camera', ''));
  cams.forEach((c, i) => select.append(new Option(c.label || `Camera ${i + 1}`, c.deviceId)));
  select.value = cams.some((c) => c.deviceId === current) ? current : '';
}

// ---------------- settings drawer ----------------
function bindSettings(): void {
  const th = $<HTMLInputElement>('set-threshold');
  const votes = $<HTMLInputElement>('set-votes');
  const every = $<HTMLInputElement>('set-every');
  const skel = $<HTMLInputElement>('set-skeleton');
  const cam = $<HTMLSelectElement>('set-camera');
  const render = () => {
    th.value = String(settings.threshold);
    votes.value = String(settings.votes);
    every.value = String(settings.predictEvery);
    skel.checked = settings.skeleton;
    $('out-threshold').textContent = settings.threshold.toFixed(2);
    $('out-votes').textContent = String(settings.votes);
    $('out-every').textContent = String(settings.predictEvery);
    ui.setThreshold(settings.threshold);
  };
  const apply = () => {
    settings.threshold = Number(th.value);
    settings.votes = Number(votes.value);
    settings.predictEvery = Number(every.value);
    settings.skeleton = skel.checked;
    recognizer.settings = { ...settings };
    recognizer.reset();
    saveSettings(settings);
    render();
  };
  [th, votes, every, skel].forEach((el) => el.addEventListener('input', apply));
  cam.addEventListener('change', () => {
    settings.deviceId = cam.value;
    saveSettings(settings);
    if (camera.active) void startCamera();
  });
  $('btn-reset-settings').addEventListener('click', () => {
    Object.assign(settings, DEFAULTS);
    recognizer.settings = { ...settings };
    recognizer.reset();
    saveSettings(settings);
    render();
  });

  const drawer = $('settings');
  const backdrop = $('drawer-backdrop');
  const open = $('btn-settings');
  const setOpen = (on: boolean) => {
    drawer.hidden = !on;
    backdrop.hidden = !on;
    open.setAttribute('aria-expanded', String(on));
    if (on) th.focus();
    else open.focus();
  };
  open.addEventListener('click', () => setOpen(drawer.hidden !== false));
  $('btn-close-settings').addEventListener('click', () => setOpen(false));
  backdrop.addEventListener('click', () => setOpen(false));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !drawer.hidden) setOpen(false);
  });
  render();
}

// ---------------- keyboard ----------------
function bindKeys(): void {
  document.addEventListener('keydown', (e) => {
    const t = e.target as HTMLElement;
    if (e.metaKey || e.ctrlKey || e.altKey || t.closest('input, select, textarea')) return;
    const camView = currentView() === 'recognize' || inPractice();
    if (!$('settings').hidden || !camView || !model) return;
    const k = e.key.toLowerCase();
    if (k === ' ' && !t.closest('button')) {
      e.preventDefault();
      toggleCamera();
    } else if (k === 'n' && inPractice()) {
      nextPracticeWord(true);
    } else if (k === 'backspace' && !inPractice()) {
      e.preventDefault();
      undo();
    } else if (k === 'c') clear();
    else if (k === 's') speak();
  });
}

// ---------------- boot ----------------
async function boot(): Promise<void> {
  $('loading').hidden = false;
  $('loading').classList.remove('error');
  $('btn-retry').hidden = true;
  $('loading-title').textContent = 'Loading models';
  try {
    await load();
  } catch (e) {
    console.error(e);
    loadingError(`Model files could not be loaded (${e instanceof Error ? e.message : String(e)}). ` +
      'Check your connection and try again.');
    return;
  }
  ui = new Ui(labels);
  ui.setModelState('ready', 'ready');
  ui.showIdle('Camera off');
  buildWordList(labels);
  bindSettings();
  bindKeys();
  $('btn-speak').hidden = !canSpeak;
  if (DEBUG) {
    $('debug').hidden = false;
    $('debug').textContent = 'debug: start the camera or a video to see timings';
  }

  camera = new Camera($<HTMLVideoElement>('video'));
  camera.onFrame(onFrame);
  camera.onEnded(() => {
    stopCamera();
    setCover('error', 'The camera was disconnected. Reconnect it and press Start camera.');
  });
  camera.onFileEnded(async () => {
    const gen = generation;
    await finishFile();
    if (gen !== generation) return; // another source was started meanwhile
    stopCamera('Video finished');
    setCover('idle', 'The video has finished. Open another one or start the camera.');
  });
  $('btn-camera').addEventListener('click', toggleCamera);
  const fileInput = $<HTMLInputElement>('file-input');
  $('btn-file').addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => {
    const file = fileInput.files?.[0];
    fileInput.value = ''; // so picking the same file again still fires 'change'
    if (file) void startFile(file);
  });
  const wrap = $('video-wrap');
  wrap.addEventListener('dragover', (e) => {
    e.preventDefault();
    wrap.classList.add('drop');
  });
  wrap.addEventListener('dragleave', () => wrap.classList.remove('drop'));
  wrap.addEventListener('drop', (e) => {
    e.preventDefault();
    wrap.classList.remove('drop');
    const file = e.dataTransfer?.files[0];
    if (file) void startFile(file);
  });
  $('btn-undo').addEventListener('click', undo);
  $('btn-clear').addEventListener('click', clear);
  $('btn-copy').addEventListener('click', () => void copy());
  $('btn-speak').addEventListener('click', speak);
  practice = new Practice(labels.length);
  practice.next();
  renderPractice('Start the camera, then sign the word.');
  $('btn-practice-next').addEventListener('click', () => nextPracticeWord(true));
  window.addEventListener('hashchange', () => {
    const view = currentView();
    // leaving the camera views: stop, so no words are added (and no camera runs) out of sight
    if (view !== 'recognize' && view !== 'practice' && camera.active) stopCamera();
    generation++;
    recognizer.reset();
    if (inPractice()) nextPracticeWord();
  });
  document.addEventListener('visibilitychange', () => {
    paused = document.hidden;
    if (!paused) {
      camera.resumeFile();
      generation++;
      recognizer.reset();
      fpsT0 = performance.now();
      frames = 0;
    }
  });
  hideLoading();
}

window.addEventListener('hashchange', () => showView(currentView()));
showView(currentView());
$('btn-retry').addEventListener('click', () => void boot());
void boot();

if (import.meta.env.PROD && 'serviceWorker' in navigator) {
  navigator.serviceWorker.register(`${BASE}sw.js`).catch((e) => console.warn('service worker', e));
}
