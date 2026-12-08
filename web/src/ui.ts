// DOM rendering: status chips, recognition panel, sentence strip, views, settings, overlay, toasts.
// Per-frame updates only touch text/style when a value changes; no elements are created per frame.

import type { Guess, RecognizerSettings } from './recognizer';

/** A recognized sign and the model's next guesses for it (best first). */
export interface SignWord {
  word: string;
  alts: string[];
}

export const $ = <T extends HTMLElement = HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} missing`);
  return el as T;
};

// ---------------- settings (persisted, localStorage may be blocked) ----------------
export interface Settings extends RecognizerSettings {
  skeleton: boolean;
  deviceId: string;
}

const KEY = 'slr-settings-v1';

/** Allowed range of each numeric setting (same as the sliders in index.html). */
const RANGES: Record<'threshold' | 'votes' | 'predictEvery' | 'windowS', [number, number]> = {
  threshold: [0.4, 0.9],
  votes: [2, 5],
  predictEvery: [2, 8],
  windowS: [0.5, 3],
};

/** Saved settings over the defaults; a value of the wrong type or out of range keeps the default. */
export function loadSettings(defaults: Settings): Settings {
  let saved: Record<string, unknown> = {};
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(KEY) ?? '{}');
    if (parsed && typeof parsed === 'object') saved = parsed as Record<string, unknown>;
  } catch {
    // storage blocked or corrupt: defaults
  }
  const out = { ...defaults };
  for (const [k, [lo, hi]] of Object.entries(RANGES) as [keyof typeof RANGES, [number, number]][]) {
    const v = saved[k];
    if (typeof v === 'number' && Number.isFinite(v) && v >= lo && v <= hi) out[k] = v;
  }
  if (typeof saved.skeleton === 'boolean') out.skeleton = saved.skeleton;
  if (typeof saved.deviceId === 'string') out.deviceId = saved.deviceId;
  return out;
}

export function saveSettings(s: Settings): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(s));
  } catch {
    // storage blocked: settings last for this session only
  }
}

// ---------------- skeleton overlay ----------------
const HAND_EDGES = [0, 1, 1, 2, 2, 3, 3, 4, 0, 5, 5, 6, 6, 7, 7, 8, 5, 9, 9, 10, 10, 11, 11, 12, 9, 13,
  13, 14, 14, 15, 15, 16, 13, 17, 0, 17, 17, 18, 18, 19, 19, 20];
const ARM_EDGES = [1, 2, 1, 3, 3, 5, 2, 4, 4, 6];

function edges(ctx: CanvasRenderingContext2D, f: Float32Array, list: number[], base: number): void {
  ctx.beginPath();
  for (let i = 0; i < list.length; i += 2) {
    const a = 3 * (base + list[i]), b = 3 * (base + list[i + 1]);
    if ((f[a] === 0 && f[a + 1] === 0) || (f[b] === 0 && f[b + 1] === 0)) continue;
    ctx.moveTo(f[a], f[a + 1]);
    ctx.lineTo(f[b], f[b + 1]);
  }
  ctx.stroke();
}

export function drawSkeleton(canvas: HTMLCanvasElement, f: Float32Array, w: number, h: number, show: boolean): void {
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, w, h);
  if (!show) return;
  ctx.lineWidth = Math.max(2, w / 240);
  ctx.lineCap = 'round';
  ctx.strokeStyle = 'rgba(250, 204, 21, 0.9)';
  edges(ctx, f, ARM_EDGES, 0);
  ctx.strokeStyle = 'rgba(74, 222, 128, 0.95)'; // signer's left hand
  edges(ctx, f, HAND_EDGES, 7);
  ctx.strokeStyle = 'rgba(232, 121, 249, 0.95)'; // signer's right hand
  edges(ctx, f, HAND_EDGES, 28);
}

// ---------------- panel & chips ----------------
export class Ui {
  readonly guess = $('guess');
  readonly barFill = $('bar-fill');
  readonly barThreshold = $('bar-threshold');
  readonly conf = $('conf');
  readonly top3 = [...$('top3').querySelectorAll('li')].map((li) => ({
    w: li.querySelector('.w') as HTMLElement,
    p: li.querySelector('.p') as HTMLElement,
  }));
  readonly chipFps = $('chip-fps');
  readonly chipModel = $('chip-model');
  readonly chipHands = $('chip-hands');
  readonly sentence = $('sentence');
  private toastTimer = 0;
  private lastFps = -1;
  private handsOn: boolean | null = null;
  private idle = false;

  constructor(private readonly labels: string[]) {}

  setThreshold(t: number): void {
    this.barThreshold.style.left = `${t * 100}%`;
  }

  setModelState(state: 'loading' | 'ready' | 'error', text: string): void {
    this.chipModel.dataset.state = state;
    this.chipModel.textContent = `Model: ${text}`;
  }

  setFps(fps: number): void {
    const v = Math.round(fps);
    if (v === this.lastFps) return;
    this.lastFps = v;
    this.chipFps.textContent = `${v} FPS`;
  }

  setHands(on: boolean): void {
    if (on === this.handsOn) return;
    this.handsOn = on;
    this.chipHands.dataset.state = on ? 'on' : 'off';
    this.chipHands.textContent = on ? 'Hands: yes' : 'Hands: no';
  }

  /** pNone: probability of "not a sign" when it beat every word, else null. */
  showPrediction(top: Guess[], threshold: number, pNone: number | null = null): void {
    this.idle = false;
    const p = pNone ?? top[0].p;
    this.guess.classList.toggle('idle', pNone !== null);
    this.guess.textContent = pNone !== null ? 'Not a sign' : (this.labels[top[0].idx] ?? '—');
    this.barFill.style.width = `${(p * 100).toFixed(1)}%`;
    this.barFill.classList.toggle('ok', pNone === null && p > threshold);
    this.conf.textContent = `${Math.round(p * 100)}%`;
    for (let i = 0; i < 3; i++) {
      this.top3[i].w.textContent = this.labels[top[i].idx] ?? '—';
      this.top3[i].p.textContent = `${(top[i].p * 100).toFixed(0)}%`;
    }
  }

  showIdle(text: string): void {
    if (this.idle && this.guess.textContent === text) return;
    this.idle = true;
    this.guess.classList.add('idle');
    this.guess.textContent = text;
    this.barFill.style.width = '0';
    this.barFill.classList.remove('ok');
    this.conf.textContent = '0%';
    for (const row of this.top3) {
      row.w.textContent = '—';
      row.p.textContent = '';
    }
  }

  /** Sign chips (tap one for the model's other guesses), the English sentence under them, and a
   *  dotted underline on signs that do not fit their place. onFix(i, word) replaces sign i. */
  renderSentence(signs: readonly SignWord[], animateLast: boolean, english: string,
    misfit: readonly boolean[], onFix: (i: number, word: string) => void): void {
    this.closeAlts();
    this.sentence.replaceChildren();
    const en = $('english');
    en.hidden = signs.length === 0;
    if (signs.length === 0) {
      const p = document.createElement('span');
      p.className = 'placeholder';
      p.textContent = 'Recognized words appear here.';
      this.sentence.append(p);
      return;
    }
    signs.forEach((s, i) => {
      const chip = document.createElement('button');
      chip.className = 'word-chip' + (animateLast && i === signs.length - 1 ? ' new' : '') +
        (misfit[i] ? ' misfit' : '');
      chip.textContent = s.word;
      chip.title = misfit[i] ? 'This sign may be misread: tap to fix' : 'Tap to fix';
      chip.setAttribute('aria-haspopup', 'menu');
      chip.setAttribute('aria-expanded', 'false');
      chip.addEventListener('click', (e) => {
        e.stopPropagation();
        this.openAlts(chip, s, (w) => onFix(i, w));
      });
      this.sentence.append(chip);
    });
    en.textContent = english;
    if (misfit.some(Boolean)) {
      const h = document.createElement('span');
      h.className = 'hint';
      h.textContent = 'Underlined signs may be misread: tap one to fix it.';
      en.append(h);
    }
  }

  private openAlts(chip: HTMLElement, s: SignWord, pick: (word: string) => void): void {
    const menu = $('alts');
    const wasOpen = chip.getAttribute('aria-expanded') === 'true';
    this.closeAlts();
    if (wasOpen) return;
    const label = document.createElement('span');
    label.className = 'label';
    label.textContent = s.alts.length ? 'Did you mean' : 'No other guesses';
    menu.replaceChildren(label);
    for (const w of s.alts) {
      const b = document.createElement('button');
      b.setAttribute('role', 'menuitem');
      b.textContent = w;
      b.addEventListener('click', (e) => {
        e.stopPropagation();
        pick(w);
      });
      menu.append(b);
    }
    menu.style.left = `${chip.offsetLeft}px`;
    menu.style.top = `${chip.offsetTop + chip.offsetHeight}px`;
    menu.hidden = false;
    chip.setAttribute('aria-expanded', 'true');
    (menu.querySelector('button') as HTMLElement | null)?.focus();
    const close = (e: Event) => {
      if (e instanceof KeyboardEvent && e.key !== 'Escape') return;
      this.closeAlts();
      if (e instanceof KeyboardEvent) chip.focus();
    };
    this.altsCleanup = () => {
      document.removeEventListener('click', close);
      document.removeEventListener('keydown', close);
      chip.setAttribute('aria-expanded', 'false');
    };
    document.addEventListener('click', close);
    document.addEventListener('keydown', close);
  }

  private altsCleanup: (() => void) | null = null;

  private closeAlts(): void {
    $('alts').hidden = true;
    this.altsCleanup?.();
    this.altsCleanup = null;
  }

  toast(msg: string): void {
    const t = $('toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(this.toastTimer);
    this.toastTimer = window.setTimeout(() => t.classList.remove('show'), 2200);
  }
}

// ---------------- loading screen ----------------
export function setLoading(received: number, total: number, text?: string): void {
  $('progress-fill').style.width = `${total ? Math.min(100, (100 * received) / total) : 0}%`;
  $('loading-text').textContent =
    text ?? `Downloading models… ${(received / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB`;
}

export function loadingError(msg: string): void {
  $('loading').classList.add('error');
  $('loading-title').textContent = 'Could not load the app';
  $('loading-text').textContent = msg;
  $('btn-retry').hidden = false;
}

export function hideLoading(): void {
  $('loading').hidden = true;
}

// ---------------- views ----------------
const VIEWS = ['recognize', 'practice', 'words', 'about'] as const;
export type View = (typeof VIEWS)[number];

export function currentView(): View {
  const v = location.hash.replace(/^#\/?/, '') || 'recognize';
  return (VIEWS as readonly string[]).includes(v) ? (v as View) : 'recognize';
}

export function showView(view: View): void {
  const camView = view === 'recognize' || view === 'practice';
  $('view-recognize').hidden = !camView;
  $('view-words').hidden = view !== 'words';
  $('view-about').hidden = view !== 'about';
  $('practice').hidden = view !== 'practice';
  $('strip').hidden = view === 'practice';
  document.querySelectorAll<HTMLAnchorElement>('.nav a').forEach((a) => {
    if (a.dataset.view === view) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
}

export function buildWordList(labels: string[]): void {
  const list = $('word-list');
  const count = $('word-count');
  const sorted = [...labels].sort((a, b) => a.localeCompare(b));
  const items = sorted.map((w) => {
    const li = document.createElement('li');
    li.textContent = w;
    list.append(li);
    return { w, li };
  });
  const filter = (q: string) => {
    const s = q.trim().toLowerCase();
    let n = 0;
    for (const it of items) {
      const show = it.w.toLowerCase().includes(s);
      it.li.hidden = !show;
      if (show) n++;
    }
    count.textContent = !s ? `${labels.length} words`
      : n ? `${n} of ${labels.length} words`
      : `No supported word contains “${q.trim()}”.`;
  };
  $<HTMLInputElement>('word-search').addEventListener('input', (e) => filter((e.target as HTMLInputElement).value));
  filter('');
}
