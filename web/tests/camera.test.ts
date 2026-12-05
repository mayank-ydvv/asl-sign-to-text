import { beforeAll, describe, expect, it } from 'vitest';
import { Camera, CameraError } from '../src/camera';

/** Minimal stand-in for HTMLVideoElement: frames are "presented" by calling present(). */
class FakeVideo {
  muted = false;
  playsInline = false;
  loop = true;
  src = '';
  srcObject: unknown = null;
  private next = 1;
  private pending = new Map<number, (now: number) => void>();
  addEventListener(): void {}
  removeAttribute(): void {}
  load(): void {}
  pause(): void {}
  async play(): Promise<void> {}
  requestVideoFrameCallback(cb: (now: number) => void): number {
    this.pending.set(this.next, cb);
    return this.next++;
  }
  cancelVideoFrameCallback(h: number): void {
    this.pending.delete(h);
  }
  present(now: number): void {
    const cbs = [...this.pending.values()];
    this.pending.clear();
    cbs.forEach((cb) => cb(now));
  }
}

const fakeStream = () => {
  const track = { stopped: false, stop() { this.stopped = true; }, addEventListener() {},
    getSettings: () => ({ deviceId: 'cam' }) };
  return { track, getTracks: () => [track], getVideoTracks: () => [track] };
};

/** getUserMedia for the next call; tests replace it to delay or reject. */
let getUserMedia: () => Promise<unknown> = async () => fakeStream();

beforeAll(() => {
  Object.defineProperty(globalThis, 'navigator', {
    value: { mediaDevices: { getUserMedia: () => getUserMedia() } },
    configurable: true,
  });
});

describe('Camera frame loop', () => {
  it('runs one frame loop per session, also after stop and restart', async () => {
    const video = new FakeVideo();
    const cam = new Camera(video as unknown as HTMLVideoElement);
    let calls = 0;
    cam.onFrame(() => calls++);

    await cam.start();
    video.present(1);
    video.present(2);
    expect(calls).toBe(2);

    cam.stop();
    await cam.start();
    calls = 0;
    video.present(3);
    video.present(4);
    expect(calls).toBe(2); // was 4 before stop() cancelled the pending callback
  });

  it('reports the source kind and stops cleanly', async () => {
    const video = new FakeVideo();
    const cam = new Camera(video as unknown as HTMLVideoElement);
    await cam.startFile(new Blob(['x']));
    expect(cam.kind).toBe('file');
    expect(cam.active).toBe(true);
    cam.stop();
    expect(cam.kind).toBe(null);
    expect(cam.active).toBe(false);
  });

  it('a video opened while the camera permission prompt is up wins, with one frame loop', async () => {
    const video = new FakeVideo();
    const cam = new Camera(video as unknown as HTMLVideoElement);
    let calls = 0;
    cam.onFrame(() => calls++);
    const stream = fakeStream();
    let grant: (s: unknown) => void = () => undefined;
    getUserMedia = () => new Promise((r) => { grant = r; });

    const camStart = cam.start();
    expect(await cam.startFile(new Blob(['x']))).toBe(true);
    grant(stream); // the user allows the camera after the video already started
    expect(await camStart).toBe(false);

    expect(cam.kind).toBe('file');
    expect(stream.track.stopped).toBe(true); // the late camera stream is not left running
    expect(video.srcObject).toBe(null);
    video.present(1);
    expect(calls).toBe(1);
    getUserMedia = async () => fakeStream();
  });

  it('a stop during the permission prompt leaves the camera off', async () => {
    const video = new FakeVideo();
    const cam = new Camera(video as unknown as HTMLVideoElement);
    const stream = fakeStream();
    let grant: (s: unknown) => void = () => undefined;
    getUserMedia = () => new Promise((r) => { grant = r; });
    const camStart = cam.start();
    cam.stop();
    grant(stream);
    expect(await camStart).toBe(false);
    expect(cam.active).toBe(false);
    expect(stream.track.stopped).toBe(true);
    getUserMedia = async () => fakeStream();
  });

  it('turns getUserMedia errors into readable messages', async () => {
    const cam = new Camera(new FakeVideo() as unknown as HTMLVideoElement);
    const cases: [string, RegExp][] = [
      ['NotAllowedError', /permission was denied/],
      ['NotFoundError', /No camera was found/],
      ['NotReadableError', /in use by another app/],
      ['OverconstrainedError', /not available/],
    ];
    for (const [name, msg] of cases) {
      getUserMedia = async () => { throw new DOMException('x', name); };
      const err = await cam.start().catch((e: unknown) => e);
      expect(err).toBeInstanceOf(CameraError);
      expect((err as Error).message).toMatch(msg);
    }
    getUserMedia = async () => fakeStream();
  });
});
