import { beforeAll, describe, expect, it } from 'vitest';
import { Camera } from '../src/camera';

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
  const track = { stop() {}, addEventListener() {}, getSettings: () => ({ deviceId: 'cam' }) };
  return { getTracks: () => [track], getVideoTracks: () => [track] };
};

beforeAll(() => {
  Object.defineProperty(globalThis, 'navigator', {
    value: { mediaDevices: { getUserMedia: async () => fakeStream() } },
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
});
