// Webcam access: start/stop, camera list, per-frame callback (requestVideoFrameCallback, with a
// requestAnimationFrame fallback). Frames are never mirrored here; only the display is (CSS).

export type FrameCallback = (video: HTMLVideoElement, timestampMs: number) => void;

export class CameraError extends Error {}

const MESSAGES: Record<string, string> = {
  NotAllowedError: 'Camera permission was denied. Allow camera access in the browser settings and try again.',
  SecurityError: 'The camera needs HTTPS or localhost.',
  NotFoundError: 'No camera was found. Connect a camera and try again.',
  OverconstrainedError: 'The selected camera is not available. Pick another camera in Settings.',
  NotReadableError: 'The camera is in use by another app or tab. Close it and try again.',
  AbortError: 'The camera could not be started. Try again.',
};

export class Camera {
  readonly video: HTMLVideoElement;
  private stream: MediaStream | null = null;
  private running = false;
  private frameCb: FrameCallback | null = null;
  private endedCb: (() => void) | null = null;
  private lastTime = -1;

  constructor(video: HTMLVideoElement) {
    this.video = video;
    video.muted = true;
    video.playsInline = true;
  }

  get active(): boolean {
    return this.running;
  }

  onFrame(cb: FrameCallback): void {
    this.frameCb = cb;
  }

  /** Called when the camera stops on its own (unplugged, revoked). */
  onEnded(cb: () => void): void {
    this.endedCb = cb;
  }

  async start(deviceId?: string): Promise<void> {
    this.stop();
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new CameraError('This browser cannot access the camera (it needs HTTPS or localhost).');
    }
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: 'user' }),
        },
      });
    } catch (e) {
      const name = e instanceof DOMException ? e.name : '';
      throw new CameraError(MESSAGES[name] ?? `Could not start the camera (${String(e)}).`);
    }
    for (const track of this.stream.getVideoTracks()) {
      track.addEventListener('ended', () => {
        if (!this.running) return;
        this.stop();
        this.endedCb?.();
      });
    }
    this.video.srcObject = this.stream;
    await this.video.play();
    this.running = true;
    this.lastTime = -1;
    this.schedule();
  }

  stop(): void {
    this.running = false;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
  }

  /** The deviceId of the camera in use, if any. */
  get deviceId(): string | undefined {
    return this.stream?.getVideoTracks()[0]?.getSettings().deviceId;
  }

  static async list(): Promise<MediaDeviceInfo[]> {
    if (!navigator.mediaDevices?.enumerateDevices) return [];
    const all = await navigator.mediaDevices.enumerateDevices();
    return all.filter((d) => d.kind === 'videoinput');
  }

  private schedule(): void {
    if (!this.running) return;
    if ('requestVideoFrameCallback' in this.video) {
      this.video.requestVideoFrameCallback(this.tickVfc);
    } else {
      requestAnimationFrame(this.tickRaf);
    }
  }

  private readonly tickVfc = (now: number): void => {
    if (!this.running) return;
    this.frameCb?.(this.video, now);
    this.schedule();
  };

  private readonly tickRaf = (now: number): void => {
    if (!this.running) return;
    const t = this.video.currentTime;
    if (t !== this.lastTime && this.video.readyState >= 2) {
      this.lastTime = t;
      this.frameCb?.(this.video, now);
    }
    this.schedule();
  };
}
