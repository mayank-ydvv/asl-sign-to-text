// Video sources: the webcam or a local video file, with a per-frame callback
// (requestVideoFrameCallback, with a requestAnimationFrame fallback). Frames are never mirrored
// here; only the webcam display is (CSS).

export type FrameCallback = (video: HTMLVideoElement, timestampMs: number) => void;

export class CameraError extends Error {}

export type SourceKind = 'camera' | 'file';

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
  private fileEndedCb: (() => void) | null = null;
  private fileUrl: string | null = null;
  private lastTime = -1;
  private vfcHandle = 0;
  private rafHandle = 0;
  /** Bumped by stop(): a start that awaited across a stop (or another start) gives up. */
  private session = 0;
  /** What is playing: the webcam, a video file, or nothing. */
  kind: SourceKind | null = null;

  constructor(video: HTMLVideoElement) {
    this.video = video;
    video.muted = true;
    video.playsInline = true;
    video.addEventListener('ended', () => {
      if (this.kind !== 'file' || !this.running) return;
      this.stop();
      this.fileEndedCb?.();
    });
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

  /** Called when a video file has played to the end. */
  onFileEnded(cb: () => void): void {
    this.fileEndedCb = cb;
  }

  /**
   * Play a local video file (once, at normal speed) instead of the webcam.
   * Resolves false if another start or a stop happened meanwhile.
   */
  async startFile(file: Blob): Promise<boolean> {
    this.stop();
    const session = this.session;
    this.fileUrl = URL.createObjectURL(file);
    this.video.loop = false;
    this.video.src = this.fileUrl;
    try {
      await this.video.play();
    } catch (e) {
      if (session !== this.session) return false;
      this.stop();
      const unsupported = e instanceof DOMException && e.name === 'NotSupportedError';
      throw new CameraError(unsupported
        ? 'This browser cannot play that video format. Try an MP4 (H.264) or WebM file.'
        : `The video could not be played (${e instanceof Error ? e.message : String(e)}).`);
    }
    if (session !== this.session) return false;
    this.begin('file');
    return true;
  }

  /** Resume a video file that the browser paused (it pauses muted video in background tabs). */
  resumeFile(): void {
    if (this.kind === 'file' && this.running && this.video.paused && !this.video.ended) {
      this.video.play().catch(() => undefined);
    }
  }

  /** Start the webcam. Resolves false if another start or a stop happened meanwhile. */
  async start(deviceId?: string): Promise<boolean> {
    this.stop();
    const session = this.session;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new CameraError('This browser cannot access the camera (it needs HTTPS or localhost).');
    }
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: 'user' }),
        },
      });
    } catch (e) {
      if (session !== this.session) return false;
      const name = e instanceof DOMException ? e.name : '';
      throw new CameraError(MESSAGES[name] ?? `Could not start the camera (${String(e)}).`);
    }
    if (session !== this.session) {
      stream.getTracks().forEach((t) => t.stop()); // superseded while the permission prompt was up
      return false;
    }
    this.stream = stream;
    for (const track of this.stream.getVideoTracks()) {
      track.addEventListener('ended', () => {
        if (!this.running) return;
        this.stop();
        this.endedCb?.();
      });
    }
    this.video.srcObject = this.stream;
    try {
      await this.video.play();
    } catch (e) {
      if (session !== this.session) return false;
      this.stop(); // don't leave the camera (and its light) on
      throw new CameraError(`The camera could not be started (${e instanceof Error ? e.message : String(e)}).`);
    }
    if (session !== this.session) return false;
    this.begin('camera');
    return true;
  }

  stop(): void {
    this.session++;
    this.running = false;
    this.kind = null;
    // A pending callback would otherwise fire on the next session's first frame and start a
    // second frame loop (every frame processed twice after a restart).
    if (this.vfcHandle) this.video.cancelVideoFrameCallback(this.vfcHandle);
    if (this.rafHandle) cancelAnimationFrame(this.rafHandle);
    this.vfcHandle = this.rafHandle = 0;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
    if (this.fileUrl) {
      this.video.pause();
      this.video.removeAttribute('src');
      this.video.load();
      URL.revokeObjectURL(this.fileUrl);
      this.fileUrl = null;
    }
  }

  private begin(kind: SourceKind): void {
    this.kind = kind;
    this.running = true;
    this.lastTime = -1;
    this.schedule();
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
      this.vfcHandle = this.video.requestVideoFrameCallback(this.tickVfc);
    } else {
      this.rafHandle = requestAnimationFrame(this.tickRaf);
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
