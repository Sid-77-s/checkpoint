import type {
  BackendAnchorMode,
  BackendHardwareState,
  BackendVisionState,
  BackendVisualOpportunity,
  Gesture,
  MirrorTheme,
} from '../types/mirror.js';

export type WebAnchorMode = BackendAnchorMode;

export interface WebVisionStatus {
  cameraActive: boolean;
  cameraLabel: string;
  anchorMode: BackendAnchorMode;
  pointingSpot: [number, number];
  deviceId: string | null;
}

export interface WebVisionEngineCallbacks {
  onVisionState?: (vision: BackendVisionState) => void;
  onHardwareState?: (hardware: BackendHardwareState) => void;
  onPointSelect?: (nx: number, ny: number) => void;
  onToast?: (message: string, level: 'info' | 'warn' | 'error') => void;
}

export interface WebVisionEngineOptions {
  tauSeconds?: number;
  autoStart?: boolean;
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0.5;
  return Math.max(0, Math.min(1, value));
}

export function clampNormalizedSpot(value: number): number {
  if (!Number.isFinite(value)) return 0.5;
  return Number(Math.max(0.05, Math.min(0.95, value)).toFixed(4));
}

function makeCenteredBbox(
  cx: number,
  cy: number,
  width: number,
  height: number
): [number, number, number, number] {
  const halfW = width * 0.5;
  const halfH = height * 0.5;
  const x1 = Math.max(0, Math.min(1 - width, cx - halfW));
  const y1 = Math.max(0, Math.min(1 - height, cy - halfH));
  const x2 = Math.min(1, x1 + width);
  const y2 = Math.min(1, y1 + height);
  return [x1, y1, x2, y2];
}

function nowMs(): number {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

/**
 * Critically damped exponential smoother for VisualOpportunity bounding boxes.
 * Mirrors Python `_DisplayOpportunitySmoother(tau=0.055)` at 60 FPS display cadence.
 */
export class OpportunitySmoother {
  private readonly tau: number;
  private smoothedBbox: [number, number, number, number] | null = null;
  private lastTsSec: number | null = null;

  constructor(tauSeconds = 0.055) {
    this.tau = Math.max(0.005, tauSeconds);
  }

  reset(): void {
    this.smoothedBbox = null;
    this.lastTsSec = null;
  }

  getSmoothedBbox(): [number, number, number, number] | null {
    return this.smoothedBbox ? [...this.smoothedBbox] as [number, number, number, number] : null;
  }

  smooth(
    opp: BackendVisualOpportunity | null,
    timestampSec?: number,
    forceSnap = false
  ): BackendVisualOpportunity | null {
    if (!opp || !opp.available || !opp.bbox) {
      this.reset();
      return opp;
    }

    const ts =
      typeof timestampSec === 'number' && Number.isFinite(timestampSec)
        ? timestampSec
        : nowMs() / 1000;

    const target: [number, number, number, number] = [
      clamp01(opp.bbox[0]),
      clamp01(opp.bbox[1]),
      clamp01(opp.bbox[2]),
      clamp01(opp.bbox[3]),
    ];

    if (forceSnap || this.smoothedBbox === null || this.lastTsSec === null) {
      this.smoothedBbox = target;
      this.lastTsSec = ts;
      return {
        ...opp,
        bbox: [...target],
        center: [(target[0] + target[2]) * 0.5, (target[1] + target[3]) * 0.5],
      };
    }

    const dt = Math.max(0, Math.min(0.1, ts - this.lastTsSec));
    const alpha = dt > 0 ? 1 - Math.exp(-dt / this.tau) : 0.35;
    const prev = this.smoothedBbox;
    const next: [number, number, number, number] = [
      prev[0] + alpha * (target[0] - prev[0]),
      prev[1] + alpha * (target[1] - prev[1]),
      prev[2] + alpha * (target[2] - prev[2]),
      prev[3] + alpha * (target[3] - prev[3]),
    ];

    this.smoothedBbox = next;
    this.lastTsSec = ts;

    return {
      ...opp,
      bbox: [...next],
      center: [(next[0] + next[2]) * 0.5, (next[1] + next[3]) * 0.5],
    };
  }
}

export class WebVisionEngine {
  private container: HTMLElement;
  readonly canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D | null = null;
  private video: HTMLVideoElement | null = null;
  private stream: MediaStream | null = null;

  private analysisCanvas: HTMLCanvasElement | null = null;
  private analysisCtx: CanvasRenderingContext2D | null = null;
  private prevLuma: Uint8Array | null = null;
  private lastAnalysisMs = 0;
  private motionCentroid: [number, number] | null = null;
  private motionStrength = 0;

  private callbacks: WebVisionEngineCallbacks;
  private smoother: OpportunitySmoother;

  private theme: MirrorTheme = 'daylight';
  private anchorMode: BackendAnchorMode = 'auto';
  private pointingSpot: [number, number] = [0.68, 0.44];
  private activeConcept: string | null = null;
  private cameraEnabled = true;
  private cameraActive = false;
  private cameraLabel = 'Camera Standby';
  private selectedDeviceId: string | null = null;
  private micActive = false;
  private micLabel = 'Mic Standby';

  private visionSeq = 0;
  private frameId = 0;
  private leftHandGesture: Gesture | string = 'none';
  private rightHandGesture: Gesture | string = 'none';
  private injectedVision: Partial<BackendVisionState> | null = null;
  private latestVision: BackendVisionState;

  private cssWidth = 640;
  private cssHeight = 400;
  private rafId: number | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private disposed = false;
  private cameraStarting: Promise<boolean> | null = null;
  private lastEmittedVisionMs = 0;

  private pointerDownPos: { x: number; y: number } | null = null;

  private readonly handlePointerDown = (ev: PointerEvent) => {
    if (ev.button !== 0) return;
    this.pointerDownPos = { x: ev.clientX, y: ev.clientY };
  };

  private readonly handlePointerUp = (ev: PointerEvent) => {
    if (!this.pointerDownPos) return;
    const dx = ev.clientX - this.pointerDownPos.x;
    const dy = ev.clientY - this.pointerDownPos.y;
    this.pointerDownPos = null;
    if (Math.hypot(dx, dy) >= 6) return;

    const coords = this.mapClientToNormalized(ev.clientX, ev.clientY);
    if (!coords) return;
    const [nx, ny] = coords;
    this.setAnchorMode('pointing', nx, ny);
    this.callbacks.onPointSelect?.(nx, ny);
  };

  constructor(
    container: HTMLElement,
    callbacks: WebVisionEngineCallbacks = {},
    options: WebVisionEngineOptions = {}
  ) {
    this.container = container;
    this.callbacks = callbacks;
    this.smoother = new OpportunitySmoother(options.tauSeconds ?? 0.055);

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'mirror-feed-canvas';
    this.canvas.setAttribute('aria-label', 'Public Web Mirror Camera Canvas');
    this.canvas.addEventListener('pointerdown', this.handlePointerDown);
    this.canvas.addEventListener('pointerup', this.handlePointerUp);

    if (typeof this.canvas.getContext === 'function') {
      try {
        this.ctx = this.canvas.getContext('2d');
      } catch {
        this.ctx = null;
      }
    }

    this.container.appendChild(this.canvas);

    this.latestVision = this.computeNextVisionState(nowMs() / 1000, true);
    this.resize();

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.resize());
      this.resizeObserver.observe(this.container);
    }

    this.startLoop();

    if (options.autoStart) {
      void this.start();
    }
  }

  async start(): Promise<boolean> {
    if (this.disposed) return false;
    if (!this.cameraEnabled) {
      this.cameraActive = false;
      this.cameraLabel = 'Camera Paused';
      this.emitHardwareState();
      return false;
    }
    return this.acquireCameraStream();
  }

  setTheme(theme: MirrorTheme): void {
    this.theme = theme;
  }

  setActiveConcept(concept: string | null): void {
    this.activeConcept = concept?.trim() || null;
  }

  getAnchorMode(): BackendAnchorMode {
    return this.anchorMode;
  }

  getStatus(): WebVisionStatus {
    return {
      cameraActive: this.cameraActive,
      cameraLabel: this.cameraLabel,
      anchorMode: this.anchorMode,
      pointingSpot: [...this.pointingSpot],
      deviceId: this.selectedDeviceId,
    };
  }

  getLatestVisionState(): BackendVisionState {
    return this.latestVision;
  }

  setHardwareMicInfo(micActive: boolean, micLabel: string): void {
    this.micActive = micActive;
    this.micLabel = micLabel;
  }

  setAnchorMode(mode: BackendAnchorMode, nx?: number, ny?: number): void {
    this.anchorMode = mode;
    this.injectedVision = null;
    if (typeof nx === 'number' && Number.isFinite(nx) && typeof ny === 'number' && Number.isFinite(ny)) {
      this.pointingSpot = [clampNormalizedSpot(nx), clampNormalizedSpot(ny)];
    } else if (mode === 'desk') {
      this.pointingSpot = [0.5, 0.72];
    }

    this.leftHandGesture = mode === 'hand' ? 'raised_hand' : 'none';
    this.rightHandGesture = mode === 'pointing' ? 'pointing' : 'none';

    const next = this.computeNextVisionState(nowMs() / 1000, true);
    this.latestVision = next;
    this.callbacks.onVisionState?.(next);
  }

  injectVisionState(partial: Partial<BackendVisionState>, forceSnap = true): BackendVisionState {
    if (partial.anchor_mode) {
      this.anchorMode = partial.anchor_mode;
    }
    if (Array.isArray(partial.pointing_spot) && partial.pointing_spot.length === 2) {
      this.pointingSpot = [
        clampNormalizedSpot(partial.pointing_spot[0]),
        clampNormalizedSpot(partial.pointing_spot[1]),
      ];
    }
    if (partial.left_hand_gesture !== undefined) {
      this.leftHandGesture = partial.left_hand_gesture;
    }
    if (partial.right_hand_gesture !== undefined) {
      this.rightHandGesture = partial.right_hand_gesture;
    }

    this.injectedVision = {
      ...partial,
      visual_opportunity: partial.visual_opportunity
        ? { ...partial.visual_opportunity }
        : undefined,
    };

    const next = this.computeNextVisionState(nowMs() / 1000, forceSnap);
    this.latestVision = next;
    this.callbacks.onVisionState?.(next);
    return next;
  }

  async setCameraEnabled(enabled: boolean): Promise<void> {
    this.cameraEnabled = Boolean(enabled);
    if (!this.cameraEnabled) {
      this.stopStream();
      this.cameraActive = false;
      this.cameraLabel = 'Camera Paused';
      this.emitHardwareState();
      return;
    }
    await this.acquireCameraStream();
  }

  async setVideoDevice(deviceId: string | null): Promise<void> {
    this.selectedDeviceId = deviceId?.trim() || null;
    if (this.cameraEnabled && !this.disposed) {
      this.stopStream();
      await this.acquireCameraStream();
    }
  }

  resize(): void {
    const rect =
      typeof this.container.getBoundingClientRect === 'function'
        ? this.container.getBoundingClientRect()
        : { width: 640, height: 400 };
    const w = Math.max(240, Math.round(rect.width || 640));
    const h = Math.max(180, Math.round(rect.height || 400));
    const dpr =
      typeof window !== 'undefined' && typeof window.devicePixelRatio === 'number'
        ? Math.min(2, window.devicePixelRatio || 1)
        : 1;

    this.cssWidth = w;
    this.cssHeight = h;

    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    if (this.ctx && typeof this.ctx.setTransform === 'function') {
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
  }

  async drawCompositeTo(
    targetCtx: CanvasRenderingContext2D,
    width: number,
    height: number
  ): Promise<void> {
    const isDark = this.theme === 'chalkboard';
    targetCtx.save();
    targetCtx.fillStyle = isDark ? '#111113' : '#ffffff';
    targetCtx.fillRect(0, 0, width, height);

    if (this.video && this.cameraActive && this.video.readyState >= 2 && this.video.videoWidth > 0) {
      this.drawMirroredVideoCover(targetCtx, this.video, this.video.videoWidth, this.video.videoHeight, width, height);
    } else if (this.canvas.width > 0 && this.canvas.height > 0) {
      try {
        targetCtx.drawImage(this.canvas, 0, 0, width, height);
      } catch {
        this.renderStandbyBackground(targetCtx, width, height);
      }
    } else {
      this.renderStandbyBackground(targetCtx, width, height);
    }
    targetCtx.restore();
  }

  destroy(): void {
    this.disposed = true;
    if (this.rafId !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    this.canvas.removeEventListener('pointerdown', this.handlePointerDown);
    this.canvas.removeEventListener('pointerup', this.handlePointerUp);
    this.stopStream();
    if (this.video) {
      this.video.srcObject = null;
      this.video = null;
    }
    this.canvas.remove();
  }

  private async acquireCameraStream(): Promise<boolean> {
    if (this.disposed) return false;
    if (this.cameraStarting) {
      return this.cameraStarting;
    }

    const run = (async (): Promise<boolean> => {
      const mediaDevices =
        typeof navigator !== 'undefined' ? navigator.mediaDevices : undefined;
      if (!mediaDevices || typeof mediaDevices.getUserMedia !== 'function') {
        this.cameraActive = false;
        this.cameraLabel = 'Camera Standby';
        this.emitHardwareState();
        this.callbacks.onToast?.('Browser camera API unavailable; running in Camera Standby.', 'info');
        return false;
      }

      const videoConstraints: MediaTrackConstraints = {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: 'user',
      };
      if (this.selectedDeviceId) {
        videoConstraints.deviceId = { exact: this.selectedDeviceId };
      }

      try {
        const stream = await mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false,
        });

        if (this.disposed || !this.cameraEnabled) {
          for (const track of stream.getTracks()) {
            track.stop();
          }
          return false;
        }

        this.stopStream();
        this.stream = stream;

        const videoTrack = stream.getVideoTracks()[0];
        this.cameraLabel = videoTrack?.label?.trim() || 'Browser Camera';
        this.cameraActive = true;

        if (!this.video && typeof document !== 'undefined') {
          this.video = document.createElement('video');
          this.video.muted = true;
          this.video.playsInline = true;
          this.video.autoplay = true;
        }
        if (this.video) {
          this.video.srcObject = stream;
          if (typeof this.video.play === 'function') {
            try {
              await this.video.play();
            } catch {
              // Autoplay fallback handled smoothly
            }
          }
        }

        this.emitHardwareState();
        return true;
      } catch {
        this.stopStream();
        this.cameraActive = false;
        this.cameraLabel = 'Camera Standby';
        this.emitHardwareState();
        this.callbacks.onToast?.('Camera permission denied or unavailable; using Camera Standby.', 'warn');
        return false;
      }
    })();

    this.cameraStarting = run;
    try {
      return await run;
    } finally {
      this.cameraStarting = null;
    }
  }

  private stopStream(): void {
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        try {
          track.stop();
        } catch {
          // Ignore track cleanup errors
        }
      }
      this.stream = null;
    }
    if (this.video) {
      this.video.srcObject = null;
    }
    this.prevLuma = null;
    this.motionCentroid = null;
    this.motionStrength = 0;
  }

  private emitHardwareState(): void {
    this.callbacks.onHardwareState?.({
      camera_active: this.cameraActive,
      camera_label: this.cameraLabel,
      mic_active: this.micActive,
      mic_label: this.micLabel,
    });
  }

  private startLoop(): void {
    if (typeof requestAnimationFrame !== 'function') {
      return;
    }
    const tick = () => {
      if (this.disposed) return;
      const tMs = nowMs();
      this.updateMotionTracking(tMs);
      this.renderCanvasFrame();

      const nextVision = this.computeNextVisionState(tMs / 1000, false);
      const changed =
        nextVision.anchor_mode !== this.latestVision.anchor_mode ||
        nextVision.visual_opportunity.available !== this.latestVision.visual_opportunity.available ||
        nextVision.visual_opportunity.type !== this.latestVision.visual_opportunity.type ||
        this.bboxDelta(nextVision.visual_opportunity.bbox, this.latestVision.visual_opportunity.bbox) > 0.0005;

      this.latestVision = nextVision;
      if (changed || tMs - this.lastEmittedVisionMs >= 33) {
        this.lastEmittedVisionMs = tMs;
        this.callbacks.onVisionState?.(nextVision);
      }

      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private bboxDelta(
    a: [number, number, number, number] | null | undefined,
    b: [number, number, number, number] | null | undefined
  ): number {
    if (!a && !b) return 0;
    if (!a || !b) return 1;
    return Math.max(
      Math.abs(a[0] - b[0]),
      Math.abs(a[1] - b[1]),
      Math.abs(a[2] - b[2]),
      Math.abs(a[3] - b[3])
    );
  }

  private updateMotionTracking(tMs: number): void {
    if (!this.video || !this.cameraActive || this.video.readyState < 2 || this.video.videoWidth <= 0) {
      this.motionStrength = 0;
      return;
    }
    if (tMs - this.lastAnalysisMs < 66) return;
    this.lastAnalysisMs = tMs;

    if (!this.analysisCanvas && typeof document !== 'undefined') {
      this.analysisCanvas = document.createElement('canvas');
      this.analysisCanvas.width = 64;
      this.analysisCanvas.height = 40;
      if (typeof this.analysisCanvas.getContext === 'function') {
        this.analysisCtx = this.analysisCanvas.getContext('2d', { willReadFrequently: true });
      }
    }
    if (!this.analysisCtx || !this.analysisCanvas) return;

    const w = this.analysisCanvas.width;
    const h = this.analysisCanvas.height;
    this.analysisCtx.save();
    this.analysisCtx.translate(w, 0);
    this.analysisCtx.scale(-1, 1);
    this.analysisCtx.drawImage(this.video, 0, 0, w, h);
    this.analysisCtx.restore();

    const img = this.analysisCtx.getImageData(0, 0, w, h);
    const data = img.data;
    const curr = new Uint8Array(w * h);

    let sumWeight = 0;
    let sumX = 0;
    let sumY = 0;

    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const idx = y * w + x;
        const p = idx * 4;
        const r = data[p];
        const g = data[p + 1];
        const b = data[p + 2];
        const luma = (r * 77 + g * 150 + b * 29) >> 8;
        curr[idx] = luma;

        if (this.prevLuma) {
          const diff = Math.abs(luma - this.prevLuma[idx]);
          if (diff > 18) {
            // Boost warm skin-like pixels slightly to favor hand/face motion
            const isSkin = r > 75 && g > 40 && b > 20 && r > g && r > b && r - g > 12;
            const weight = diff * (isSkin ? 1.6 : 1.0);
            sumWeight += weight;
            sumX += (x / w) * weight;
            sumY += (y / h) * weight;
          }
        }
      }
    }

    this.prevLuma = curr;

    if (sumWeight > 1200) {
      const cx = Math.max(0.18, Math.min(0.82, sumX / sumWeight));
      const cy = Math.max(0.20, Math.min(0.80, sumY / sumWeight));
      if (this.motionCentroid) {
        this.motionCentroid = [
          this.motionCentroid[0] * 0.72 + cx * 0.28,
          this.motionCentroid[1] * 0.72 + cy * 0.28,
        ];
      } else {
        this.motionCentroid = [cx, cy];
      }
      this.motionStrength = Math.min(1, sumWeight / 12000);
    } else {
      this.motionStrength *= 0.85;
      if (this.motionStrength < 0.08) {
        this.motionCentroid = null;
      }
    }
  }

  private computeTargetOpportunity(): BackendVisualOpportunity {
    if (this.injectedVision?.visual_opportunity) {
      const inj = this.injectedVision.visual_opportunity;
      if (inj.available && inj.bbox) {
        return { ...inj };
      }
      if (inj.available && inj.center) {
        const bbox = makeCenteredBbox(inj.center[0], inj.center[1], 0.26, 0.24);
        return { ...inj, bbox };
      }
      return { ...inj };
    }

    if (this.anchorMode === 'pointing') {
      const [px, py] = this.pointingSpot;
      return {
        available: true,
        type: 'pointing_target',
        bbox: makeCenteredBbox(px, py, 0.22, 0.20),
        center: [px, py],
        region_label: 'PINNED_POINTING',
      };
    }

    if (this.anchorMode === 'desk') {
      const [dx, dy] = [0.5, 0.72];
      return {
        available: true,
        type: 'background',
        bbox: makeCenteredBbox(dx, dy, 0.30, 0.27),
        center: [dx, dy],
        region_label: 'ON_DESK',
      };
    }

    if (this.anchorMode === 'hand') {
      const [hx, hy] = this.motionCentroid ?? [0.34, 0.54];
      return {
        available: true,
        type: 'on_hand',
        bbox: makeCenteredBbox(hx, hy, 0.24, 0.28),
        center: [hx, hy],
        region_label: 'ON_HAND',
      };
    }

    // 'auto' mode: follow strong hand/motion centroid when active, else center-weighted zone
    if (this.motionCentroid && this.motionStrength >= 0.25) {
      const [mx, my] = this.motionCentroid;
      return {
        available: true,
        type: 'on_hand',
        bbox: makeCenteredBbox(mx, my, 0.28, 0.30),
        center: [mx, my],
        region_label: 'ON_HAND',
      };
    }

    return {
      available: true,
      type: 'in_front_of_person',
      bbox: [0.32, 0.22, 0.68, 0.76],
      center: [0.5, 0.49],
      region_label: 'IN_FRONT',
    };
  }

  private computeNextVisionState(timestampSec: number, forceSnap: boolean): BackendVisionState {
    this.frameId += 1;
    this.visionSeq += 1;

    const targetOpp = this.computeTargetOpportunity();
    const smoothedOpp =
      this.smoother.smooth(targetOpp, timestampSec, forceSnap) ?? targetOpp;

    const anchorLocked = this.anchorMode !== 'auto';
    return {
      seq: this.visionSeq,
      frame_id: this.frameId,
      left_hand_gesture: this.leftHandGesture,
      right_hand_gesture: this.rightHandGesture,
      anchor_mode: this.anchorMode,
      anchor_locked: anchorLocked,
      pointing_spot: [...this.pointingSpot],
      visual_opportunity: smoothedOpp,
    };
  }

  private renderCanvasFrame(): void {
    const ctx = this.ctx;
    if (!ctx) return;

    const w = this.cssWidth;
    const h = this.cssHeight;
    if (this.video && this.cameraActive && this.video.readyState >= 2 && this.video.videoWidth > 0) {
      this.drawMirroredVideoCover(ctx, this.video, this.video.videoWidth, this.video.videoHeight, w, h);
    } else {
      this.renderStandbyBackground(ctx, w, h);
    }
  }

  private drawMirroredVideoCover(
    ctx: CanvasRenderingContext2D,
    source: CanvasImageSource,
    srcW: number,
    srcH: number,
    dstW: number,
    dstH: number
  ): void {
    const safeW = Math.max(1, srcW);
    const safeH = Math.max(1, srcH);
    const scale = Math.max(dstW / safeW, dstH / safeH);
    const dw = safeW * scale;
    const dh = safeH * scale;
    const dx = (dstW - dw) / 2;
    const dy = (dstH - dh) / 2;

    ctx.save();
    ctx.translate(dstW, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(source, dstW - dx - dw, dy, dw, dh);
    ctx.restore();
  }

  private renderStandbyBackground(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number
  ): void {
    const isDark = this.theme === 'chalkboard';
    const bg = isDark ? '#111113' : '#f4f4f5';
    const surface = isDark ? '#18181b' : '#ffffff';
    const ink = isDark ? '#fafafa' : '#111111';
    const muted = isDark ? '#a1a1aa' : '#52525b';
    const dot = isDark ? 'rgba(255,255,255,0.12)' : '#d4d4d8';

    ctx.save();
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Subtle monochrome editorial dot-grid
    ctx.fillStyle = dot;
    for (let y = 16; y < h; y += 22) {
      for (let x = 16; x < w; x += 22) {
        ctx.fillRect(x, y, 1.5, 1.5);
      }
    }

    // Center editorial standby card
    const cardW = Math.min(340, Math.max(200, w * 0.56));
    const cardH = 84;
    const cx = (w - cardW) / 2;
    const cy = (h - cardH) / 2;

    ctx.fillStyle = ink;
    ctx.fillRect(cx + 3, cy + 3, cardW, cardH);
    ctx.fillStyle = surface;
    ctx.fillRect(cx, cy, cardW, cardH);
    ctx.strokeStyle = ink;
    ctx.lineWidth = 2;
    ctx.strokeRect(cx, cy, cardW, cardH);

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = ink;
    ctx.font = '600 14px "JetBrains Mono", monospace';
    const headline = this.cameraEnabled
      ? 'Camera Standby · Public Web Mode'
      : 'Camera Paused · Public Web Mode';
    ctx.fillText(headline, w / 2, cy + 30);

    ctx.fillStyle = muted;
    ctx.font = '500 13px "Patrick Hand", sans-serif';
    const sub = this.activeConcept
      ? `Active 3D Concept: ${this.activeConcept}`
      : 'Click stage to anchor · 3D renderer ready';
    ctx.fillText(sub, w / 2, cy + 56);
    ctx.restore();
  }

  private mapClientToNormalized(clientX: number, clientY: number): [number, number] | null {
    const rect =
      typeof this.canvas.getBoundingClientRect === 'function'
        ? this.canvas.getBoundingClientRect()
        : { left: 0, top: 0, width: this.cssWidth, height: this.cssHeight };
    if (rect.width <= 0 || rect.height <= 0) return null;

    const rawNx = (clientX - rect.left) / rect.width;
    const rawNy = (clientY - rect.top) / rect.height;
    return [clampNormalizedSpot(rawNx), clampNormalizedSpot(rawNy)];
  }
}
