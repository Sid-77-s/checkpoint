import type {
  BackendHardwareState,
  BackendVisionState,
  MirrorTheme,
} from '../types/mirror.js';

export type MirrorAnchorMode = 'auto' | 'hand' | 'pointing' | 'desk';

export interface MirrorFeedStatus {
  webcamActive: boolean;
  label: string;
  anchorMode: MirrorAnchorMode;
  pointingSpot: [number, number];
}

export interface MirrorFeedCallbacks {
  onPointSelect?: (nx: number, ny: number) => void;
  onStatusChange?: (status: MirrorFeedStatus) => void;
}

export function formatConceptBadgeText(concept: string): string {
  const cleaned = concept.trim();
  if (!cleaned) return 'Concept';
  return cleaned
    .split(/\s+/)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ');
}

export class MirrorFeed {
  private container: HTMLElement;
  readonly img: HTMLImageElement;
  private opportunityBadgeEl: HTMLDivElement;
  private pausedOverlayEl: HTMLDivElement;

  private webcamActive = false;
  private hasSeenHardware = false;
  private statusLabel = 'Connecting to Mirror…';
  private anchorMode: MirrorAnchorMode = 'auto';
  private pointingSpot: [number, number] = [0.68, 0.44];
  private activeConcept: string | null = null;
  private theme: MirrorTheme = 'daylight';
  private callbacks: MirrorFeedCallbacks;

  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private reconnectDelayMs = 500;
  private readonly maxReconnectDelayMs = 3000;
  private disposed = false;

  private pointerDownPos: { x: number; y: number } | null = null;
  private readonly handleImgLoad = () => {
    this.reconnectDelayMs = 500;
    this.clearReconnectTimer();
  };
  private readonly handleImgError = () => {
    if (this.disposed) return;
    this.scheduleReconnect();
  };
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
    this.pointingSpot = [nx, ny];
    this.anchorMode = 'pointing';
    this.emitStatus();
    this.callbacks.onPointSelect?.(nx, ny);
  };

  constructor(container: HTMLElement, callbacks: MirrorFeedCallbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;

    this.img = document.createElement('img');
    this.img.className = 'mirror-feed-stream';
    this.img.alt = 'Live Magic Mirror Camera Feed';
    this.img.draggable = false;
    this.img.src = '/api/video/stream';
    this.img.addEventListener('load', this.handleImgLoad);
    this.img.addEventListener('error', this.handleImgError);
    this.img.addEventListener('pointerdown', this.handlePointerDown);
    this.img.addEventListener('pointerup', this.handlePointerUp);

    this.pausedOverlayEl = document.createElement('div');
    this.pausedOverlayEl.className = 'mirror-paused-overlay is-hidden';
    this.pausedOverlayEl.setAttribute('aria-hidden', 'true');
    this.pausedOverlayEl.innerHTML = `
      <div class="mirror-paused-card">
        <span class="mono-label">Camera Paused</span>
        <p>Click "Start Camera" to resume the live Magic Mirror stream.</p>
      </div>
    `;

    this.opportunityBadgeEl = document.createElement('div');
    this.opportunityBadgeEl.className = 'opportunity-badge is-hidden';
    this.opportunityBadgeEl.setAttribute('data-testid', 'opportunity-badge');

    this.container.appendChild(this.img);
    this.container.appendChild(this.pausedOverlayEl);
    this.container.appendChild(this.opportunityBadgeEl);

    this.emitStatus();
  }

  setTheme(theme: MirrorTheme): void {
    this.theme = theme;
  }

  getStatus(): MirrorFeedStatus {
    return {
      webcamActive: this.webcamActive,
      label: this.statusLabel,
      anchorMode: this.anchorMode,
      pointingSpot: [...this.pointingSpot],
    };
  }

  getAnchorMode(): MirrorAnchorMode {
    return this.anchorMode;
  }

  setAnchorMode(mode: MirrorAnchorMode): void {
    this.anchorMode = mode;
    this.emitStatus();
  }

  setActiveConcept(concept: string | null): void {
    const cleaned = concept?.trim() || null;
    this.activeConcept = cleaned;
    if (cleaned) {
      this.opportunityBadgeEl.textContent = formatConceptBadgeText(cleaned);
      this.opportunityBadgeEl.classList.remove('is-hidden');
    } else {
      this.opportunityBadgeEl.textContent = '';
      this.opportunityBadgeEl.classList.add('is-hidden');
    }
  }

  updateFromBackend(vision?: BackendVisionState, hardware?: BackendHardwareState): void {
    let changed = false;

    if (vision) {
      if (vision.anchor_mode && vision.anchor_mode !== this.anchorMode) {
        this.anchorMode = vision.anchor_mode;
        changed = true;
      }
      if (Array.isArray(vision.pointing_spot) && vision.pointing_spot.length === 2) {
        const [px, py] = vision.pointing_spot;
        if (
          Number.isFinite(px) &&
          Number.isFinite(py) &&
          (px !== this.pointingSpot[0] || py !== this.pointingSpot[1])
        ) {
          this.pointingSpot = [px, py];
          changed = true;
        }
      }
    }

    if (hardware) {
      const wasActive = this.webcamActive;
      const isInitialHardware = !this.hasSeenHardware;
      this.hasSeenHardware = true;
      const nextActive = Boolean(hardware.camera_active);
      const nextLabel = hardware.camera_label || (nextActive ? 'Live Camera' : 'Camera Paused');
      if (wasActive !== nextActive || this.statusLabel !== nextLabel) {
        this.webcamActive = nextActive;
        this.statusLabel = nextLabel;
        changed = true;
      }
      this.pausedOverlayEl.classList.toggle('is-hidden', nextActive);
      if (!wasActive && nextActive && !isInitialHardware) {
        this.reconnectStream();
      } else if (nextActive) {
        this.ensureStreaming();
      }
    }

    if (changed) {
      this.emitStatus();
    }
  }

  ensureStreaming(): void {
    if (this.disposed || !this.webcamActive) return;
    if (this.img.naturalWidth === 0) {
      this.reconnectStream();
    }
  }

  reconnectStream(): void {
    if (this.disposed) return;
    this.clearReconnectTimer();
    this.reconnectDelayMs = 500;
    this.img.src = `/api/video/stream?t=${Date.now()}`;
  }

  resize(): void {
    // Responsive CSS handles <img> sizing inside .mirror-stage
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

    const drawSource = (
      source: CanvasImageSource,
      srcW: number,
      srcH: number
    ): void => {
      const safeW = Math.max(1, srcW);
      const safeH = Math.max(1, srcH);
      const scale = Math.min(width / safeW, height / safeH);
      const dw = safeW * scale;
      const dh = safeH * scale;
      const dx = (width - dw) / 2;
      const dy = (height - dh) / 2;
      targetCtx.drawImage(source, dx, dy, dw, dh);
    };

    if (this.img.complete && this.img.naturalWidth > 0 && this.img.naturalHeight > 0) {
      try {
        drawSource(this.img, this.img.naturalWidth, this.img.naturalHeight);
        targetCtx.restore();
        return;
      } catch {
        // Fall through to /api/video/frame.jpg fetch
      }
    }

    try {
      const res = await fetch(`/api/video/frame.jpg?t=${Date.now()}`, {
        method: 'GET',
        cache: 'no-store',
      });
      if (res.ok) {
        const blob = await res.blob();
        if (typeof createImageBitmap === 'function') {
          const bitmap = await createImageBitmap(blob);
          try {
            drawSource(bitmap, bitmap.width, bitmap.height);
          } finally {
            bitmap.close?.();
          }
          targetCtx.restore();
          return;
        }
        const objectUrl = URL.createObjectURL(blob);
        try {
          const loaded = await new Promise<HTMLImageElement>((resolve, reject) => {
            const tempImg = new Image();
            tempImg.onload = () => resolve(tempImg);
            tempImg.onerror = () => reject(new Error('Failed to decode snapshot frame'));
            tempImg.src = objectUrl;
          });
          drawSource(loaded, loaded.naturalWidth || width, loaded.naturalHeight || height);
          targetCtx.restore();
          return;
        } finally {
          URL.revokeObjectURL(objectUrl);
        }
      }
    } catch {
      // Render monochrome fallback card below
    }

    targetCtx.strokeStyle = isDark ? '#fafafa' : '#111111';
    targetCtx.fillStyle = isDark ? '#fafafa' : '#111111';
    targetCtx.lineWidth = 2;
    targetCtx.strokeRect(24, 24, width - 48, height - 48);
    targetCtx.font = '600 20px sans-serif';
    targetCtx.textAlign = 'center';
    targetCtx.textBaseline = 'middle';
    const caption = this.activeConcept
      ? `Magic Mirror · ${formatConceptBadgeText(this.activeConcept)}`
      : 'Magic Mirror · Live Stream Unavailable';
    targetCtx.fillText(caption, width / 2, height / 2);
    targetCtx.restore();
  }

  destroy(): void {
    this.disposed = true;
    this.clearReconnectTimer();
    this.img.removeEventListener('load', this.handleImgLoad);
    this.img.removeEventListener('error', this.handleImgError);
    this.img.removeEventListener('pointerdown', this.handlePointerDown);
    this.img.removeEventListener('pointerup', this.handlePointerUp);
    this.img.src = '';
    this.img.remove();
    this.pausedOverlayEl.remove();
    this.opportunityBadgeEl.remove();
  }

  private mapClientToNormalized(clientX: number, clientY: number): [number, number] | null {
    const rect = this.img.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;

    const natW = this.img.naturalWidth > 0 ? this.img.naturalWidth : rect.width;
    const natH = this.img.naturalHeight > 0 ? this.img.naturalHeight : rect.height;
    const objectFit =
      typeof getComputedStyle === 'function' ? getComputedStyle(this.img).objectFit : 'contain';

    let drawnW = rect.width;
    let drawnH = rect.height;
    let offsetX = 0;
    let offsetY = 0;

    if (objectFit === 'contain' || objectFit === 'scale-down') {
      const scale =
        objectFit === 'scale-down'
          ? Math.min(1, rect.width / natW, rect.height / natH)
          : Math.min(rect.width / natW, rect.height / natH);
      drawnW = natW * scale;
      drawnH = natH * scale;
      offsetX = (rect.width - drawnW) / 2;
      offsetY = (rect.height - drawnH) / 2;
    } else if (objectFit === 'cover') {
      const scale = Math.max(rect.width / natW, rect.height / natH);
      drawnW = natW * scale;
      drawnH = natH * scale;
      offsetX = (rect.width - drawnW) / 2;
      offsetY = (rect.height - drawnH) / 2;
    }

    const rawNx = (clientX - rect.left - offsetX) / Math.max(1, drawnW);
    const rawNy = (clientY - rect.top - offsetY) / Math.max(1, drawnH);
    const nx = Number(Math.max(0.05, Math.min(0.95, rawNx)).toFixed(3));
    const ny = Number(Math.max(0.05, Math.min(0.95, rawNy)).toFixed(3));
    return [nx, ny];
  }

  private scheduleReconnect(): void {
    if (this.disposed || this.reconnectTimer !== null) return;
    const delay = this.reconnectDelayMs;
    this.reconnectDelayMs = Math.min(this.maxReconnectDelayMs, Math.round(delay * 1.6));
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.disposed) {
        this.img.src = `/api/video/stream?t=${Date.now()}`;
      }
    }, delay);
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private emitStatus(): void {
    this.callbacks.onStatusChange?.(this.getStatus());
  }
}
