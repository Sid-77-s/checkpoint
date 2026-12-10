import {
  isCrossOriginBackend,
  normalizeBackendOrigin,
  resolveApiUrl,
} from '../api/backendConfig.js';
import type {
  BackendHardwareState,
  BackendVisionState,
  MirrorTheme,
} from '../types/mirror.js';

export type MirrorAnchorMode = 'auto' | 'hand' | 'pointing' | 'desk';
export type MirrorStreamState = 'idle' | 'connecting' | 'streaming' | 'paused';

export interface MirrorFeedStatus {
  webcamActive: boolean;
  label: string;
  anchorMode: MirrorAnchorMode;
  pointingSpot: [number, number];
}

export interface MirrorFeedCallbacks {
  baseUrl?: string;
  showOpportunityBox?: boolean;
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
  private opportunityBoxEl: HTMLDivElement;
  private opportunityBadgeEl: HTMLDivElement;
  private pausedOverlayEl: HTMLDivElement;

  private baseUrl: string;
  private streamState: MirrorStreamState = 'idle';
  private webcamActive = false;
  private hasSeenHardware = false;
  private statusLabel = 'Connecting to Mirror…';
  private anchorMode: MirrorAnchorMode = 'auto';
  private pointingSpot: [number, number] = [0.68, 0.44];
  private activeConcept: string | null = null;
  private latestVision: BackendVisionState | null = null;
  private theme: MirrorTheme = 'daylight';
  private showOpportunityBox = false;
  private callbacks: MirrorFeedCallbacks;

  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private reconnectDelayMs = 500;
  private readonly maxReconnectDelayMs = 3000;
  private disposed = false;

  private pointerDownPos: { x: number; y: number } | null = null;
  private readonly handleImgLoad = () => {
    this.reconnectDelayMs = 500;
    this.clearReconnectTimer();
    this.streamState = this.hasSeenHardware && !this.webcamActive ? 'paused' : 'streaming';
    this.updateOpportunityBox();
  };
  private readonly handleImgError = () => {
    if (this.disposed) return;
    this.streamState = this.hasSeenHardware && !this.webcamActive ? 'paused' : 'idle';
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
    this.baseUrl = normalizeBackendOrigin(callbacks.baseUrl) ?? '';
    this.showOpportunityBox = Boolean(callbacks.showOpportunityBox);

    this.img = document.createElement('img');
    this.img.className = 'mirror-feed-stream';
    this.img.alt = 'Live Magic Mirror Camera Feed';
    this.img.draggable = false;
    this.img.addEventListener('load', this.handleImgLoad);
    this.img.addEventListener('error', this.handleImgError);
    this.img.addEventListener('pointerdown', this.handlePointerDown);
    this.img.addEventListener('pointerup', this.handlePointerUp);
    this.assignStreamSrc(resolveApiUrl('/api/video/stream', this.baseUrl));

    this.pausedOverlayEl = document.createElement('div');
    this.pausedOverlayEl.className = 'mirror-paused-overlay is-hidden';
    this.pausedOverlayEl.setAttribute('aria-hidden', 'true');
    this.pausedOverlayEl.innerHTML = `
      <div class="mirror-paused-card">
        <span class="mono-label">Camera Paused</span>
        <p>Click "Start Camera" to resume the live Magic Mirror stream.</p>
      </div>
    `;

    this.opportunityBoxEl = document.createElement('div');
    this.opportunityBoxEl.className = 'opportunity-box is-hidden';
    this.opportunityBoxEl.setAttribute('aria-hidden', 'true');

    this.opportunityBadgeEl = document.createElement('div');
    this.opportunityBadgeEl.className = 'opportunity-badge is-hidden';
    this.opportunityBadgeEl.setAttribute('data-testid', 'opportunity-badge');

    this.container.appendChild(this.img);
    this.container.appendChild(this.pausedOverlayEl);
    this.container.appendChild(this.opportunityBoxEl);
    this.container.appendChild(this.opportunityBadgeEl);

    this.emitStatus();
  }

  getStreamState(): MirrorStreamState {
    if (this.img.naturalWidth > 0 && this.streamState === 'connecting') {
      this.streamState = 'streaming';
    }
    return this.streamState;
  }

  setTheme(theme: MirrorTheme): void {
    this.theme = theme;
  }

  setOpportunityBoxVisible(visible: boolean): void {
    this.showOpportunityBox = Boolean(visible);
    this.updateOpportunityBox();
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
    this.updateOpportunityBox();
  }

  updateFromBackend(vision?: BackendVisionState, hardware?: BackendHardwareState): void {
    let changed = false;

    if (vision) {
      this.latestVision = vision;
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
      this.updateOpportunityBox();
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
      if (!nextActive) {
        this.streamState = 'paused';
      } else if (!wasActive && nextActive && !isInitialHardware) {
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
    if (this.img.naturalWidth > 0) {
      this.streamState = 'streaming';
      return;
    }
    if (this.streamState === 'connecting' || this.reconnectTimer !== null) {
      return;
    }
    this.reconnectStream();
  }

  reconnectStream(): void {
    if (this.disposed) return;
    this.clearReconnectTimer();
    this.reconnectDelayMs = 500;
    this.assignStreamSrc(resolveApiUrl(`/api/video/stream?t=${Date.now()}`, this.baseUrl));
  }

  resize(): void {
    this.updateOpportunityBox();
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
      const res = await fetch(resolveApiUrl(`/api/video/frame.jpg?t=${Date.now()}`, this.baseUrl), {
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
    this.streamState = 'idle';
    this.clearReconnectTimer();
    this.img.removeEventListener('load', this.handleImgLoad);
    this.img.removeEventListener('error', this.handleImgError);
    this.img.removeEventListener('pointerdown', this.handlePointerDown);
    this.img.removeEventListener('pointerup', this.handlePointerUp);
    this.img.src = '';
    this.img.remove();
    this.pausedOverlayEl.remove();
    this.opportunityBoxEl.remove();
    this.opportunityBadgeEl.remove();
  }

  private assignStreamSrc(url: string): void {
    if (isCrossOriginBackend(this.baseUrl)) {
      this.img.crossOrigin = 'anonymous';
    } else if (typeof this.img.removeAttribute === 'function') {
      this.img.removeAttribute('crossorigin');
    } else {
      this.img.crossOrigin = null;
    }
    this.streamState = 'connecting';
    this.img.src = url;
  }

  private getRenderedImageBounds(): {
    imgLeft: number;
    imgTop: number;
    stageOffsetLeft: number;
    stageOffsetTop: number;
    drawnW: number;
    drawnH: number;
    offsetX: number;
    offsetY: number;
  } | null {
    if (typeof this.img.getBoundingClientRect !== 'function') {
      return null;
    }
    const rect = this.img.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;

    const stageRect =
      typeof this.container.getBoundingClientRect === 'function'
        ? this.container.getBoundingClientRect()
        : rect;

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

    return {
      imgLeft: rect.left,
      imgTop: rect.top,
      stageOffsetLeft: rect.left - stageRect.left + offsetX,
      stageOffsetTop: rect.top - stageRect.top + offsetY,
      drawnW,
      drawnH,
      offsetX,
      offsetY,
    };
  }

  private updateOpportunityBox(): void {
    if (!this.showOpportunityBox) {
      this.opportunityBoxEl.classList.add('is-hidden');
      this.opportunityBoxEl.setAttribute('aria-hidden', 'true');
      return;
    }

    const opp = this.latestVision?.visual_opportunity;
    if (!this.activeConcept || !opp?.available || !opp.bbox || opp.bbox.length !== 4) {
      this.opportunityBoxEl.classList.add('is-hidden');
      this.opportunityBoxEl.setAttribute('aria-hidden', 'true');
      return;
    }

    const bounds = this.getRenderedImageBounds();
    if (!bounds) {
      this.opportunityBoxEl.classList.add('is-hidden');
      this.opportunityBoxEl.setAttribute('aria-hidden', 'true');
      return;
    }

    const [rawX1, rawY1, rawX2, rawY2] = opp.bbox;
    const x1 = Math.max(0, Math.min(1, rawX1));
    const y1 = Math.max(0, Math.min(1, rawY1));
    const x2 = Math.max(x1, Math.min(1, rawX2));
    const y2 = Math.max(y1, Math.min(1, rawY2));

    const left = Math.round(bounds.stageOffsetLeft + x1 * bounds.drawnW);
    const top = Math.round(bounds.stageOffsetTop + y1 * bounds.drawnH);
    const width = Math.max(24, Math.round((x2 - x1) * bounds.drawnW));
    const height = Math.max(24, Math.round((y2 - y1) * bounds.drawnH));

    this.opportunityBoxEl.style.left = `${left}px`;
    this.opportunityBoxEl.style.top = `${top}px`;
    this.opportunityBoxEl.style.width = `${width}px`;
    this.opportunityBoxEl.style.height = `${height}px`;
    this.opportunityBoxEl.classList.remove('is-hidden');
    this.opportunityBoxEl.setAttribute('aria-hidden', 'false');
  }

  private mapClientToNormalized(clientX: number, clientY: number): [number, number] | null {
    const bounds = this.getRenderedImageBounds();
    if (!bounds) return null;

    const rawNx = (clientX - bounds.imgLeft - bounds.offsetX) / Math.max(1, bounds.drawnW);
    const rawNy = (clientY - bounds.imgTop - bounds.offsetY) / Math.max(1, bounds.drawnH);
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
        this.assignStreamSrc(resolveApiUrl(`/api/video/stream?t=${Date.now()}`, this.baseUrl));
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
