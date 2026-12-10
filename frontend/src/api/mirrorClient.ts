import type {
  BackendAnchorMode,
  BackendAudioDiagnostics,
  BackendControlResponse,
  BackendHardwareState,
  BackendHealthStatus,
  BackendPipelineEvent,
  BackendStateSnapshot,
  BackendTranscriptEvent,
  BackendVisionState,
  ListeningMode,
} from '../types/mirror.js';
import { normalizeBackendOrigin, resolveApiUrl } from './backendConfig.js';

export interface MirrorClientCallbacks {
  baseUrl?: string;
  sseFallbackDelayMs?: number;
  pollIntervalMs?: number;
  onSnapshot?: (snapshot: BackendStateSnapshot) => void;
  onTranscript?: (event: BackendTranscriptEvent) => void;
  onPipeline?: (event: BackendPipelineEvent) => void;
  onVision?: (event: BackendVisionState) => void;
  onHardware?: (event: BackendHardwareState) => void;
  onAudio?: (event: BackendAudioDiagnostics) => void;
  onConnectionChange?: (connected: boolean) => void;
  onError?: (error: Error) => void;
}

const DEFAULT_SSE_FALLBACK_DELAY_MS = 1200;
const DEFAULT_POLL_INTERVAL_MS = 300;
const SSE_STALE_TIMEOUT_MS = 12000;
const POLL_ERROR_THRESHOLD = 3;

export class MirrorClient {
  private callbacks: MirrorClientCallbacks;
  private baseUrl: string;
  private readonly sseFallbackDelayMs: number;
  private readonly pollIntervalMs: number;
  private eventSource: EventSource | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private sseWatchdogTimer: ReturnType<typeof setTimeout> | null = null;
  private pollTimer: ReturnType<typeof setTimeout> | null = null;
  private reconnectDelayMs = 500;
  private readonly maxReconnectDelayMs = 3000;
  private disposed = false;
  private connected = false;
  private needsResyncOnOpen = false;
  private sseEventReceived = false;
  private lastSseEventAt = 0;
  private pollingActive = false;
  private pollInFlight = false;
  private pollSession = 0;
  private pollFailureCount = 0;
  private latestState: BackendStateSnapshot | null = null;

  constructor(callbacks: MirrorClientCallbacks = {}) {
    this.callbacks = callbacks;
    this.baseUrl = normalizeBackendOrigin(callbacks.baseUrl) ?? '';
    this.sseFallbackDelayMs =
      typeof callbacks.sseFallbackDelayMs === 'number' &&
      Number.isFinite(callbacks.sseFallbackDelayMs) &&
      callbacks.sseFallbackDelayMs >= 0
        ? callbacks.sseFallbackDelayMs
        : DEFAULT_SSE_FALLBACK_DELAY_MS;
    this.pollIntervalMs =
      typeof callbacks.pollIntervalMs === 'number' &&
      Number.isFinite(callbacks.pollIntervalMs) &&
      callbacks.pollIntervalMs >= 0
        ? callbacks.pollIntervalMs
        : DEFAULT_POLL_INTERVAL_MS;
  }

  getBaseUrl(): string {
    return this.baseUrl;
  }

  getLatestState(): BackendStateSnapshot | null {
    return this.latestState;
  }

  isConnected(): boolean {
    return this.connected;
  }

  connect(): void {
    this.disposed = false;
    this.needsResyncOnOpen = false;
    this.sseEventReceived = false;
    this.lastSseEventAt = 0;
    this.stopPolling();
    this.clearReconnectTimer();
    this.clearSseWatchdog();
    this.openEventSource();
    this.scheduleSseWatchdog();
    this.resyncState();
  }

  disconnect(): void {
    this.disposed = true;
    this.needsResyncOnOpen = false;
    this.sseEventReceived = false;
    this.lastSseEventAt = 0;
    this.clearReconnectTimer();
    this.clearSseWatchdog();
    this.stopPolling();
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }
    this.setConnected(false);
  }

  async fetchState(): Promise<BackendStateSnapshot> {
    if (typeof fetch !== 'function') {
      throw new Error('GET /api/state failed: fetch is unavailable');
    }
    const res = await fetch(resolveApiUrl('/api/state', this.baseUrl), {
      method: 'GET',
      cache: 'no-store',
      headers: { Accept: 'application/json' },
    });
    if (!res.ok) {
      throw new Error(`GET /api/state failed with HTTP ${res.status}`);
    }
    const snapshot = (await res.json()) as BackendStateSnapshot;
    const safeSnapshot =
      this.latestState && this.isStaleVision(snapshot.vision, this.latestState.vision)
        ? { ...snapshot, vision: this.latestState.vision }
        : snapshot;
    this.latestState = safeSnapshot;
    return safeSnapshot;
  }

  async fetchHealth(): Promise<BackendHealthStatus> {
    const res = await fetch(resolveApiUrl('/api/health', this.baseUrl), {
      method: 'GET',
      cache: 'no-store',
      headers: { Accept: 'application/json' },
    });
    if (!res.ok) {
      throw new Error(`GET /api/health failed with HTTP ${res.status}`);
    }
    return (await res.json()) as BackendHealthStatus;
  }

  async summonConcept(concept: string, uid?: string): Promise<BackendControlResponse> {
    return this.postControl('/api/mirror/summon', uid ? { concept, uid } : { concept });
  }

  async sendCommand(command: string): Promise<BackendControlResponse> {
    return this.postControl('/api/mirror/command', { command });
  }

  async setAnchor(
    mode: BackendAnchorMode,
    nx?: number,
    ny?: number
  ): Promise<BackendControlResponse> {
    const payload: Record<string, unknown> = { mode };
    if (typeof nx === 'number' && Number.isFinite(nx)) {
      payload.nx = nx;
    }
    if (typeof ny === 'number' && Number.isFinite(ny)) {
      payload.ny = ny;
    }
    return this.postControl('/api/mirror/anchor', payload);
  }

  async clearVisual(): Promise<BackendControlResponse> {
    return this.postControl('/api/mirror/clear', {});
  }

  async resetVisual(): Promise<BackendControlResponse> {
    return this.postControl('/api/mirror/reset', {});
  }

  async setCamera(enabled: boolean): Promise<BackendControlResponse> {
    return this.postControl('/api/mirror/camera', { enabled });
  }

  async setMic(
    enabled: boolean,
    mode?: ListeningMode,
    pttActive?: boolean
  ): Promise<BackendControlResponse> {
    const payload: Record<string, unknown> = { enabled };
    if (mode !== undefined) {
      payload.mode = mode;
    }
    if (pttActive !== undefined) {
      payload.ptt_active = pttActive;
    }
    return this.postControl('/api/mirror/mic', payload);
  }

  async uploadAudio(wavBytes: Uint8Array | ArrayBuffer): Promise<BackendControlResponse> {
    const url = resolveApiUrl('/api/mirror/audio', this.baseUrl);
    const bytes = wavBytes instanceof Uint8Array ? wavBytes : new Uint8Array(wavBytes);
    const bodyCopy = new Uint8Array(bytes.byteLength);
    bodyCopy.set(bytes);
    const blob = new Blob([bodyCopy.buffer], { type: 'audio/wav' });
    const res = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'audio/wav',
        Accept: 'application/json',
      },
      body: blob,
    });

    let data: BackendControlResponse;
    try {
      data = (await res.json()) as BackendControlResponse;
    } catch {
      throw new Error(`POST ${url} failed with HTTP ${res.status}`);
    }

    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `POST ${url} failed with HTTP ${res.status}`);
    }

    if (data.state) {
      const nextSnapshot =
        this.latestState && this.isStaleVision(data.state.vision, this.latestState.vision)
          ? { ...data.state, vision: this.latestState.vision }
          : data.state;
      this.applySnapshot(nextSnapshot);
    }
    return data;
  }

  private async postControl(
    path: string,
    body: Record<string, unknown>
  ): Promise<BackendControlResponse> {
    const url = resolveApiUrl(path, this.baseUrl);
    const res = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify(body),
    });

    let data: BackendControlResponse;
    try {
      data = (await res.json()) as BackendControlResponse;
    } catch {
      throw new Error(`POST ${url} failed with HTTP ${res.status}`);
    }

    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `POST ${url} failed with HTTP ${res.status}`);
    }

    if (data.state) {
      const nextSnapshot =
        this.latestState && this.isStaleVision(data.state.vision, this.latestState.vision)
          ? { ...data.state, vision: this.latestState.vision }
          : data.state;
      this.applySnapshot(nextSnapshot);
    }
    return data;
  }

  private openEventSource(): void {
    if (this.disposed || typeof EventSource === 'undefined') return;
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }

    const es = new EventSource(resolveApiUrl('/api/events', this.baseUrl));
    this.eventSource = es;

    es.onopen = () => {
      if (this.disposed) return;
      this.reconnectDelayMs = 500;
      this.setConnected(true);
      if (this.needsResyncOnOpen) {
        this.needsResyncOnOpen = false;
        this.resyncState();
      }
    };

    es.addEventListener('snapshot', (ev) => {
      if (this.disposed) return;
      const parsed = this.parseEventData<BackendStateSnapshot>(ev as MessageEvent<string>);
      if (parsed) {
        this.markSseEventReceived();
        this.reconnectDelayMs = 500;
        this.needsResyncOnOpen = false;
        this.setConnected(true);
        const nextSnapshot =
          this.latestState && this.isStaleVision(parsed.vision, this.latestState.vision)
            ? { ...parsed, vision: this.latestState.vision }
            : parsed;
        this.applySnapshot(nextSnapshot);
      }
    });

    es.addEventListener('transcript', (ev) => {
      if (this.disposed) return;
      const parsed = this.parseEventData<BackendTranscriptEvent>(ev as MessageEvent<string>);
      if (parsed) {
        this.markSseEventReceived();
        if (this.latestState) {
          this.latestState = { ...this.latestState, transcript: parsed };
        }
        this.callbacks.onTranscript?.(parsed);
      }
    });

    es.addEventListener('pipeline', (ev) => {
      if (this.disposed) return;
      const parsed = this.parseEventData<BackendPipelineEvent>(ev as MessageEvent<string>);
      if (parsed) {
        this.markSseEventReceived();
        if (this.latestState) {
          const nextTimeline = parsed.timeline_entry
            ? [
                parsed.timeline_entry,
                ...this.latestState.timeline.filter((item) => item.id !== parsed.timeline_entry?.id),
              ].slice(0, 50)
            : this.latestState.timeline;

          const activeConcept =
            parsed.active_concept !== undefined
              ? parsed.active_concept
              : parsed.plan.action === 'REMOVE'
                ? null
                : parsed.plan.action === 'NONE'
                  ? this.latestState.active_concept
                  : (parsed.plan.concept ?? this.latestState.active_concept);
          const activeVisualId =
            parsed.active_visual_id !== undefined
              ? parsed.active_visual_id
              : parsed.plan.action === 'REMOVE'
                ? null
                : parsed.plan.action === 'NONE'
                  ? this.latestState.active_visual_id
                  : (parsed.plan.visual_id ?? this.latestState.active_visual_id);

          this.latestState = {
            ...this.latestState,
            nlp: parsed.nlp,
            plan: parsed.plan,
            active_concept: activeConcept,
            active_visual_id: activeVisualId,
            generation_error:
              parsed.generation_error !== undefined
                ? parsed.generation_error
                : this.latestState.generation_error,
            timeline: nextTimeline,
          };
        }
        this.callbacks.onPipeline?.(parsed);
      }
    });

    es.addEventListener('vision', (ev) => {
      if (this.disposed) return;
      const parsed = this.parseEventData<BackendVisionState>(ev as MessageEvent<string>);
      if (parsed) {
        this.markSseEventReceived();
        if (this.isStaleVision(parsed, this.latestState?.vision)) {
          return;
        }
        if (this.latestState) {
          this.latestState = { ...this.latestState, vision: parsed };
        }
        this.callbacks.onVision?.(parsed);
      }
    });

    es.addEventListener('hardware', (ev) => {
      if (this.disposed) return;
      const parsed = this.parseEventData<BackendHardwareState>(ev as MessageEvent<string>);
      if (parsed) {
        this.markSseEventReceived();
        if (this.latestState) {
          this.latestState = { ...this.latestState, hardware: parsed };
        }
        this.callbacks.onHardware?.(parsed);
      }
    });

    es.addEventListener('audio', (ev) => {
      if (this.disposed) return;
      const parsed = this.parseEventData<BackendAudioDiagnostics>(ev as MessageEvent<string>);
      if (parsed) {
        this.markSseEventReceived();
        if (this.latestState) {
          this.latestState = {
            ...this.latestState,
            hardware: { ...this.latestState.hardware, audio: parsed },
          };
        }
        this.callbacks.onAudio?.(parsed);
      }
    });

    es.addEventListener('heartbeat', () => {
      if (!this.disposed) {
        this.markSseEventReceived();
        this.setConnected(true);
      }
    });

    es.onerror = () => {
      if (this.disposed) return;
      this.needsResyncOnOpen = true;
      if (!this.pollingActive) {
        this.setConnected(false);
      }
      // If EventSource closed permanently (e.g. server unreachable / 5xx), reopen with backoff
      const closedState = typeof EventSource !== 'undefined' ? EventSource.CLOSED : 2;
      if (es.readyState === closedState) {
        this.eventSource = null;
        this.scheduleReconnect();
      }
    };
  }

  private resyncState(): void {
    if (typeof fetch !== 'function') return;
    void this.fetchState()
      .then((snapshot) => {
        if (!this.disposed) {
          this.applySnapshot(snapshot);
        }
      })
      .catch((err) => {
        if (!this.disposed) {
          this.callbacks.onError?.(err instanceof Error ? err : new Error(String(err)));
        }
      });
  }

  private markSseEventReceived(): void {
    this.sseEventReceived = true;
    this.lastSseEventAt = Date.now();
    this.stopPolling();
    this.scheduleSseWatchdog();
  }

  private scheduleSseWatchdog(): void {
    this.clearSseWatchdog();
    if (this.disposed || this.pollingActive) return;
    const delayMs = this.sseEventReceived
      ? Math.max(50, SSE_STALE_TIMEOUT_MS - (Date.now() - this.lastSseEventAt) + 1)
      : this.sseFallbackDelayMs;
    this.sseWatchdogTimer = setTimeout(() => {
      this.sseWatchdogTimer = null;
      if (this.disposed) return;
      if (!this.sseEventReceived) {
        this.startPolling();
        return;
      }
      if (Date.now() - this.lastSseEventAt > SSE_STALE_TIMEOUT_MS) {
        this.startPolling();
        return;
      }
      this.scheduleSseWatchdog();
    }, delayMs);
  }

  private clearSseWatchdog(): void {
    if (this.sseWatchdogTimer !== null) {
      clearTimeout(this.sseWatchdogTimer);
      this.sseWatchdogTimer = null;
    }
  }

  private startPolling(): void {
    if (this.disposed || this.pollingActive) return;
    this.pollingActive = true;
    this.pollFailureCount = 0;
    this.clearSseWatchdog();
    const session = ++this.pollSession;
    void this.runPollTick(session);
  }

  private stopPolling(): void {
    this.pollingActive = false;
    this.pollSession += 1;
    this.pollFailureCount = 0;
    this.clearPollTimer();
  }

  private clearPollTimer(): void {
    if (this.pollTimer !== null) {
      clearTimeout(this.pollTimer);
      this.pollTimer = null;
    }
  }

  private scheduleNextPoll(session: number): void {
    this.clearPollTimer();
    if (this.disposed || !this.pollingActive || session !== this.pollSession) return;
    this.pollTimer = setTimeout(() => {
      this.pollTimer = null;
      void this.runPollTick(session);
    }, this.pollIntervalMs);
  }

  private async runPollTick(session: number): Promise<void> {
    if (this.disposed || !this.pollingActive || session !== this.pollSession) return;
    if (typeof fetch !== 'function') return;
    if (this.pollInFlight) {
      this.scheduleNextPoll(session);
      return;
    }

    this.pollInFlight = true;
    try {
      const prevVision = this.latestState?.vision;
      const snapshot = await this.fetchState();
      if (this.disposed || !this.pollingActive || session !== this.pollSession) return;
      this.pollFailureCount = 0;
      const latestVision = this.latestState?.vision ?? prevVision;
      const nextSnapshot =
        latestVision && this.isStaleVision(snapshot.vision, latestVision)
          ? { ...snapshot, vision: latestVision }
          : snapshot;
      this.setConnected(true);
      this.applySnapshot(nextSnapshot);
    } catch (err) {
      if (this.disposed || !this.pollingActive || session !== this.pollSession) return;
      this.pollFailureCount += 1;
      if (this.pollFailureCount >= POLL_ERROR_THRESHOLD) {
        this.setConnected(false);
      }
      if (this.pollFailureCount === POLL_ERROR_THRESHOLD) {
        this.callbacks.onError?.(err instanceof Error ? err : new Error(String(err)));
      }
    } finally {
      this.pollInFlight = false;
      if (!this.disposed && this.pollingActive && session === this.pollSession) {
        this.scheduleNextPoll(session);
      }
    }
  }

  private scheduleReconnect(): void {
    if (this.disposed || this.reconnectTimer !== null) return;
    const delay = this.reconnectDelayMs;
    this.reconnectDelayMs = Math.min(this.maxReconnectDelayMs, Math.round(delay * 1.6));
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.disposed) {
        this.openEventSource();
      }
    }, delay);
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private setConnected(next: boolean): void {
    if (this.connected !== next) {
      this.connected = next;
      this.callbacks.onConnectionChange?.(next);
    }
  }

  private isStaleVision(
    incoming: BackendVisionState,
    current: BackendVisionState | undefined
  ): boolean {
    if (!current) {
      return false;
    }
    if (typeof incoming.seq === 'number' && typeof current.seq === 'number') {
      return incoming.seq < current.seq;
    }
    return incoming.frame_id < current.frame_id;
  }

  private applySnapshot(snapshot: BackendStateSnapshot): void {
    this.latestState = snapshot;
    this.callbacks.onSnapshot?.(snapshot);
  }

  private parseEventData<T>(ev: MessageEvent<string>): T | null {
    try {
      return JSON.parse(ev.data) as T;
    } catch {
      return null;
    }
  }
}
