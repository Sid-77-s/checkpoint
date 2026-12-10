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
  onSnapshot?: (snapshot: BackendStateSnapshot) => void;
  onTranscript?: (event: BackendTranscriptEvent) => void;
  onPipeline?: (event: BackendPipelineEvent) => void;
  onVision?: (event: BackendVisionState) => void;
  onHardware?: (event: BackendHardwareState) => void;
  onAudio?: (event: BackendAudioDiagnostics) => void;
  onConnectionChange?: (connected: boolean) => void;
  onError?: (error: Error) => void;
}

export class MirrorClient {
  private callbacks: MirrorClientCallbacks;
  private baseUrl: string;
  private eventSource: EventSource | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private reconnectDelayMs = 500;
  private readonly maxReconnectDelayMs = 3000;
  private disposed = false;
  private connected = false;
  private needsResyncOnOpen = false;
  private latestState: BackendStateSnapshot | null = null;

  constructor(callbacks: MirrorClientCallbacks = {}) {
    this.callbacks = callbacks;
    this.baseUrl = normalizeBackendOrigin(callbacks.baseUrl) ?? '';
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
    this.clearReconnectTimer();
    this.openEventSource();
    this.resyncState();
  }

  disconnect(): void {
    this.disposed = true;
    this.needsResyncOnOpen = false;
    this.clearReconnectTimer();
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }
    this.setConnected(false);
  }

  async fetchState(): Promise<BackendStateSnapshot> {
    const res = await fetch(resolveApiUrl('/api/state', this.baseUrl), {
      method: 'GET',
      cache: 'no-store',
      headers: { Accept: 'application/json' },
    });
    if (!res.ok) {
      throw new Error(`GET /api/state failed with HTTP ${res.status}`);
    }
    const snapshot = (await res.json()) as BackendStateSnapshot;
    this.latestState = snapshot;
    return snapshot;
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
        this.reconnectDelayMs = 500;
        this.needsResyncOnOpen = false;
        this.setConnected(true);
        this.applySnapshot(parsed);
      }
    });

    es.addEventListener('transcript', (ev) => {
      if (this.disposed) return;
      const parsed = this.parseEventData<BackendTranscriptEvent>(ev as MessageEvent<string>);
      if (parsed) {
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
        this.setConnected(true);
      }
    });

    es.onerror = () => {
      if (this.disposed) return;
      this.needsResyncOnOpen = true;
      this.setConnected(false);
      // If EventSource closed permanently (e.g. server unreachable / 5xx), reopen with backoff
      if (es.readyState === EventSource.CLOSED) {
        this.eventSource = null;
        this.scheduleReconnect();
      }
    };
  }

  private resyncState(): void {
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
