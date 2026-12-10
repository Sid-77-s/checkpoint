import { MagicMirrorPipeline } from '../fusion/multimodalEngine.js';
import { MirrorFeed, type MirrorAnchorMode } from '../mirror/mirrorFeed.js';
import { MirrorScene3D } from '../scene3d/mirrorScene3d.js';
import type {
  AudioGateTelemetry,
  BackendAnchorMode,
  BackendAudioDiagnostics,
  BackendControlResponse,
  BackendHardwareState,
  BackendHealthStatus,
  BackendNlpState,
  BackendPipelineEvent,
  BackendStateSnapshot,
  BackendTimelineEntry,
  BackendTranscriptEvent,
  BackendVisionState,
  CatalogModelEntry,
  Gesture,
  ListeningMode,
  MediaDeviceOption,
  MirrorTheme,
  NormalizedVisionEvent,
  RuntimeEngineMode,
  SpatialInfo,
  VisualOpportunityType,
  VisualPlan,
} from '../types/mirror.js';
import { encodeWavPcm16, WebAudioVad } from '../audio/webAudioVad.js';
import { WebVisionEngine } from '../vision/webVisionEngine.js';
import {
  DEFAULT_HEALTH_TIMEOUT_MS,
  isCrossOriginBackend,
  normalizeBackendOrigin,
  probeBackend,
  resolveBackendConnection,
  type ResolvedBackendConnection,
} from './backendConfig.js';
import { MirrorClient } from './mirrorClient.js';

export interface RuntimeBridgeCallbacks {
  onModeDetected?: (mode: RuntimeEngineMode) => void;
  onBackendResolved?: (resolved: ResolvedBackendConnection) => void;
  onSnapshot?: (snapshot: BackendStateSnapshot) => void;
  onTranscript?: (event: BackendTranscriptEvent) => void;
  onPipeline?: (event: BackendPipelineEvent) => void;
  onVision?: (event: BackendVisionState) => void;
  onHardware?: (event: BackendHardwareState) => void;
  onAudioTelemetry?: (telemetry: AudioGateTelemetry) => void;
  onConnectionChange?: (connected: boolean) => void;
  onToast?: (message: string, level: 'info' | 'warn' | 'error') => void;
}

export interface MirrorRuntimeBridge {
  getMode(): RuntimeEngineMode;
  getBackendOrigin?(): string;
  start(): Promise<void>;
  destroy(): void;
  summonConcept(concept: string, uid?: string): Promise<void>;
  sendCommand(command: string): Promise<void>;
  setAnchor(mode: BackendAnchorMode, nx?: number, ny?: number): Promise<void>;
  clearVisual(): Promise<void>;
  resetVisual(): Promise<void>;
  setCamera(enabled: boolean): Promise<void>;
  setMic(enabled: boolean, listeningMode?: ListeningMode, pttActive?: boolean): Promise<void>;
  setListeningMode(mode: ListeningMode): Promise<void>;
  setPushToTalkActive(active: boolean): void;
  selectDevices(devices: { videoDeviceId?: string; audioDeviceId?: string }): Promise<void>;
  listDevices(): Promise<MediaDeviceOption[]>;
  getLatestSnapshot(): BackendStateSnapshot | null;
  drawCompositeTo(ctx: CanvasRenderingContext2D, width: number, height: number): Promise<void>;
  resize(): void;
  setTheme(theme: MirrorTheme): void;
  setCatalog(catalog: CatalogModelEntry[]): void;
  ensureStreaming?(): void;
}

function createUuid(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `mm-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function slugifyConcept(concept: string): string {
  const slug = concept
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return slug || 'concept';
}

function normalizeListeningMode(raw: unknown): ListeningMode {
  if (raw === 'wake_word' || raw === 'push_to_talk' || raw === 'continuous') {
    return raw;
  }
  return 'continuous';
}

function formatAudioStatusText(
  micActive: boolean,
  mode: ListeningMode,
  inSpeech: boolean,
  pttActive: boolean
): string {
  if (!micActive) return 'Mic Paused';
  if (mode === 'push_to_talk') {
    return pttActive ? 'Recording (PTT)…' : 'Hold Space to Talk';
  }
  if (inSpeech) return 'Speech Detected';
  if (mode === 'wake_word') return 'Say "Mirror"…';
  return 'Listening';
}

function diagnosticsToTelemetry(
  diag: BackendAudioDiagnostics,
  hardware?: BackendHardwareState
): AudioGateTelemetry {
  const mode = normalizeListeningMode(diag.mode ?? hardware?.mic_mode);
  const micActive = hardware ? Boolean(hardware.mic_active) : true;
  const pttActive = Boolean(hardware?.ptt_active);
  const inSpeech = Boolean(diag.in_speech);
  return {
    rms: Number.isFinite(diag.rms) ? Math.max(0, diag.rms) : 0,
    noiseFloor: Number.isFinite(diag.noise_floor) ? Math.max(0, diag.noise_floor) : 0.004,
    onsetThreshold: Number.isFinite(diag.onset_threshold) ? Math.max(0.001, diag.onset_threshold) : 0.015,
    inSpeech,
    mode,
    rejectedHallucinations: diag.rejected_hallucinations ?? 0,
    statusText: formatAudioStatusText(micActive, mode, inSpeech, pttActive),
  };
}

function mapVisionAnchorType(oppType?: string | null): SpatialInfo['anchor_type'] {
  if (oppType === 'on_hand') return 'hand';
  if (oppType === 'pointing_target') return 'pointing';
  if (oppType === 'background') return 'region';
  return 'world';
}

function toGesture(val: string): Gesture {
  if (val === 'pointing' || val === 'raised_hand' || val === 'none') return val;
  return 'unknown';
}

function backendVisionToNormalized(vision: BackendVisionState): NormalizedVisionEvent {
  const opp = vision.visual_opportunity;
  return {
    timestamp: Date.now() / 1000,
    frame_id: vision.frame_id,
    left_hand_gesture: toGesture(vision.left_hand_gesture),
    right_hand_gesture: toGesture(vision.right_hand_gesture),
    motion: 'steady',
    pointing_at_object_id: null,
    visual_anchor: opp
      ? {
          available: Boolean(opp.available),
          type: (opp.type as VisualOpportunityType | null) ?? null,
          bbox: opp.bbox ?? null,
          center: opp.center ?? null,
        }
      : null,
  };
}

/**
 * Probes `/api/health` to detect whether the Python backend is running.
 * Validates `application/json` content-type and BackendHealthStatus schema so
 * static SPA fallbacks returning `200 text/html` cleanly fall back to Web Mode.
 */
export async function probeLocalBackend(
  timeoutMs = DEFAULT_HEALTH_TIMEOUT_MS,
  origin = ''
): Promise<BackendHealthStatus | null> {
  return probeBackend(origin, timeoutMs);
}

export interface LocalBackendBridgeOptions {
  stageEl?: HTMLElement;
  callbacks?: RuntimeBridgeCallbacks;
  health?: BackendHealthStatus | null;
  backendOrigin?: string;
  connectionSource?: ResolvedBackendConnection['source'];
}

export class LocalBackendBridge implements MirrorRuntimeBridge {
  private readonly callbacks: RuntimeBridgeCallbacks;
  private readonly client: MirrorClient;
  private readonly stageEl?: HTMLElement;
  private readonly initialHealth: BackendHealthStatus | null;
  private readonly backendOrigin: string;
  private mirrorFeed: MirrorFeed | null = null;
  private remoteAudioVad: WebAudioVad | null = null;
  private browserMicActive = false;
  private remotePttDesired = false;
  private listeningMode: ListeningMode = 'continuous';
  private activeConcept: string | null = null;
  private theme: MirrorTheme = 'daylight';
  private destroyed = false;

  constructor(options: LocalBackendBridgeOptions = {}) {
    this.callbacks = options.callbacks ?? {};
    this.stageEl = options.stageEl;
    this.initialHealth = options.health ?? null;
    this.backendOrigin = normalizeBackendOrigin(options.backendOrigin) ?? '';
    if (this.initialHealth?.mic?.mode) {
      this.listeningMode = normalizeListeningMode(this.initialHealth.mic.mode);
    }

    this.client = new MirrorClient({
      baseUrl: this.backendOrigin,
      onSnapshot: (snapshot) => {
        this.activeConcept = snapshot.active_concept ?? null;
        if (snapshot.hardware.mic_mode) {
          this.listeningMode = normalizeListeningMode(snapshot.hardware.mic_mode);
        }
        this.mirrorFeed?.updateFromBackend(snapshot.vision, snapshot.hardware);
        this.mirrorFeed?.setActiveConcept(this.activeConcept);
        this.callbacks.onSnapshot?.(snapshot);
        if (snapshot.hardware.audio) {
          this.callbacks.onAudioTelemetry?.(
            diagnosticsToTelemetry(snapshot.hardware.audio, snapshot.hardware)
          );
        }
      },
      onTranscript: (event) => {
        this.callbacks.onTranscript?.(event);
      },
      onPipeline: (event) => {
        if (event.active_concept !== undefined) {
          this.activeConcept = event.active_concept?.trim() || null;
        } else if (event.plan.action === 'REMOVE') {
          this.activeConcept = null;
        } else if (event.plan.action !== 'NONE') {
          this.activeConcept = event.plan.concept ?? this.activeConcept;
        }
        this.mirrorFeed?.setActiveConcept(this.activeConcept);
        this.callbacks.onPipeline?.(event);
      },
      onVision: (vision) => {
        this.mirrorFeed?.updateFromBackend(vision, undefined);
        this.callbacks.onVision?.(vision);
      },
      onHardware: (hardware) => {
        if (hardware.mic_mode) {
          this.listeningMode = normalizeListeningMode(hardware.mic_mode);
        }
        this.mirrorFeed?.updateFromBackend(undefined, hardware);
        this.callbacks.onHardware?.(hardware);
        if (hardware.audio) {
          this.callbacks.onAudioTelemetry?.(diagnosticsToTelemetry(hardware.audio, hardware));
        }
      },
      onAudio: (audio) => {
        const latestHw = this.client.getLatestState()?.hardware;
        this.callbacks.onAudioTelemetry?.(diagnosticsToTelemetry(audio, latestHw));
      },
      onConnectionChange: (connected) => {
        this.callbacks.onConnectionChange?.(connected);
      },
      onError: (err) => {
        this.callbacks.onToast?.(err.message, 'warn');
      },
    });
  }

  getMode(): RuntimeEngineMode {
    return 'local';
  }

  getBackendOrigin(): string {
    return this.backendOrigin;
  }

  isRemoteBackend(): boolean {
    return isCrossOriginBackend(this.backendOrigin);
  }

  async start(): Promise<void> {
    if (this.destroyed) return;
    this.callbacks.onModeDetected?.('local');

    if (this.stageEl && !this.mirrorFeed) {
      this.mirrorFeed = new MirrorFeed(this.stageEl, {
        baseUrl: this.backendOrigin,
        onPointSelect: (nx, ny) => {
          void this.setAnchor('pointing', nx, ny).catch(() => {
            // Handled via onError/toast
          });
        },
      });
      this.mirrorFeed.setTheme(this.theme);
    }

    if (this.initialHealth?.audio) {
      this.callbacks.onAudioTelemetry?.(diagnosticsToTelemetry(this.initialHealth.audio));
    }

    this.client.connect();
  }

  destroy(): void {
    this.destroyed = true;
    this.remotePttDesired = false;
    this.remoteAudioVad?.destroy();
    this.remoteAudioVad = null;
    this.browserMicActive = false;
    this.client.disconnect();
    this.mirrorFeed?.destroy();
    this.mirrorFeed = null;
  }

  async uploadAudioSamples(
    samples: Float32Array,
    sampleRate = 16000
  ): Promise<BackendControlResponse | null> {
    if (this.destroyed || samples.length === 0) return null;
    const wavBytes = encodeWavPcm16(samples, sampleRate);
    return this.uploadAudioWav(wavBytes);
  }

  async uploadAudioWav(wavBytes: Uint8Array | ArrayBuffer): Promise<BackendControlResponse> {
    return this.client.uploadAudio(wavBytes);
  }

  async setBrowserMicEnabled(enabled: boolean): Promise<boolean> {
    if (this.destroyed) return false;
    if (!enabled) {
      this.browserMicActive = false;
      if (this.remoteAudioVad) {
        await this.remoteAudioVad.setMicEnabled(false);
      }
      return false;
    }

    const vad = this.ensureRemoteAudioVad();
    vad.setMode(this.listeningMode);
    const started = await vad.setMicEnabled(true);
    this.browserMicActive = started;
    return started;
  }

  private ensureRemoteAudioVad(): WebAudioVad {
    if (this.remoteAudioVad) {
      return this.remoteAudioVad;
    }
    this.remoteAudioVad = new WebAudioVad(
      {
        onTelemetry: (telemetry) => {
          if (!this.destroyed && this.browserMicActive) {
            this.callbacks.onAudioTelemetry?.(telemetry);
          }
        },
        onToast: (message, level) => {
          if (!this.destroyed) {
            this.callbacks.onToast?.(message, level);
          }
        },
      },
      {
        mode: this.listeningMode,
        transcribeFn: async (audio) => {
          try {
            await this.uploadAudioSamples(audio, 16000);
          } catch (err) {
            const msg = err instanceof Error ? err.message : 'Audio upload failed';
            this.callbacks.onToast?.(msg, 'warn');
          }
          return '';
        },
      }
    );
    return this.remoteAudioVad;
  }

  async summonConcept(concept: string, uid?: string): Promise<void> {
    await this.client.summonConcept(concept, uid);
  }

  async sendCommand(command: string): Promise<void> {
    await this.client.sendCommand(command);
  }

  async setAnchor(mode: BackendAnchorMode, nx?: number, ny?: number): Promise<void> {
    this.mirrorFeed?.setAnchorMode(mode as MirrorAnchorMode);
    await this.client.setAnchor(mode, nx, ny);
  }

  async clearVisual(): Promise<void> {
    await this.client.clearVisual();
  }

  async resetVisual(): Promise<void> {
    await this.client.resetVisual();
  }

  async setCamera(enabled: boolean): Promise<void> {
    await this.client.setCamera(enabled);
  }

  async setMic(
    enabled: boolean,
    listeningMode?: ListeningMode,
    pttActive?: boolean
  ): Promise<void> {
    const mode = listeningMode ?? this.listeningMode;
    this.listeningMode = mode;
    if (!enabled || mode !== 'push_to_talk') {
      this.remotePttDesired = false;
    } else if (pttActive !== undefined) {
      this.remotePttDesired = pttActive;
    }
    await this.client.setMic(enabled, mode, pttActive);

    if (this.isRemoteBackend()) {
      if (!enabled) {
        await this.setBrowserMicEnabled(false);
      } else {
        this.ensureRemoteAudioVad().setMode(mode);
        if (pttActive !== undefined) {
          this.ensureRemoteAudioVad().setPushToTalkActive(pttActive);
        }
        if (
          !this.browserMicActive &&
          typeof navigator !== 'undefined' &&
          typeof navigator.mediaDevices?.getUserMedia === 'function'
        ) {
          void this.setBrowserMicEnabled(true);
        }
      }
    }
  }

  async setListeningMode(mode: ListeningMode): Promise<void> {
    this.listeningMode = mode;
    if (mode !== 'push_to_talk') {
      this.remotePttDesired = false;
    }
    await this.client.setMic(true, mode, mode === 'push_to_talk' ? false : undefined);
    if (this.remoteAudioVad) {
      this.remoteAudioVad.setMode(mode);
    }
  }

  setPushToTalkActive(active: boolean): void {
    this.listeningMode = 'push_to_talk';
    this.remotePttDesired = active;
    void this.client.setMic(true, 'push_to_talk', active).catch(() => {
      // Errors surfaced via toast callback
    });
    if (this.isRemoteBackend()) {
      const vad = this.ensureRemoteAudioVad();
      vad.setMode('push_to_talk');
      if (
        active &&
        !this.browserMicActive &&
        typeof navigator !== 'undefined' &&
        typeof navigator.mediaDevices?.getUserMedia === 'function'
      ) {
        void this.setBrowserMicEnabled(true).then((ok) => {
          if (this.destroyed) return;
          if (ok && this.remotePttDesired) {
            vad.setPushToTalkActive(true);
          } else {
            vad.setPushToTalkActive(false);
          }
        });
      } else {
        vad.setPushToTalkActive(active);
      }
    }
  }

  async selectDevices(): Promise<void> {
    this.callbacks.onToast?.('Hardware devices are managed by the local Python server.', 'info');
  }

  async listDevices(): Promise<MediaDeviceOption[]> {
    const hw = this.client.getLatestState()?.hardware;
    const camIdx = this.initialHealth?.camera?.device ?? 0;
    const micIdx = this.initialHealth?.mic?.device ?? 0;
    return [
      {
        deviceId: `python-camera-${camIdx}`,
        label: hw?.camera_label || `Camera Device ${camIdx}`,
        kind: 'videoinput',
      },
      {
        deviceId: `python-mic-${micIdx}`,
        label: hw?.mic_label || `Mic Device ${micIdx}`,
        kind: 'audioinput',
      },
    ];
  }

  getLatestSnapshot(): BackendStateSnapshot | null {
    return this.client.getLatestState();
  }

  async drawCompositeTo(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number
  ): Promise<void> {
    if (this.mirrorFeed) {
      await this.mirrorFeed.drawCompositeTo(ctx, width, height);
    }
  }

  resize(): void {
    this.mirrorFeed?.resize();
  }

  ensureStreaming(): void {
    this.mirrorFeed?.ensureStreaming();
  }

  setTheme(theme: MirrorTheme): void {
    this.theme = theme;
    this.mirrorFeed?.setTheme(theme);
  }

  setCatalog(_catalog: CatalogModelEntry[]): void {
    // Catalog resolution is handled by Python backend in Local Mode
  }
}

export interface BrowserWebBridgeOptions {
  stageEl?: HTMLElement;
  callbacks?: RuntimeBridgeCallbacks;
  catalog?: CatalogModelEntry[];
  theme?: MirrorTheme;
  autoStartMedia?: boolean;
  transcribeFn?: (audio: Float32Array) => Promise<string>;
}

export class BrowserWebBridge implements MirrorRuntimeBridge {
  private readonly callbacks: RuntimeBridgeCallbacks;
  private readonly stageEl?: HTMLElement;
  private readonly autoStartMedia: boolean;
  readonly pipeline: MagicMirrorPipeline;

  private visionEngine: WebVisionEngine | null = null;
  private scene3d: MirrorScene3D | null = null;
  private audioVad: WebAudioVad | null = null;

  private theme: MirrorTheme;
  private catalog: CatalogModelEntry[];
  private listeningMode: ListeningMode = 'continuous';
  private pttActive = false;
  private cameraActive = false;
  private cameraLabel = 'Camera Standby';
  private micActive = false;
  private micLabel = 'Mic Standby';

  private latestVision: BackendVisionState = {
    frame_id: 0,
    left_hand_gesture: 'none',
    right_hand_gesture: 'none',
    anchor_mode: 'auto',
    anchor_locked: false,
    pointing_spot: [0.68, 0.44],
    visual_opportunity: { available: false, type: null, bbox: null, center: null, region_label: null },
  };
  private latestSnapshot: BackendStateSnapshot;
  private timeline: BackendTimelineEntry[] = [];
  private lastVisionUiEmitMs = 0;
  private lastUiAnchorMode: BackendAnchorMode = 'auto';
  private lastUiLeftGesture: string = 'none';
  private lastUiRightGesture: string = 'none';
  private destroyed = false;

  constructor(options: BrowserWebBridgeOptions = {}) {
    this.callbacks = options.callbacks ?? {};
    this.stageEl = options.stageEl;
    this.catalog = options.catalog ?? [];
    this.theme = options.theme ?? 'daylight';
    this.autoStartMedia = options.autoStartMedia ?? Boolean(options.stageEl);

    this.pipeline = new MagicMirrorPipeline(this.catalog);

    this.audioVad = new WebAudioVad(
      {
        onTranscript: (evt) => {
          if (this.destroyed) return;
          this.handleVoiceTranscript(evt);
        },
        onTelemetry: (telemetry) => {
          if (this.destroyed) return;
          this.callbacks.onAudioTelemetry?.(telemetry);
        },
        onHardwareState: (hw) => {
          if (this.destroyed) return;
          this.micActive = Boolean(hw.mic_active);
          this.micLabel = hw.mic_label || (this.micActive ? 'Whisper WASM Mic' : 'Mic Standby');
          if (hw.mic_mode) {
            this.listeningMode = hw.mic_mode;
          }
          this.visionEngine?.setHardwareMicInfo(this.micActive, this.micLabel);
          this.emitHardwareSnapshot();
        },
        onToast: (message, level) => {
          this.callbacks.onToast?.(message, level);
        },
      },
      {
        mode: this.listeningMode,
        transcribeFn: options.transcribeFn,
      }
    );

    this.latestSnapshot = this.buildSnapshot(
      { text: '', is_partial: false, source: 'whisper', timestamp: Date.now() / 1000 },
      { intent: 'idle', confidence: 0, entities: [], coreference_resolutions: [], parser: 'none' },
      null
    );
  }

  getMode(): RuntimeEngineMode {
    return 'web';
  }

  async start(): Promise<void> {
    if (this.destroyed) return;
    this.callbacks.onModeDetected?.('web');

    if (this.stageEl) {
      if (!this.visionEngine) {
        this.visionEngine = new WebVisionEngine(this.stageEl, {
          onVisionState: (vision) => {
            if (this.destroyed) return;
            this.handleVisionState(vision);
          },
          onHardwareState: (hw) => {
            if (this.destroyed) return;
            this.cameraActive = Boolean(hw.camera_active);
            this.cameraLabel = hw.camera_label || 'Camera Standby';
            this.emitHardwareSnapshot();
          },
          onPointSelect: (nx, ny) => {
            void this.setAnchor('pointing', nx, ny);
          },
          onToast: (message, level) => {
            this.callbacks.onToast?.(message, level);
          },
        });
        this.visionEngine.setTheme(this.theme);
        this.latestVision = this.visionEngine.getLatestVisionState();
      }

      if (!this.scene3d) {
        this.scene3d = new MirrorScene3D(this.stageEl, {
          catalog: this.catalog,
          onPointingSpotSelected: (nx, ny) => {
            void this.setAnchor('pointing', nx, ny);
          },
        });
        this.scene3d.setTheme(this.theme);
        this.scene3d.syncVisualOpportunity(
          this.latestVision.visual_opportunity,
          this.latestVision.anchor_mode
        );
      }
    }

    this.callbacks.onConnectionChange?.(true);
    this.latestSnapshot = this.buildSnapshot(
      this.latestSnapshot.transcript,
      this.latestSnapshot.nlp,
      this.latestSnapshot.plan
    );
    this.callbacks.onSnapshot?.(this.latestSnapshot);
    if (this.audioVad) {
      this.callbacks.onAudioTelemetry?.(this.audioVad.getTelemetry());
    }

    if (this.autoStartMedia) {
      await Promise.allSettled([
        this.visionEngine ? this.visionEngine.start() : Promise.resolve(false),
        this.audioVad ? this.audioVad.start() : Promise.resolve(false),
      ]);
    }
  }

  destroy(): void {
    this.destroyed = true;
    this.scene3d?.destroy();
    this.scene3d = null;
    this.visionEngine?.destroy();
    this.visionEngine = null;
    this.audioVad?.destroy();
    this.audioVad = null;
  }

  /**
   * Direct Atlas summon matching Python `session.py:summon_concept`:
   * Bypasses FastProcessor regex parsing, enforces single active visual,
   * and syncs `pipeline.tracker` / `ContextManager` so voice follow-ups target it.
   */
  async summonConcept(concept: string, uid?: string): Promise<void> {
    if (this.destroyed) return;
    const cleaned = concept.trim();
    if (!cleaned) return;

    const entityId = slugifyConcept(cleaned);
    const utterance = `Show me ${cleaned}`;
    const nowSec = Date.now() / 1000;

    const transcriptEvt: BackendTranscriptEvent = {
      text: utterance,
      is_partial: false,
      source: 'atlas',
      timestamp: nowSec,
    };
    this.latestSnapshot = { ...this.latestSnapshot, transcript: transcriptEvt };
    this.callbacks.onTranscript?.(transcriptEvt);

    // Enforce single active visual
    this.pipeline.fusionEngine.visualState.clearAll();

    const opp = this.latestVision.visual_opportunity;
    const spatial: SpatialInfo = opp?.available
      ? {
          anchored: true,
          anchor_type: mapVisionAnchorType(opp.type),
          anchor_id: opp.type ?? 'world',
          position: opp.center ? [opp.center[0], opp.center[1], 0] : [0.5, 0.5, 0],
        }
      : { anchored: false, anchor_type: 'none' };

    const plan: VisualPlan = {
      event_id: createUuid(),
      timestamp: nowSec,
      action: 'CREATE',
      visual_id: entityId,
      concept: cleaned,
      representation: {
        type: '3d',
        description: `3D representation for ${cleaned}`,
      },
      semantic_state: {
        entities: [entityId],
        actions: ['demonstrating'],
        relationships: [],
        properties: uid ? [`uid:${uid}`] : [],
      },
      spatial,
      animation: null,
      reason: `Summoned ${cleaned} from 3D Concept Atlas.`,
      confidence: {
        overall: 0.96,
        semantic: 1.0,
        reference: 1.0,
        spatial: spatial.anchored ? 0.9 : 0.75,
        opportunity: 0.95,
      },
    };

    this.pipeline.fusionEngine.visualState.createVisual({
      visual_id: entityId,
      concept: cleaned,
      representation: plan.representation,
      spatial,
      animation: null,
      color: null,
      status: 'active',
      last_spatial_timestamp: nowSec,
    });
    this.pipeline.fusionEngine.contextManager.setActiveEntity(entityId, cleaned);

    this.visionEngine?.setActiveConcept(cleaned);
    this.scene3d?.applyVisualPlan(plan);
    this.scene3d?.syncVisualOpportunity(
      this.latestVision.visual_opportunity,
      this.latestVision.anchor_mode
    );

    const nlpState: BackendNlpState = {
      intent: 'demonstrating',
      confidence: 1.0,
      entities: [{ id: entityId, name: cleaned, class: 'object', status: 'new_explicit' }],
      coreference_resolutions: [],
      parser: 'atlas',
    };

    this.emitPipelineResult(utterance, 'atlas', 'atlas', nlpState, plan, cleaned, entityId);
  }

  async sendCommand(command: string): Promise<void> {
    if (this.destroyed) return;
    this.processUtterance(command, 'ui');
  }

  async setAnchor(mode: BackendAnchorMode, nx?: number, ny?: number): Promise<void> {
    if (this.destroyed) return;
    if (this.visionEngine) {
      this.visionEngine.setAnchorMode(mode, nx, ny);
      this.latestVision = this.visionEngine.getLatestVisionState();
    } else {
      const spot: [number, number] =
        typeof nx === 'number' && typeof ny === 'number'
          ? [Math.max(0.05, Math.min(0.95, nx)), Math.max(0.05, Math.min(0.95, ny))]
          : mode === 'desk'
            ? [0.5, 0.72]
            : this.latestVision.pointing_spot;
      this.latestVision = {
        ...this.latestVision,
        seq: (this.latestVision.seq ?? 0) + 1,
        frame_id: this.latestVision.frame_id + 1,
        anchor_mode: mode,
        anchor_locked: mode !== 'auto',
        pointing_spot: spot,
        left_hand_gesture: mode === 'hand' ? 'raised_hand' : 'none',
        right_hand_gesture: mode === 'pointing' ? 'pointing' : 'none',
        visual_opportunity: {
          available: true,
          type:
            mode === 'hand'
              ? 'on_hand'
              : mode === 'pointing'
                ? 'pointing_target'
                : mode === 'desk'
                  ? 'background'
                  : 'in_front_of_person',
          bbox: [spot[0] - 0.12, spot[1] - 0.11, spot[0] + 0.12, spot[1] + 0.11],
          center: spot,
          region_label: mode.toUpperCase(),
        },
      };
    }

    this.pipeline.processVision(backendVisionToNormalized(this.latestVision));
    this.scene3d?.syncVisualOpportunity(
      this.latestVision.visual_opportunity,
      this.latestVision.anchor_mode
    );
    this.latestSnapshot = { ...this.latestSnapshot, vision: this.latestVision };
    this.callbacks.onVision?.(this.latestVision);
  }

  async clearVisual(): Promise<void> {
    if (this.destroyed) return;
    const prev = this.pipeline.fusionEngine.getActiveVisual();
    this.pipeline.fusionEngine.visualState.clearAll();
    this.pipeline.fusionEngine.contextManager.clearActiveEntity();
    this.visionEngine?.setActiveConcept(null);
    this.scene3d?.clearActiveVisual();

    const nowSec = Date.now() / 1000;
    const plan: VisualPlan = {
      event_id: createUuid(),
      timestamp: nowSec,
      action: 'REMOVE',
      visual_id: prev?.visual_id ?? null,
      concept: prev?.concept ?? null,
      representation: null,
      semantic_state: null,
      spatial: null,
      animation: null,
      reason: 'Active visual cleared from UI.',
      confidence: { overall: 1, semantic: 1, reference: 1, spatial: 1, opportunity: 1 },
    };
    const nlpState: BackendNlpState = {
      intent: 'instructing',
      confidence: 1.0,
      entities: [],
      coreference_resolutions: [],
      parser: 'ui',
    };
    this.emitPipelineResult('Clear 3D', 'ui', 'ui', nlpState, plan, null, null);
  }

  async resetVisual(): Promise<void> {
    if (this.destroyed) return;
    this.scene3d?.resetView();
    await this.setAnchor('auto');
  }

  async setCamera(enabled: boolean): Promise<void> {
    if (this.destroyed) return;
    if (this.visionEngine) {
      await this.visionEngine.setCameraEnabled(enabled);
      const st = this.visionEngine.getStatus();
      this.cameraActive = st.cameraActive;
      this.cameraLabel = st.cameraLabel;
    } else {
      this.cameraActive = enabled;
      this.cameraLabel = enabled ? 'Browser Camera' : 'Camera Paused';
    }
    this.emitHardwareSnapshot();
  }

  async setMic(
    enabled: boolean,
    listeningMode?: ListeningMode,
    pttActive?: boolean
  ): Promise<void> {
    if (this.destroyed) return;
    if (listeningMode) {
      this.listeningMode = listeningMode;
      this.audioVad?.setMode(listeningMode);
    }
    if (pttActive !== undefined) {
      this.pttActive = pttActive;
      this.audioVad?.setPushToTalkActive(pttActive);
    }
    if (this.audioVad) {
      await this.audioVad.setMicEnabled(enabled);
      this.micActive = this.audioVad.isMicEnabled();
      this.callbacks.onAudioTelemetry?.(this.audioVad.getTelemetry());
    } else {
      this.micActive = enabled;
    }
    this.emitHardwareSnapshot();
  }

  async setListeningMode(mode: ListeningMode): Promise<void> {
    if (this.destroyed) return;
    this.listeningMode = mode;
    if (mode !== 'push_to_talk') {
      this.pttActive = false;
    }
    this.audioVad?.setMode(mode);
    if (this.audioVad) {
      this.callbacks.onAudioTelemetry?.(this.audioVad.getTelemetry());
    }
    this.emitHardwareSnapshot();
  }

  setPushToTalkActive(active: boolean): void {
    if (this.destroyed) return;
    this.listeningMode = 'push_to_talk';
    this.pttActive = active;
    this.audioVad?.setPushToTalkActive(active);
    if (this.audioVad) {
      this.callbacks.onAudioTelemetry?.(this.audioVad.getTelemetry());
    }
    this.emitHardwareSnapshot();
  }

  async selectDevices(devices: { videoDeviceId?: string; audioDeviceId?: string }): Promise<void> {
    if (this.destroyed) return;
    if (devices.videoDeviceId !== undefined && this.visionEngine) {
      await this.visionEngine.setVideoDevice(devices.videoDeviceId || null);
    }
    if (devices.audioDeviceId !== undefined && this.audioVad) {
      await this.audioVad.setAudioDevice(devices.audioDeviceId || null);
    }
  }

  async listDevices(): Promise<MediaDeviceOption[]> {
    const mediaDevices = typeof navigator !== 'undefined' ? navigator.mediaDevices : undefined;
    if (!mediaDevices || typeof mediaDevices.enumerateDevices !== 'function') {
      return [];
    }
    try {
      const all = await mediaDevices.enumerateDevices();
      let camCount = 0;
      let micCount = 0;
      const out: MediaDeviceOption[] = [];
      for (const dev of all) {
        if (dev.kind === 'videoinput') {
          camCount += 1;
          out.push({
            deviceId: dev.deviceId || `cam-${camCount}`,
            label: dev.label?.trim() || `Camera ${camCount}`,
            kind: 'videoinput',
          });
        } else if (dev.kind === 'audioinput') {
          micCount += 1;
          out.push({
            deviceId: dev.deviceId || `mic-${micCount}`,
            label: dev.label?.trim() || `Microphone ${micCount}`,
            kind: 'audioinput',
          });
        }
      }
      return out;
    } catch {
      return [];
    }
  }

  getLatestSnapshot(): BackendStateSnapshot {
    return this.latestSnapshot;
  }

  async drawCompositeTo(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number
  ): Promise<void> {
    if (this.visionEngine) {
      await this.visionEngine.drawCompositeTo(ctx, width, height);
    } else {
      ctx.save();
      ctx.fillStyle = this.theme === 'chalkboard' ? '#111113' : '#ffffff';
      ctx.fillRect(0, 0, width, height);
      ctx.restore();
    }
    this.scene3d?.drawCompositeTo(ctx, width, height);
  }

  resize(): void {
    this.visionEngine?.resize();
    this.scene3d?.resize();
  }

  setTheme(theme: MirrorTheme): void {
    this.theme = theme;
    this.visionEngine?.setTheme(theme);
    this.scene3d?.setTheme(theme);
  }

  setCatalog(catalog: CatalogModelEntry[]): void {
    this.catalog = catalog;
    this.pipeline.setCatalog(catalog);
    this.scene3d?.setCatalog(catalog);
  }

  getAudioVad(): WebAudioVad | null {
    return this.audioVad;
  }

  private handleVisionState(vision: BackendVisionState): void {
    this.latestVision = vision;
    this.scene3d?.syncVisualOpportunity(vision.visual_opportunity, vision.anchor_mode);
    this.pipeline.processVision(backendVisionToNormalized(vision));
    this.latestSnapshot = { ...this.latestSnapshot, vision };

    const now = Date.now();
    const discreteChanged =
      vision.anchor_mode !== this.lastUiAnchorMode ||
      vision.left_hand_gesture !== this.lastUiLeftGesture ||
      vision.right_hand_gesture !== this.lastUiRightGesture;

    if (discreteChanged || now - this.lastVisionUiEmitMs >= 66) {
      this.lastVisionUiEmitMs = now;
      this.lastUiAnchorMode = vision.anchor_mode;
      this.lastUiLeftGesture = vision.left_hand_gesture;
      this.lastUiRightGesture = vision.right_hand_gesture;
      this.callbacks.onVision?.(vision);
    }
  }

  private handleVoiceTranscript(evt: BackendTranscriptEvent): void {
    this.latestSnapshot = { ...this.latestSnapshot, transcript: evt };
    this.callbacks.onTranscript?.(evt);
    if (!evt.is_partial && evt.text.trim()) {
      this.processUtterance(evt.text, 'whisper', false);
    }
  }

  private processUtterance(
    text: string,
    source: 'whisper' | 'ui',
    emitTranscript = true
  ): void {
    const cleaned = text.trim();
    if (!cleaned) return;

    const nowSec = Date.now() / 1000;
    if (emitTranscript) {
      const transcriptEvt: BackendTranscriptEvent = {
        text: cleaned,
        is_partial: false,
        source,
        timestamp: nowSec,
      };
      this.latestSnapshot = { ...this.latestSnapshot, transcript: transcriptEvt };
      this.callbacks.onTranscript?.(transcriptEvt);
    }

    const result = this.pipeline.processText(cleaned);
    const plan = result.plan;

    // Enforce single active visual on CREATE
    if (plan.action === 'CREATE' && plan.visual_id) {
      for (const existing of this.pipeline.fusionEngine.visualState.getAllActive()) {
        if (existing.visual_id !== plan.visual_id) {
          this.pipeline.fusionEngine.visualState.removeVisual(existing.visual_id);
        }
      }
    }

    this.scene3d?.applyVisualPlan(plan);

    const activeVisual = this.pipeline.fusionEngine.getActiveVisual();
    const activeConcept = activeVisual?.concept ?? null;
    const activeVisualId = activeVisual?.visual_id ?? null;

    this.visionEngine?.setActiveConcept(activeConcept);
    const explicitHandAnchor = Boolean(
      result.nlpEvent?.relationships.some(
        (r) => r.predicate === 'anchored_on' && r.object === 'hand'
      )
    );
    if (
      explicitHandAnchor &&
      (plan.action === 'CREATE' || plan.action === 'MOVE') &&
      plan.spatial?.anchored &&
      plan.spatial.anchor_type === 'hand' &&
      this.visionEngine
    ) {
      this.visionEngine.setAnchorMode('hand');
      this.latestVision = this.visionEngine.getLatestVisionState();
      this.latestSnapshot = { ...this.latestSnapshot, vision: this.latestVision };
      this.callbacks.onVision?.(this.latestVision);
    }
    this.scene3d?.syncVisualOpportunity(
      this.latestVision.visual_opportunity,
      this.latestVision.anchor_mode
    );

    const topAct = result.nlpEvent?.speaker_activity[0];
    const nlpState: BackendNlpState = {
      intent: topAct?.intent ?? 'casual',
      confidence: topAct?.confidence ?? 0.5,
      entities: result.nlpEvent?.entities ?? [],
      coreference_resolutions: result.nlpEvent?.coreference_resolutions ?? [],
      parser: result.parser,
    };

    this.emitPipelineResult(
      cleaned,
      result.parser,
      source,
      nlpState,
      plan,
      activeConcept,
      activeVisualId
    );
  }

  private emitPipelineResult(
    utterance: string,
    parser: string,
    source: string,
    nlp: BackendNlpState,
    plan: VisualPlan,
    activeConcept: string | null,
    activeVisualId: string | null
  ): void {
    const timelineEntry: BackendTimelineEntry = {
      id: plan.event_id,
      timestamp: plan.timestamp,
      action: plan.action,
      intent: nlp.intent,
      concept: plan.concept ?? activeConcept,
      utterance,
      source,
    };

    this.timeline = [timelineEntry, ...this.timeline].slice(0, 50);
    this.latestSnapshot = this.buildSnapshot(
      this.latestSnapshot.transcript,
      nlp,
      plan,
      activeConcept,
      activeVisualId
    );

    this.callbacks.onPipeline?.({
      utterance,
      parser,
      nlp,
      plan,
      active_concept: activeConcept,
      active_visual_id: activeVisualId,
      timeline_entry: timelineEntry,
    });
  }

  private emitHardwareSnapshot(): void {
    const hardware = this.buildHardwareState();
    this.latestSnapshot = { ...this.latestSnapshot, hardware };
    this.callbacks.onHardware?.(hardware);
  }

  private buildHardwareState(): BackendHardwareState {
    const telemetry = this.audioVad?.getTelemetry();
    return {
      camera_active: this.cameraActive,
      camera_label: this.cameraLabel,
      mic_active: this.micActive,
      mic_label: this.micLabel,
      mic_mode: this.listeningMode,
      ptt_active: this.pttActive,
      audio: telemetry
        ? {
            rms: telemetry.rms,
            noise_floor: telemetry.noiseFloor,
            onset_threshold: telemetry.onsetThreshold,
            in_speech: telemetry.inSpeech,
            mode: telemetry.mode,
            rejected_hallucinations: telemetry.rejectedHallucinations,
          }
        : undefined,
    };
  }

  private buildSnapshot(
    transcript: BackendTranscriptEvent,
    nlp: BackendNlpState,
    plan: VisualPlan | null,
    activeConcept: string | null = this.pipeline.fusionEngine.getActiveVisual()?.concept ?? null,
    activeVisualId: string | null = this.pipeline.fusionEngine.getActiveVisual()?.visual_id ?? null
  ): BackendStateSnapshot {
    return {
      transcript,
      nlp,
      plan,
      active_concept: activeConcept,
      active_visual_id: activeVisualId,
      vision: this.latestVision,
      hardware: this.buildHardwareState(),
      timeline: this.timeline,
    };
  }
}

export interface CreateRuntimeBridgeOptions {
  stageEl?: HTMLElement;
  callbacks?: RuntimeBridgeCallbacks;
  catalog?: CatalogModelEntry[];
  theme?: MirrorTheme;
  probeTimeoutMs?: number;
  healthOverride?: BackendHealthStatus | null;
  backendOrigin?: string;
}

export async function createRuntimeBridge(
  options: CreateRuntimeBridgeOptions = {}
): Promise<MirrorRuntimeBridge> {
  if (options.healthOverride !== undefined) {
    if (options.healthOverride) {
      return new LocalBackendBridge({
        stageEl: options.stageEl,
        callbacks: options.callbacks,
        health: options.healthOverride,
        backendOrigin: options.backendOrigin,
      });
    }
    return new BrowserWebBridge({
      stageEl: options.stageEl,
      callbacks: options.callbacks,
      catalog: options.catalog,
      theme: options.theme,
    });
  }

  const resolved = await resolveBackendConnection({
    timeoutMs: options.probeTimeoutMs ?? DEFAULT_HEALTH_TIMEOUT_MS,
  });
  options.callbacks?.onBackendResolved?.(resolved);

  if (resolved.health) {
    return new LocalBackendBridge({
      stageEl: options.stageEl,
      callbacks: options.callbacks,
      health: resolved.health,
      backendOrigin: resolved.origin,
      connectionSource: resolved.source,
    });
  }

  return new BrowserWebBridge({
    stageEl: options.stageEl,
    callbacks: options.callbacks,
    catalog: options.catalog,
    theme: options.theme,
  });
}
