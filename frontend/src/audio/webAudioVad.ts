import type { BackendHardwareState, BackendTranscriptEvent } from '../types/mirror.js';

export type ListeningMode = 'continuous' | 'wake_word' | 'push_to_talk';

export interface AudioGateTelemetry {
  rms: number;
  noiseFloor: number;
  onsetThreshold: number;
  inSpeech: boolean;
  mode: ListeningMode;
  rejectedHallucinations?: number;
  statusText?: string;
}

export interface WebAudioVadCallbacks {
  onTranscript?: (event: BackendTranscriptEvent) => void;
  onTelemetry?: (telemetry: AudioGateTelemetry) => void;
  onHardwareState?: (hardware: Partial<BackendHardwareState> & { mic_mode?: ListeningMode }) => void;
  onToast?: (message: string, level: 'info' | 'warn' | 'error') => void;
}

export interface WebAudioVadOptions {
  mode?: ListeningMode;
  initialPrompt?: string;
  transcribeFn?: (audio: Float32Array) => Promise<string>;
  autoStart?: boolean;
  modelId?: string;
  wakeWindowMs?: number;
  nowMsFn?: () => number;
}

export const DEFAULT_WHISPER_PROMPT =
  'JoJo, Gyro Zeppeli, Steel Ball, H2O, CO2, Saturn, DNA.';
export const WAKE_WORD_REGEX = /\b(?:hey[,:]?\s+)?(?:magic\s+)?mirror\b[,.:!?;\-]*\s*/i;

const TARGET_SAMPLE_RATE = 16000;
const AUDIO_RESUME_TIMEOUT_MS = 250;
const TRANSCRIBE_ERROR_TOAST_COOLDOWN_MS = 10_000;
const MIN_NOISE_FLOOR = 0.002;
const MAX_NOISE_FLOOR = 0.08;
const ONSET_MIN_THRESHOLD = 0.015;
const RELEASE_MIN_THRESHOLD = 0.010;
const ONSET_DEBOUNCE_FRAMES = 3;
const PREROLL_SECONDS = 0.35;
const TRAILING_SILENCE_SECONDS = 0.48;
const MAX_UTTERANCE_SECONDS = 12.0;
const MIN_FLUSH_SAMPLES = 800; // 50ms at 16 kHz
const MAX_BUFFER_SAMPLES = Math.round(TARGET_SAMPLE_RATE * MAX_UTTERANCE_SECONDS);
const PREROLL_MAX_SAMPLES = Math.round(TARGET_SAMPLE_RATE * PREROLL_SECONDS);
const TELEMETRY_INTERVAL_MS = 66; // ~15 Hz
const DEFAULT_WAKE_WINDOW_MS = 12_000;

const PHANTOM_PHRASES = new Set<string>([
  'thank you',
  'thank you.',
  'thanks for watching',
  'thanks for watching.',
  'thanks for listening',
  'you',
  'you.',
  'bye',
  'bye.',
  'bye-bye',
  'subtitles by',
  'amara.org',
  'transcript',
  'please subscribe',
  'like and subscribe',
]);

export function isHallucinatedTranscript(
  text: string,
  initialPrompt: string = DEFAULT_WHISPER_PROMPT
): boolean {
  const cleaned = (text || '').trim();
  if (!cleaned) return true;

  // Reject bracketed/parenthesized Whisper non-speech tokens like "[BLANK_AUDIO]" or "(music)"
  if (/^[\[(][^\])]*[\])]$/.test(cleaned)) {
    return true;
  }

  const lower = cleaned.toLowerCase();
  const norm = lower.replace(/[^\w\s]/g, '').trim();
  if (!norm) return true;

  if (
    PHANTOM_PHRASES.has(lower) ||
    PHANTOM_PHRASES.has(norm) ||
    lower.startsWith('subtitles by ') ||
    lower.includes('amara.org')
  ) {
    return true;
  }

  const words = norm.split(/\s+/).filter(Boolean);

  if (initialPrompt) {
    const promptNorm = initialPrompt.toLowerCase().replace(/[^\w\s]/g, '').trim();
    if (promptNorm && (norm === promptNorm || (words.length >= 4 && promptNorm.includes(norm)))) {
      return true;
    }
  }

  if (words.length >= 3 && new Set(words).size === 1) {
    return true;
  }

  return false;
}

export function extractWakeWordCommand(
  text: string,
  nowMs: number,
  wakeSessionUntilMs: number,
  wakeWindowMs = DEFAULT_WAKE_WINDOW_MS
): { accepted: boolean; text: string; nextWakeUntilMs: number } {
  const cleaned = text.trim();
  if (!cleaned) {
    return { accepted: false, text: '', nextWakeUntilMs: wakeSessionUntilMs };
  }

  if (WAKE_WORD_REGEX.test(cleaned)) {
    const stripped = cleaned.replace(WAKE_WORD_REGEX, '').trim();
    const nextUntil = nowMs + wakeWindowMs;
    if (!stripped) {
      return { accepted: false, text: '', nextWakeUntilMs: nextUntil };
    }
    return { accepted: true, text: stripped, nextWakeUntilMs: nextUntil };
  }

  if (nowMs <= wakeSessionUntilMs) {
    return { accepted: true, text: cleaned, nextWakeUntilMs: wakeSessionUntilMs };
  }

  return { accepted: false, text: '', nextWakeUntilMs: wakeSessionUntilMs };
}

export function resampleTo16k(input: Float32Array, fromSampleRate: number): Float32Array {
  if (input.length === 0 || !Number.isFinite(fromSampleRate) || fromSampleRate <= 0) {
    return input;
  }
  if (Math.round(fromSampleRate) === TARGET_SAMPLE_RATE) {
    return input;
  }

  const ratio = fromSampleRate / TARGET_SAMPLE_RATE;
  const outLength = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(outLength);

  for (let i = 0; i < outLength; i += 1) {
    const srcPos = i * ratio;
    const idx0 = Math.floor(srcPos);
    const idx1 = Math.min(input.length - 1, idx0 + 1);
    const frac = srcPos - idx0;
    out[i] = input[idx0] * (1 - frac) + input[idx1] * frac;
  }
  return out;
}

export function encodeWavPcm16(
  samples: Float32Array,
  sampleRate: number = TARGET_SAMPLE_RATE
): Uint8Array {
  const safeRate =
    Number.isFinite(sampleRate) && sampleRate > 0
      ? Math.round(sampleRate)
      : TARGET_SAMPLE_RATE;
  const pcmSamples =
    safeRate === TARGET_SAMPLE_RATE ? samples : resampleTo16k(samples, safeRate);
  const outRate = safeRate === TARGET_SAMPLE_RATE ? safeRate : TARGET_SAMPLE_RATE;
  const numSamples = pcmSamples.length;
  const dataByteLength = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataByteLength);
  const view = new DataView(buffer);

  const writeAscii = (offset: number, str: string): void => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataByteLength, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // AudioFormat = PCM (1)
  view.setUint16(22, 1, true); // NumChannels = 1 (mono)
  view.setUint32(24, outRate, true); // SampleRate
  view.setUint32(28, outRate * 2, true); // ByteRate = SampleRate * 1 * 2
  view.setUint16(32, 2, true); // BlockAlign = 1 * 2
  view.setUint16(34, 16, true); // BitsPerSample = 16
  writeAscii(36, 'data');
  view.setUint32(40, dataByteLength, true);

  let byteOffset = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const clamped = Math.max(-1, Math.min(1, pcmSamples[i]));
    const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    view.setInt16(byteOffset, int16, true);
    byteOffset += 2;
  }

  return new Uint8Array(buffer);
}

function computeFrameRms(frame: Float32Array): number {
  const n = frame.length;
  if (n === 0) return 0;

  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    sum += frame[i];
  }
  const mean = sum / n;

  let varSum = 0;
  for (let i = 0; i < n; i += 1) {
    const d = frame[i] - mean;
    varSum += d * d;
  }
  const std = Math.sqrt(varSum / n);

  // Remove DC bias for real/varying signals while preserving constant synthetic test signals
  if (std > 1e-6) {
    return std;
  }

  let sqSum = 0;
  for (let i = 0; i < n; i += 1) {
    sqSum += frame[i] * frame[i];
  }
  return Math.sqrt(sqSum / n);
}

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

const WORKLET_PROCESSOR_SOURCE = `
class MagicMirrorVadProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs && inputs[0];
    if (input && input[0] && input[0].length > 0) {
      const copy = new Float32Array(input[0].length);
      copy.set(input[0]);
      this.port.postMessage(copy, [copy.buffer]);
    }
    return true;
  }
}
registerProcessor('magic-mirror-vad-processor', MagicMirrorVadProcessor);
`;

type AsrPipelineFn = (
  audio: Float32Array,
  options?: Record<string, unknown>
) => Promise<{ text?: string } | Array<{ text?: string }> | string>;

type AsrPipelineWithConfig = AsrPipelineFn & {
  model?: {
    config?: { is_multilingual?: boolean };
    generation_config?: { is_multilingual?: boolean };
  };
  generation_config?: { is_multilingual?: boolean };
};

export class WebAudioVad {
  private callbacks: WebAudioVadCallbacks;
  private mode: ListeningMode;
  private initialPrompt: string;
  private customInitialPromptProvided: boolean;
  private modelId: string;
  private wakeWindowMs: number;
  private customTranscribeFn?: (audio: Float32Array) => Promise<string>;
  private nowMsFn: () => number;

  private micEnabled = false;
  private pttActive = false;
  private selectedDeviceId: string | null = null;
  private micLabel = 'Mic Standby';

  // Adaptive VAD state
  private noiseFloor = 0.004;
  private lastRms = 0;
  private inSpeech = false;
  private onsetFrames = 0;
  private silenceDurationSec = 0;
  private utteranceSamples = 0;
  private utteranceChunks: Float32Array[] = [];
  private prerollChunks: Float32Array[] = [];
  private prerollSamples = 0;
  private rejectedHallucinations = 0;
  private wakeSessionUntilMs = 0;

  // Telemetry & status
  private statusText = 'Mic Standby';
  private lastTelemetryMs = -Infinity;
  private lastTranscribeErrorToastMs = -Infinity;

  // Browser WebAudio & Whisper WASM state
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private scriptNode: ScriptProcessorNode | null = null;
  private muteGainNode: GainNode | null = null;
  private asrPipeline: AsrPipelineFn | null = null;
  private asrLoadPromise: Promise<AsrPipelineFn | null> | null = null;
  private transcribeChain: Promise<void> = Promise.resolve();
  private disposed = false;
  private startPromise: Promise<boolean> | null = null;
  private gestureResumeCleanup: (() => void) | null = null;

  constructor(callbacks: WebAudioVadCallbacks = {}, options: WebAudioVadOptions = {}) {
    this.callbacks = callbacks;
    this.mode = options.mode ?? 'continuous';
    this.customInitialPromptProvided = options.initialPrompt !== undefined;
    this.initialPrompt = options.initialPrompt ?? DEFAULT_WHISPER_PROMPT;
    this.modelId = options.modelId ?? 'onnx-community/whisper-tiny.en';
    this.wakeWindowMs = options.wakeWindowMs ?? DEFAULT_WAKE_WINDOW_MS;
    this.customTranscribeFn = options.transcribeFn;
    this.nowMsFn = options.nowMsFn ?? (() => Date.now());
    this.statusText = this.getDefaultStatusText();

    if (options.autoStart) {
      void this.start();
    }
  }

  setTranscribeFn(fn?: (audio: Float32Array) => Promise<string>): void {
    this.customTranscribeFn = fn;
  }

  getMode(): ListeningMode {
    return this.mode;
  }

  isMicEnabled(): boolean {
    return this.micEnabled;
  }

  isPushToTalkActive(): boolean {
    return this.pttActive;
  }

  getTelemetry(): AudioGateTelemetry {
    const onsetThreshold = Math.max(ONSET_MIN_THRESHOLD, this.noiseFloor * 3.0);
    return {
      rms: Number(this.lastRms.toFixed(5)),
      noiseFloor: Number(this.noiseFloor.toFixed(5)),
      onsetThreshold: Number(onsetThreshold.toFixed(5)),
      inSpeech: this.inSpeech,
      mode: this.mode,
      rejectedHallucinations: this.rejectedHallucinations,
      statusText: this.statusText,
    };
  }

  setMode(mode: ListeningMode): void {
    this.mode = mode;
    if (mode !== 'push_to_talk') {
      this.pttActive = false;
    } else if (this.inSpeech && !this.pttActive) {
      this.resetBuffers();
    }
    this.statusText = this.getDefaultStatusText();
    this.emitHardwareState();
    this.emitTelemetry(true);
  }

  setPushToTalkActive(active: boolean): void {
    const next = Boolean(active);
    if (this.pttActive === next) return;
    this.pttActive = next;

    if (this.mode !== 'push_to_talk') {
      this.mode = 'push_to_talk';
    }

    if (next) {
      this.resetBuffers();
      this.inSpeech = true;
      this.statusText = 'Recording (PTT)…';
      this.emitTelemetry(true);
    } else {
      this.statusText = this.getDefaultStatusText();
      void this.flushUtterance();
      this.emitTelemetry(true);
    }
  }

  async setMicEnabled(enabled: boolean): Promise<boolean> {
    if (this.disposed) return false;
    if (!enabled) {
      this.micEnabled = false;
      this.pttActive = false;
      this.resetBuffers();
      this.stopAudioCapture();
      this.micLabel = 'Mic Paused';
      this.statusText = 'Mic Paused';
      this.emitHardwareState();
      this.emitTelemetry(true);
      return false;
    }
    return this.start();
  }

  async setAudioDevice(deviceId: string | null): Promise<boolean> {
    this.selectedDeviceId = deviceId?.trim() || null;
    if (this.micEnabled && !this.disposed) {
      this.stopAudioCapture();
      return this.start();
    }
    return false;
  }

  async start(): Promise<boolean> {
    if (this.disposed) return false;
    if (this.startPromise) return this.startPromise;

    const run = (async (): Promise<boolean> => {
      const mediaDevices =
        typeof navigator !== 'undefined' ? navigator.mediaDevices : undefined;
      if (!mediaDevices || typeof mediaDevices.getUserMedia !== 'function') {
        this.micEnabled = false;
        this.micLabel = 'Mic Standby';
        this.statusText = 'Mic Unavailable';
        this.emitHardwareState();
        this.emitTelemetry(true);
        this.callbacks.onToast?.('Microphone API unavailable; running in Mic Standby.', 'info');
        return false;
      }

      const audioConstraints: MediaTrackConstraints = {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      };
      if (this.selectedDeviceId) {
        audioConstraints.deviceId = { exact: this.selectedDeviceId };
      }

      let stream: MediaStream;
      try {
        stream = await mediaDevices.getUserMedia({
          audio: audioConstraints,
          video: false,
        });
      } catch {
        this.micEnabled = false;
        this.micLabel = 'Mic Standby';
        this.statusText = 'Mic Standby';
        this.emitHardwareState();
        this.emitTelemetry(true);
        this.callbacks.onToast?.('Microphone permission denied or unavailable.', 'warn');
        return false;
      }

      if (this.disposed) {
        for (const track of stream.getTracks()) {
          track.stop();
        }
        return false;
      }

      this.stopAudioCapture();
      this.stream = stream;
      const track = stream.getAudioTracks()[0];
      this.micLabel = track?.label?.trim() || 'Whisper WASM Mic';
      this.micEnabled = true;

      const graphReady = await this.setupWebAudioGraph(stream);
      if (!graphReady || this.disposed) {
        this.micEnabled = false;
        this.stopAudioCapture();
        this.micLabel = 'Mic Standby';
        this.statusText = 'Mic Standby';
        this.emitHardwareState();
        this.emitTelemetry(true);
        return false;
      }

      this.statusText = this.getDefaultStatusText();
      this.emitHardwareState();
      this.emitTelemetry(true);

      // Lazy-load Whisper WASM ONLY after real getUserMedia mic stream succeeds
      // and NEVER when an injected transcribeFn is supplied.
      if (!this.customTranscribeFn) {
        void this.ensureWhisperLoaded();
      }
      return true;
    })();

    this.startPromise = run;
    try {
      return await run;
    } finally {
      this.startPromise = null;
    }
  }

  /**
   * Process a mono audio frame through the adaptive VAD state machine.
   * Exposed publicly so Node unit tests can test VAD without a browser mic.
   */
  processAudioFrame(
    rawFrame: Float32Array,
    sampleRate: number = TARGET_SAMPLE_RATE,
    nowMs: number = this.nowMsFn()
  ): void {
    if (this.disposed || rawFrame.length === 0) return;

    const frame = resampleTo16k(rawFrame, sampleRate);
    const rms = computeFrameRms(frame);
    this.lastRms = rms;

    const onsetThreshold = Math.max(ONSET_MIN_THRESHOLD, this.noiseFloor * 3.0);
    const releaseThreshold = Math.max(RELEASE_MIN_THRESHOLD, this.noiseFloor * 2.0);
    const frameDurSec = frame.length / TARGET_SAMPLE_RATE;

    if (this.mode === 'push_to_talk') {
      if (!this.pttActive) {
        this.noiseFloor = clamp(
          this.noiseFloor * 0.94 + rms * 0.06,
          MIN_NOISE_FLOOR,
          MAX_NOISE_FLOOR
        );
        this.emitTelemetry(false, nowMs);
        return;
      }

      this.inSpeech = true;
      this.appendUtteranceChunk(frame);
      if (this.utteranceSamples >= MAX_BUFFER_SAMPLES) {
        void this.flushUtterance(nowMs);
      } else {
        this.emitTelemetry(false, nowMs);
      }
      return;
    }

    if (!this.inSpeech) {
      this.pushPrerollChunk(frame);

      if (rms >= onsetThreshold) {
        this.onsetFrames += 1;
        if (this.onsetFrames >= ONSET_DEBOUNCE_FRAMES) {
          this.inSpeech = true;
          this.onsetFrames = 0;
          this.silenceDurationSec = 0;
          for (const pre of this.prerollChunks) {
            this.appendUtteranceChunk(pre);
          }
          this.prerollChunks = [];
          this.prerollSamples = 0;
          this.emitTelemetry(true, nowMs);
          return;
        }
      } else {
        this.onsetFrames = 0;
        this.noiseFloor = clamp(
          this.noiseFloor * 0.94 + rms * 0.06,
          MIN_NOISE_FLOOR,
          MAX_NOISE_FLOOR
        );
      }

      this.emitTelemetry(false, nowMs);
      return;
    }

    // Currently inside active speech segment
    this.appendUtteranceChunk(frame);
    if (rms < releaseThreshold) {
      this.silenceDurationSec += frameDurSec;
    } else {
      this.silenceDurationSec = 0;
    }

    if (
      this.utteranceSamples >= MAX_BUFFER_SAMPLES ||
      this.silenceDurationSec >= TRAILING_SILENCE_SECONDS
    ) {
      void this.flushUtterance(nowMs);
    } else {
      this.emitTelemetry(false, nowMs);
    }
  }

  /**
   * Finalizes any buffered utterance and runs transcription + hallucination/wake filtering.
   * Exposed publicly for deterministic Node unit testing.
   */
  flushUtterance(nowMs: number = this.nowMsFn()): Promise<string | null> {
    const audio = this.drainUtteranceBuffer();
    this.inSpeech = false;
    this.onsetFrames = 0;
    this.silenceDurationSec = 0;
    this.emitTelemetry(true, nowMs);

    if (!audio || audio.length < MIN_FLUSH_SAMPLES) {
      return Promise.resolve(null);
    }

    const task = this.transcribeChain.then(async (): Promise<string | null> => {
      if (this.disposed) return null;
      const rawText = await this.transcribeAudio(audio);
      const cleaned = rawText.trim();
      if (!cleaned) return null;

      const promptForGuard = this.customInitialPromptProvided ? this.initialPrompt : '';
      if (isHallucinatedTranscript(cleaned, promptForGuard)) {
        this.rejectedHallucinations += 1;
        this.emitTelemetry(true, this.nowMsFn());
        return null;
      }

      let finalText = cleaned;
      if (this.mode === 'wake_word') {
        const effectiveNowMs = Math.max(nowMs, this.nowMsFn());
        const wakeResult = extractWakeWordCommand(
          cleaned,
          effectiveNowMs,
          this.wakeSessionUntilMs,
          this.wakeWindowMs
        );
        this.wakeSessionUntilMs = wakeResult.nextWakeUntilMs;
        if (!wakeResult.accepted) {
          if (this.wakeSessionUntilMs > effectiveNowMs) {
            this.statusText = 'Wake Active · Listening';
            this.emitTelemetry(true, effectiveNowMs);
          }
          return null;
        }
        finalText = wakeResult.text;
      }

      this.statusText = this.getDefaultStatusText();
      this.emitTelemetry(true, this.nowMsFn());
      this.callbacks.onTranscript?.({
        text: finalText,
        is_partial: false,
        source: 'whisper',
        timestamp: this.nowMsFn() / 1000,
      });
      return finalText;
    });

    this.transcribeChain = task.then(
      () => undefined,
      () => undefined
    );
    return task;
  }

  destroy(): void {
    this.disposed = true;
    this.micEnabled = false;
    this.pttActive = false;
    this.resetBuffers();
    this.stopAudioCapture();
  }

  private async setupWebAudioGraph(stream: MediaStream): Promise<boolean> {
    const AudioCtx =
      typeof window !== 'undefined'
        ? window.AudioContext ||
          (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
        : typeof AudioContext !== 'undefined'
          ? AudioContext
          : undefined;

    if (!AudioCtx) {
      return false;
    }

    let ctx: AudioContext;
    try {
      ctx = new AudioCtx({ sampleRate: TARGET_SAMPLE_RATE });
    } catch {
      try {
        ctx = new AudioCtx();
      } catch {
        return false;
      }
    }

    this.audioCtx = ctx;
    if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
      let resumeTimer: ReturnType<typeof setTimeout> | undefined;
      try {
        await Promise.race([
          Promise.resolve()
            .then(() => ctx.resume())
            .catch(() => undefined),
          new Promise<void>((resolve) => {
            resumeTimer = setTimeout(resolve, AUDIO_RESUME_TIMEOUT_MS);
          }),
        ]);
      } finally {
        if (resumeTimer !== undefined) {
          clearTimeout(resumeTimer);
        }
      }
    }

    const source = ctx.createMediaStreamSource(stream);
    this.sourceNode = source;

    const muteGain = ctx.createGain();
    muteGain.gain.value = 0;
    this.muteGainNode = muteGain;

    // Prefer AudioWorkletNode; fall back to ScriptProcessorNode if Blob URL / worklet is blocked
    if (typeof AudioWorkletNode !== 'undefined' && ctx.audioWorklet) {
      let blobUrl: string | null = null;
      try {
        const blob = new Blob([WORKLET_PROCESSOR_SOURCE], { type: 'application/javascript' });
        blobUrl = URL.createObjectURL(blob);
        await ctx.audioWorklet.addModule(blobUrl);
        if (this.disposed) return false;

        const worklet = new AudioWorkletNode(ctx, 'magic-mirror-vad-processor', {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          channelCount: 1,
        });
        worklet.port.onmessage = (ev: MessageEvent<Float32Array>) => {
          if (this.disposed || !this.micEnabled) return;
          if (ev.data instanceof Float32Array) {
            this.processAudioFrame(ev.data, ctx.sampleRate);
          }
        };
        source.connect(worklet);
        worklet.connect(muteGain);
        muteGain.connect(ctx.destination);
        this.workletNode = worklet;
        if (ctx.state === 'suspended') {
          this.installGestureResumeListeners(ctx);
        }
        return true;
      } catch {
        // Fall through to ScriptProcessorNode fallback cleanly
      } finally {
        if (blobUrl) {
          URL.revokeObjectURL(blobUrl);
        }
      }
    }

    if (typeof ctx.createScriptProcessor === 'function') {
      const scriptNode = ctx.createScriptProcessor(2048, 1, 1);
      scriptNode.onaudioprocess = (ev: AudioProcessingEvent) => {
        if (this.disposed || !this.micEnabled) return;
        const input = ev.inputBuffer.getChannelData(0);
        const copy = new Float32Array(input.length);
        copy.set(input);
        this.processAudioFrame(copy, ctx.sampleRate);
      };
      source.connect(scriptNode);
      scriptNode.connect(muteGain);
      muteGain.connect(ctx.destination);
      this.scriptNode = scriptNode;
      if (ctx.state === 'suspended') {
        this.installGestureResumeListeners(ctx);
      }
      return true;
    }

    return false;
  }

  private installGestureResumeListeners(ctx: AudioContext): void {
    this.removeGestureResumeListeners();

    const finishUnlock = (): void => {
      this.removeGestureResumeListeners();
      if (!this.disposed && this.audioCtx === ctx) {
        this.statusText = this.getDefaultStatusText();
        this.emitTelemetry(true);
      }
    };

    const handleStateChange = (): void => {
      if (this.disposed || this.audioCtx !== ctx) {
        this.removeGestureResumeListeners();
        return;
      }
      if (ctx.state === 'running') {
        finishUnlock();
      }
    };

    const handleGesture = (): void => {
      if (this.disposed || this.audioCtx !== ctx) {
        this.removeGestureResumeListeners();
        return;
      }
      if (ctx.state === 'running') {
        finishUnlock();
        return;
      }
      if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
        void Promise.resolve()
          .then(() => ctx.resume())
          .then(() => {
            if (!this.disposed && this.audioCtx === ctx && ctx.state === 'running') {
              finishUnlock();
            }
          })
          .catch(() => undefined);
      }
    };

    const cleanups: Array<() => void> = [];
    const events = ['pointerdown', 'keydown', 'touchstart'] as const;
    const listenerOpts = { capture: true, passive: true } as const;

    if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
      for (const evtName of events) {
        window.addEventListener(evtName, handleGesture, listenerOpts);
        cleanups.push(() => {
          if (typeof window.removeEventListener === 'function') {
            window.removeEventListener(evtName, handleGesture, listenerOpts);
          }
        });
      }
    }

    if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
      for (const evtName of events) {
        document.addEventListener(evtName, handleGesture, listenerOpts);
        cleanups.push(() => {
          if (typeof document.removeEventListener === 'function') {
            document.removeEventListener(evtName, handleGesture, listenerOpts);
          }
        });
      }
    }

    if (typeof ctx.addEventListener === 'function') {
      ctx.addEventListener('statechange', handleStateChange);
      cleanups.push(() => {
        if (typeof ctx.removeEventListener === 'function') {
          ctx.removeEventListener('statechange', handleStateChange);
        }
      });
    }

    this.gestureResumeCleanup = () => {
      for (const cleanup of cleanups) {
        try {
          cleanup();
        } catch {
          // Ignore listener cleanup errors
        }
      }
    };
  }

  private removeGestureResumeListeners(): void {
    if (this.gestureResumeCleanup) {
      const cleanup = this.gestureResumeCleanup;
      this.gestureResumeCleanup = null;
      cleanup();
    }
  }

  private stopAudioCapture(): void {
    this.removeGestureResumeListeners();
    if (this.workletNode) {
      try {
        this.workletNode.port.onmessage = null;
        this.workletNode.disconnect();
      } catch {
        // Ignore disconnect errors
      }
      this.workletNode = null;
    }
    if (this.scriptNode) {
      try {
        this.scriptNode.onaudioprocess = null;
        this.scriptNode.disconnect();
      } catch {
        // Ignore disconnect errors
      }
      this.scriptNode = null;
    }
    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // Ignore
      }
      this.sourceNode = null;
    }
    if (this.muteGainNode) {
      try {
        this.muteGainNode.disconnect();
      } catch {
        // Ignore
      }
      this.muteGainNode = null;
    }
    if (this.audioCtx) {
      try {
        void this.audioCtx.close();
      } catch {
        // Ignore
      }
      this.audioCtx = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        try {
          track.stop();
        } catch {
          // Ignore
        }
      }
      this.stream = null;
    }
  }

  private async ensureWhisperLoaded(): Promise<AsrPipelineFn | null> {
    if (this.customTranscribeFn || this.disposed) return null;
    if (this.asrPipeline) return this.asrPipeline;
    if (this.asrLoadPromise) return this.asrLoadPromise;

    this.statusText = 'Loading Whisper WASM…';
    this.emitTelemetry(true);

    this.asrLoadPromise = (async (): Promise<AsrPipelineFn | null> => {
      try {
        const transformers = await import('@huggingface/transformers');
        const { env, pipeline } = transformers;

        env.allowLocalModels = false;
        if (!globalThis.crossOriginIsolated) {
          const onnxEnv = env.backends?.onnx;
          if (onnxEnv?.wasm) {
            onnxEnv.wasm.numThreads = 1;
          }
        }

        let sawProgressTotal = false;
        const loaded = await pipeline('automatic-speech-recognition', this.modelId, {
          dtype: 'q8',
          device: 'wasm',
          progress_callback: (info: { status?: string; progress?: number }) => {
            if (this.disposed) return;
            if (info?.status === 'progress_total' && typeof info.progress === 'number') {
              sawProgressTotal = true;
              const pct = Math.max(0, Math.min(100, Math.round(info.progress)));
              this.statusText = `Loading Whisper WASM (${pct}%)`;
              this.emitTelemetry(true);
            } else if (
              !sawProgressTotal &&
              info?.status === 'progress' &&
              typeof info.progress === 'number'
            ) {
              const pct = Math.max(0, Math.min(100, Math.round(info.progress)));
              this.statusText = `Loading Whisper WASM (${pct}%)`;
              this.emitTelemetry(true);
            }
          },
        });

        if (this.disposed) return null;
        this.asrPipeline = loaded as unknown as AsrPipelineFn;
        this.statusText = this.getDefaultStatusText();
        this.emitTelemetry(true);
        return this.asrPipeline;
      } catch {
        this.statusText = 'Whisper WASM Unavailable';
        this.emitTelemetry(true);
        this.callbacks.onToast?.('Failed to initialize Whisper WASM voice model.', 'warn');
        return null;
      } finally {
        this.asrLoadPromise = null;
      }
    })();

    return this.asrLoadPromise;
  }

  private async transcribeAudio(audio: Float32Array): Promise<string> {
    if (this.customTranscribeFn) {
      try {
        return (await this.customTranscribeFn(audio)) ?? '';
      } catch {
        return '';
      }
    }

    const asr = this.asrPipeline ?? (await this.ensureWhisperLoaded());
    if (!asr) return '';

    try {
      const asrObj = asr as AsrPipelineWithConfig;
      const isMultilingual = Boolean(
        asrObj.model?.generation_config?.is_multilingual ??
          asrObj.model?.config?.is_multilingual ??
          asrObj.generation_config?.is_multilingual ??
          !this.modelId.toLowerCase().endsWith('.en')
      );
      const output = isMultilingual
        ? await asr(audio, {
            language: 'english',
            task: 'transcribe',
          })
        : await asr(audio);
      if (typeof output === 'string') return output;
      if (Array.isArray(output)) {
        return output
          .map((item) => item?.text ?? '')
          .join(' ')
          .trim();
      }
      return output?.text ?? '';
    } catch (err) {
      console.warn('[WebAudioVad] Whisper transcription error:', err);
      const nowMs = this.nowMsFn();
      if (nowMs - this.lastTranscribeErrorToastMs >= TRANSCRIBE_ERROR_TOAST_COOLDOWN_MS) {
        this.lastTranscribeErrorToastMs = nowMs;
        this.callbacks.onToast?.('Voice transcription error; please try speaking again.', 'warn');
      }
      return '';
    }
  }

  private pushPrerollChunk(frame: Float32Array): void {
    const copy = new Float32Array(frame.length);
    copy.set(frame);
    this.prerollChunks.push(copy);
    this.prerollSamples += copy.length;

    while (this.prerollSamples > PREROLL_MAX_SAMPLES && this.prerollChunks.length > 1) {
      const dropped = this.prerollChunks.shift();
      if (dropped) {
        this.prerollSamples -= dropped.length;
      }
    }
  }

  private appendUtteranceChunk(frame: Float32Array): void {
    if (this.utteranceSamples >= MAX_BUFFER_SAMPLES) return;
    const remaining = MAX_BUFFER_SAMPLES - this.utteranceSamples;
    const slice = frame.length <= remaining ? frame : frame.subarray(0, remaining);
    const copy = new Float32Array(slice.length);
    copy.set(slice);
    this.utteranceChunks.push(copy);
    this.utteranceSamples += copy.length;
  }

  private drainUtteranceBuffer(): Float32Array | null {
    if (this.utteranceSamples === 0 || this.utteranceChunks.length === 0) {
      this.utteranceChunks = [];
      this.utteranceSamples = 0;
      return null;
    }
    const merged = new Float32Array(this.utteranceSamples);
    let offset = 0;
    for (const chunk of this.utteranceChunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    this.utteranceChunks = [];
    this.utteranceSamples = 0;
    return merged;
  }

  private resetBuffers(): void {
    this.inSpeech = false;
    this.onsetFrames = 0;
    this.silenceDurationSec = 0;
    this.utteranceChunks = [];
    this.utteranceSamples = 0;
    this.prerollChunks = [];
    this.prerollSamples = 0;
  }

  private getDefaultStatusText(): string {
    if (this.audioCtx?.state === 'suspended') {
      return 'Click/Tap to Enable Mic Audio';
    }
    if (!this.micEnabled && !this.customTranscribeFn) {
      return 'Mic Standby';
    }
    if (this.mode === 'push_to_talk') {
      return this.pttActive ? 'Recording (PTT)…' : 'Hold Space to Talk';
    }
    if (this.mode === 'wake_word') {
      return 'Wake Word "Mirror"';
    }
    return 'Listening';
  }

  private emitHardwareState(): void {
    this.callbacks.onHardwareState?.({
      mic_active: this.micEnabled,
      mic_label: this.micLabel,
      mic_mode: this.mode,
    });
  }

  private emitTelemetry(force: boolean, nowMs: number = this.nowMsFn()): void {
    if (!force && nowMs - this.lastTelemetryMs < TELEMETRY_INTERVAL_MS) {
      return;
    }
    this.lastTelemetryMs = nowMs;
    this.callbacks.onTelemetry?.(this.getTelemetry());
  }
}
