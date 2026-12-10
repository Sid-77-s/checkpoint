import type { ListeningMode } from '../types/mirror.js';

export type VoiceMode = ListeningMode;

export interface VoiceStatus {
  supported: boolean;
  listening: boolean;
  mode: VoiceMode;
  pttActive: boolean;
  label: string;
}

export interface VoiceInputCallbacks {
  onToggleRequested?: (nextEnabled: boolean) => void;
  onStatusChange?: (status: VoiceStatus) => void;
}

/**
 * Thin state adapter for Whisper / WebAudio microphone pipelines.
 * Never uses browser Web Speech API; all transcription runs via local Python Whisper
 * or in-browser Whisper WASM + WebAudio adaptive VAD.
 */
export class VoiceInputController {
  private callbacks: VoiceInputCallbacks;
  private listening = false;
  private mode: VoiceMode = 'continuous';
  private pttActive = false;
  private label = 'Whisper Mic Connecting…';

  constructor(callbacks: VoiceInputCallbacks = {}) {
    this.callbacks = callbacks;
  }

  getStatus(): VoiceStatus {
    return {
      supported: true,
      listening: this.listening,
      mode: this.mode,
      pttActive: this.pttActive,
      label: this.label,
    };
  }

  setBackendState(
    listening: boolean,
    label?: string,
    mode?: VoiceMode,
    pttActive?: boolean
  ): void {
    const nextMode = mode ?? this.mode;
    const nextPtt = pttActive ?? (nextMode === 'push_to_talk' ? this.pttActive : false);
    const defaultLabel = !listening
      ? 'Mic Paused'
      : nextMode === 'wake_word'
        ? 'Wake "Mirror" Active'
        : nextMode === 'push_to_talk'
          ? nextPtt
            ? 'Recording (PTT)…'
            : 'Hold Space to Talk'
          : 'Mic Always On';
    const nextLabel = label?.trim() || defaultLabel;
    if (
      this.listening === listening &&
      this.mode === nextMode &&
      this.pttActive === nextPtt &&
      this.label === nextLabel
    ) {
      return;
    }
    this.listening = listening;
    this.mode = nextMode;
    this.pttActive = nextPtt;
    this.label = nextLabel;
    this.callbacks.onStatusChange?.(this.getStatus());
  }

  toggle(): void {
    this.callbacks.onToggleRequested?.(!this.listening);
  }
}
