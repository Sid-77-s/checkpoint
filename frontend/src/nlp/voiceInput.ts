export type VoiceMode = 'whisper';

export interface VoiceStatus {
  supported: boolean;
  listening: boolean;
  mode: VoiceMode;
  label: string;
}

export interface VoiceInputCallbacks {
  onToggleRequested?: (nextEnabled: boolean) => void;
  onStatusChange?: (status: VoiceStatus) => void;
}

/**
 * Thin state adapter for the Python backend's continuous Whisper microphone loop.
 * Browser-side speech APIs are intentionally omitted; all transcription runs on the backend.
 */
export class VoiceInputController {
  private callbacks: VoiceInputCallbacks;
  private listening = false;
  private label = 'Whisper Mic Connecting…';

  constructor(callbacks: VoiceInputCallbacks = {}) {
    this.callbacks = callbacks;
  }

  getStatus(): VoiceStatus {
    return {
      supported: true,
      listening: this.listening,
      mode: 'whisper',
      label: this.label,
    };
  }

  setBackendState(listening: boolean, label?: string): void {
    const nextLabel =
      label?.trim() ||
      (listening ? 'Whisper Continuous Mic Active' : 'Whisper Mic Paused');
    if (this.listening === listening && this.label === nextLabel) {
      return;
    }
    this.listening = listening;
    this.label = nextLabel;
    this.callbacks.onStatusChange?.(this.getStatus());
  }

  toggle(): void {
    this.callbacks.onToggleRequested?.(!this.listening);
  }
}
