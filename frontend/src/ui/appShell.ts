import { normalizeBackendOrigin } from '../api/backendConfig.js';
import type {
  AudioGateTelemetry,
  ListeningMode,
  MediaDeviceOption,
  MirrorTheme,
  RuntimeEngineMode,
} from '../types/mirror.js';

export type AppView = 'mirror' | 'atlas';

export interface AppShellCallbacks {
  onSwitchView: (view: AppView) => void;
  onToggleTheme: () => void;
  onVoiceClick: () => void;
  onSelectListeningMode: (mode: ListeningMode) => void;
  onPushToTalkChange: (active: boolean) => void;
  onOpenDeviceSettings: () => Promise<MediaDeviceOption[]> | MediaDeviceOption[];
  onSelectDevices: (devices: { videoDeviceId?: string; audioDeviceId?: string }) => void;
  onToggleCamera: () => void;
  onPointMode: () => void;
  onReset3D: () => void;
  onClear3D: () => void;
  onSnapshot: () => void;
  onConnectBackend?: (backendUrl: string) => void;
  onResetBackend?: () => void;
}

const SQUIGGLE_UNDERLINE_SVG = `
  <svg class="nav-underline" viewBox="0 0 80 10" preserveAspectRatio="none" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" aria-hidden="true">
    <path d="M3 6.5c18-4 36 2.5 54-1.5 7-1.5 14-1 20 1"/>
  </svg>
`;

export class AppShell {
  readonly root: HTMLElement;
  readonly mirrorStudioEl: HTMLElement;
  readonly mirrorStageEl: HTMLElement;
  readonly stageStatusPillEl: HTMLElement;
  readonly toolbarSlotEl: HTMLElement;
  readonly mainGridEl: HTMLElement;

  private tabMirrorBtn!: HTMLButtonElement;
  private tabAtlasBtn!: HTMLButtonElement;
  private runtimeModeBadgeEl!: HTMLElement;
  private backendConnectWrapEl!: HTMLElement;
  private backendConnectBtn!: HTMLButtonElement;
  private backendConnectLabelEl!: HTMLElement;
  private backendPopoverEl!: HTMLElement;
  private backendFormEl!: HTMLFormElement;
  private backendUrlInputEl!: HTMLInputElement;
  private backendResetBtn!: HTMLButtonElement;
  private backendStatusNoteEl!: HTMLElement;
  private themeToggleBtn!: HTMLButtonElement;
  private snapshotCountEl!: HTMLElement;
  private heroCameraBtn!: HTMLButtonElement;
  private toolbarCameraBtn!: HTMLButtonElement;
  private voiceBtn!: HTMLButtonElement;
  private voiceLabelEl!: HTMLElement;

  // Audio Gate & Listening Mode controls
  private audioGatePillEl!: HTMLElement;
  private audioGateDotEl!: HTMLElement;
  private audioRmsFillEl!: HTMLElement;
  private audioGateStatusEl!: HTMLElement;
  private micModeBtns = new Map<ListeningMode, HTMLButtonElement>();
  private pttHoldBtn!: HTMLButtonElement;

  // Device Settings Popover
  private deviceSettingsWrapEl!: HTMLElement;
  private deviceSettingsBtn!: HTMLButtonElement;
  private devicePopoverEl!: HTMLElement;
  private cameraSelectEl!: HTMLSelectElement;
  private micSelectEl!: HTMLSelectElement;
  private deviceNoteEl!: HTMLElement;

  // Status Toast
  private statusToastEl!: HTMLElement;
  private toastTimer: ReturnType<typeof setTimeout> | null = null;

  private runtimeMode: RuntimeEngineMode = 'local';
  private currentListeningMode: ListeningMode = 'continuous';
  private pttKeyDown = false;
  private pttPointerDown = false;

  private callbacks: AppShellCallbacks;

  private readonly handleKeyDown = (ev: KeyboardEvent) => {
    if (this.currentListeningMode !== 'push_to_talk' || ev.code !== 'Space') return;
    const activeTag = document.activeElement?.tagName;
    const targetTag = (ev.target as HTMLElement | null)?.tagName;
    if (
      activeTag === 'INPUT' ||
      activeTag === 'SELECT' ||
      activeTag === 'TEXTAREA' ||
      targetTag === 'INPUT' ||
      targetTag === 'SELECT' ||
      targetTag === 'TEXTAREA'
    ) {
      return;
    }
    ev.preventDefault();
    if (ev.repeat || this.pttKeyDown) return;
    this.pttKeyDown = true;
    this.setPttVisualActive(true);
    this.callbacks.onPushToTalkChange(true);
  };

  private readonly handleKeyUp = (ev: KeyboardEvent) => {
    if (ev.code !== 'Space' || !this.pttKeyDown) return;
    ev.preventDefault();
    this.pttKeyDown = false;
    this.setPttVisualActive(false);
    this.callbacks.onPushToTalkChange(false);
  };

  private readonly handleWindowBlur = () => {
    if (this.pttKeyDown) {
      this.pttKeyDown = false;
      this.setPttVisualActive(false);
      this.callbacks.onPushToTalkChange(false);
    }
  };

  private readonly handleDocumentClick = (ev: MouseEvent) => {
    const target = ev.target as Node | null;
    if (!this.devicePopoverEl.classList.contains('is-hidden')) {
      if (target && !this.deviceSettingsWrapEl.contains(target)) {
        this.devicePopoverEl.classList.add('is-hidden');
        this.deviceSettingsBtn.setAttribute('aria-expanded', 'false');
      }
    }
    if (!this.backendPopoverEl.classList.contains('is-hidden')) {
      if (target && !this.backendConnectWrapEl.contains(target)) {
        this.backendPopoverEl.classList.add('is-hidden');
        this.backendConnectBtn.setAttribute('aria-expanded', 'false');
      }
    }
  };

  constructor(mountEl: HTMLElement, callbacks: AppShellCallbacks) {
    this.callbacks = callbacks;
    this.root = document.createElement('div');
    this.root.className = 'app-shell';

    // 1. Minimal Editorial Header Bar
    const header = document.createElement('header');
    header.className = 'app-header';
    header.innerHTML = `
      <div class="brand-lockup">
        <span class="brand-emblem" aria-hidden="true">
          <svg viewBox="0 0 32 32" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <rect x="6" y="4" width="20" height="24" rx="8"/>
            <path d="M11 10l4-3m-4 8l7-5"/>
            <circle cx="21" cy="21" r="2.2" fill="currentColor"/>
          </svg>
        </span>
        <div class="brand-text">
          <h1 class="brand-title">Magic Mirror</h1>
          <span class="brand-sub">Camera &amp; Voice 3D Studio</span>
        </div>
      </div>

      <nav class="header-tabs" aria-label="Primary Views">
        <button type="button" class="nav-link-doodle is-active" data-testid="tab-mirror" aria-pressed="true">
          <span>Mirror Studio</span>
          ${SQUIGGLE_UNDERLINE_SVG}
        </button>
        <button type="button" class="nav-link-doodle" data-testid="tab-atlas" aria-pressed="false">
          <span>3D Concept Atlas (220)</span>
          ${SQUIGGLE_UNDERLINE_SVG}
        </button>
      </nav>

      <div class="header-utilities">
        <span class="runtime-mode-badge" data-testid="runtime-mode-badge" title="Active Execution Engine">
          Detecting Engine…
        </span>
        <div class="backend-connect-wrap">
          <button
            type="button"
            class="doodle-btn doodle-btn--compact backend-connect-btn"
            data-testid="backend-connect-btn"
            aria-expanded="false"
            aria-haspopup="dialog"
            title="Configure Python Backend URL"
          >
            <span data-role="backend-connect-label">Backend</span>
          </button>
          <div class="doodle-card backend-connect-popover is-hidden" data-testid="backend-connect-popover" role="dialog" aria-label="Connect Python Backend URL">
            <form class="backend-connect-form" data-role="backend-connect-form">
              <label class="mono-label" for="backend-url-input">Python Backend URL</label>
              <input
                id="backend-url-input"
                type="url"
                class="doodle-input backend-url-input"
                data-testid="backend-url-input"
                placeholder="https://your-tunnel.trycloudflare.com"
                autocomplete="off"
                spellcheck="false"
              />
              <div class="backend-connect-actions">
                <button type="submit" class="doodle-btn doodle-btn--compact doodle-btn--primary" data-testid="backend-url-submit">Connect</button>
                <button type="button" class="doodle-btn doodle-btn--compact" data-testid="backend-url-reset">Use Local</button>
              </div>
              <p class="device-settings-note" data-role="backend-status-note">Auto-detecting backend origin…</p>
            </form>
          </div>
        </div>
        <span class="snapshot-badge" title="Captured Mirror Snapshots">
          <svg class="doodle-icon" viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <rect x="3" y="4" width="18" height="16" rx="2"/>
            <circle cx="12" cy="11" r="3"/>
          </svg>
          <span data-testid="snapshot-count">0</span>
        </span>
        <button type="button" class="doodle-btn doodle-btn--compact" data-testid="theme-toggle" aria-label="Toggle Light or Dark Ink Theme">
          <svg class="doodle-icon" viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <circle cx="12" cy="12" r="4"/>
            <path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>
          </svg>
          <span data-role="theme-label">Ink Light</span>
        </button>
      </div>
    `;

    this.tabMirrorBtn = header.querySelector('[data-testid="tab-mirror"]') as HTMLButtonElement;
    this.tabAtlasBtn = header.querySelector('[data-testid="tab-atlas"]') as HTMLButtonElement;
    this.runtimeModeBadgeEl = header.querySelector('[data-testid="runtime-mode-badge"]') as HTMLElement;
    this.backendConnectWrapEl = header.querySelector('.backend-connect-wrap') as HTMLElement;
    this.backendConnectBtn = header.querySelector('[data-testid="backend-connect-btn"]') as HTMLButtonElement;
    this.backendConnectLabelEl = header.querySelector('[data-role="backend-connect-label"]') as HTMLElement;
    this.backendPopoverEl = header.querySelector('[data-testid="backend-connect-popover"]') as HTMLElement;
    this.backendFormEl = header.querySelector('[data-role="backend-connect-form"]') as HTMLFormElement;
    this.backendUrlInputEl = header.querySelector('[data-testid="backend-url-input"]') as HTMLInputElement;
    this.backendResetBtn = header.querySelector('[data-testid="backend-url-reset"]') as HTMLButtonElement;
    this.backendStatusNoteEl = header.querySelector('[data-role="backend-status-note"]') as HTMLElement;
    this.themeToggleBtn = header.querySelector('[data-testid="theme-toggle"]') as HTMLButtonElement;
    this.snapshotCountEl = header.querySelector('[data-testid="snapshot-count"]') as HTMLElement;

    this.tabMirrorBtn.addEventListener('click', () => this.callbacks.onSwitchView('mirror'));
    this.tabAtlasBtn.addEventListener('click', () => this.callbacks.onSwitchView('atlas'));
    this.themeToggleBtn.addEventListener('click', () => this.callbacks.onToggleTheme());

    this.backendConnectBtn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      const willOpen = this.backendPopoverEl.classList.contains('is-hidden');
      this.backendPopoverEl.classList.toggle('is-hidden', !willOpen);
      this.backendConnectBtn.setAttribute('aria-expanded', String(willOpen));
      if (willOpen) {
        this.backendUrlInputEl.focus();
      }
    });

    this.backendFormEl.addEventListener('submit', (ev) => {
      ev.preventDefault();
      const normalized = normalizeBackendOrigin(this.backendUrlInputEl.value);
      if (!normalized) {
        this.showToast('Enter a valid http:// or https:// backend URL.', 'warn');
        return;
      }
      this.backendPopoverEl.classList.add('is-hidden');
      this.backendConnectBtn.setAttribute('aria-expanded', 'false');
      this.callbacks.onConnectBackend?.(normalized);
    });

    this.backendResetBtn.addEventListener('click', () => {
      this.backendUrlInputEl.value = '';
      this.backendPopoverEl.classList.add('is-hidden');
      this.backendConnectBtn.setAttribute('aria-expanded', 'false');
      this.callbacks.onResetBackend?.();
    });

    // 2. Main Workspace Container
    const main = document.createElement('main');
    main.className = 'app-main';

    // View 1: Mirror Studio
    this.mirrorStudioEl = document.createElement('div');
    this.mirrorStudioEl.className = 'mirror-studio';

    // 2a. Monochrome Editorial Doodle Hero Banner
    const hero = document.createElement('section');
    hero.className = 'editorial-hero';
    hero.setAttribute('aria-label', 'Magic Mirror Overview');
    hero.innerHTML = `
      <div class="editorial-hero-art" aria-hidden="true">
        <svg viewBox="0 0 160 175" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="56" cy="30" r="11"/>
          <path d="M48 25c4-5 12-5 16 0"/>
          <path d="M44 46c0-4 24-4 24 0l2 34H42l2-34Z"/>
          <path d="M44 50l-12 20 14 4"/>
          <path d="M68 50l14 14-12 8"/>
          <rect x="74" y="54" width="22" height="16" rx="2" fill="currentColor"/>
          <path d="M46 80l-2 54h10l4-32 4 32h10l-2-54Z" fill="currentColor"/>
          <path d="M42 134c-4 2-6 6-2 7h12"/>
          <path d="M64 134c4 2 6 6 2 7H54"/>
          <rect x="112" y="122" width="20" height="18" rx="3" fill="currentColor"/>
          <path d="M122 122v-24m0 14c-8-4-12-10-10-16 6 2 10 8 10 16Zm0-6c8-4 12-10 10-16-6 2-10 8-10 16Z"/>
        </svg>
      </div>

      <div class="editorial-hero-center">
        <svg class="hero-squiggle-crown" viewBox="0 0 64 18" width="52" height="15" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M4 14l8-10 9 10 9-10 9 10 9-10 10 10"/>
        </svg>
        <h2 class="hero-headline">
          <span class="hero-tilted-strip">Where Your Mirror</span>
          <span class="hero-subline">Meets 3D Reality</span>
        </h2>
        <p class="hero-copy">
          Turn on your live camera, speak naturally, or summon any model from the 3D Atlas onto your mirror.
        </p>
        <div class="hero-cta-row">
          <button type="button" class="doodle-oval-cta" data-testid="hero-camera-btn">
            <svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M23 7l-7 5 7 5V7z"/>
              <rect x="1" y="5" width="15" height="14" rx="2"/>
            </svg>
            <span data-role="hero-camera-label">Start Live Camera</span>
          </button>
        </div>
      </div>

      <div class="editorial-hero-art" aria-hidden="true">
        <svg viewBox="0 0 160 175" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M26 24c10 14 24 6 18-4-6-8-14 4-4 14 10 8 22 4 28-6"/>
          <path d="M84 44c14-14 26-14 34 0 6 14 6 38 0 56H84c-6-18-6-42 0-56Z"/>
          <circle cx="101" cy="64" r="9" fill="currentColor"/>
          <path d="M80 86l-10 18h14m34-18l10 18h-14"/>
          <path d="M48 104h86v10H48z"/>
          <path d="M58 114v28m66-28v28"/>
          <path d="M126 104v-18m0 10c-6-3-9-8-7-13 5 2 7 7 7 13Zm0-4c6-3 9-8 7-13-5 2-7 7-7 13Z"/>
        </svg>
      </div>
    `;
    this.heroCameraBtn = hero.querySelector('[data-testid="hero-camera-btn"]') as HTMLButtonElement;
    this.heroCameraBtn.addEventListener('click', () => this.callbacks.onToggleCamera());

    this.mainGridEl = document.createElement('div');
    this.mainGridEl.className = 'mirror-layout-grid';

    const leftCol = document.createElement('div');
    leftCol.className = 'mirror-stage-column';

    // Stage container (Live Camera + 3D AR Viewport)
    this.mirrorStageEl = document.createElement('div');
    this.mirrorStageEl.className = 'mirror-stage doodle-card';
    this.mirrorStageEl.setAttribute('data-testid', 'mirror-stage');

    this.stageStatusPillEl = document.createElement('div');
    this.stageStatusPillEl.className = 'stage-status-pill';
    this.stageStatusPillEl.textContent = 'Connecting to Mirror…';
    this.mirrorStageEl.appendChild(this.stageStatusPillEl);

    // Mirror Camera, Voice & AR Controls Bar (no typing box)
    this.toolbarSlotEl = document.createElement('div');
    this.toolbarSlotEl.className = 'toolbar-slot';
    const controlsBar = document.createElement('div');
    controlsBar.className = 'mirror-controls-bar';
    controlsBar.setAttribute('aria-label', 'Magic Mirror Camera, Voice and AR Controls');
    controlsBar.innerHTML = `
      <div class="mirror-controls-group">
        <button type="button" class="doodle-btn doodle-btn--primary" data-testid="mirror-camera-btn">
          <svg class="doodle-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M23 7l-7 5 7 5V7z"/>
            <rect x="1" y="5" width="15" height="14" rx="2"/>
          </svg>
          <span data-role="toolbar-camera-label">Start Camera</span>
        </button>

        <button type="button" class="doodle-btn" data-testid="voice-sim-btn">
          <svg class="doodle-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/>
            <path d="M19 10v2a7 7 0 0 1-14 0v-2"/>
            <line x1="12" x2="12" y1="19" y2="22"/>
          </svg>
          <span data-role="voice-label">Start Mic</span>
        </button>

        <button type="button" class="doodle-btn" data-testid="mirror-point-btn" title="Click anywhere on the mirror to place 3D objects">
          <svg class="doodle-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <circle cx="12" cy="12" r="7"/>
            <circle cx="12" cy="12" r="2"/>
            <path d="M12 2v3m0 14v3M2 12h3m14 0h3"/>
          </svg>
          <span>Point &amp; Place</span>
        </button>
      </div>

      <div class="mirror-controls-group">
        <button type="button" class="doodle-btn" data-testid="mirror-reset-3d">
          <svg class="doodle-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M3 12a9 9 0 1 0 3-6.7L3 8"/>
            <path d="M3 3v5h5"/>
          </svg>
          <span>Reset 3D</span>
        </button>
        <button type="button" class="doodle-btn" data-testid="mirror-clear-3d">
          <svg class="doodle-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M3 6h18"/>
            <path d="M8 6V4h8v2"/>
            <path d="M19 6l-1 14H6L5 6"/>
          </svg>
          <span>Clear 3D</span>
        </button>
        <button type="button" class="doodle-btn" data-testid="mirror-snapshot-btn">
          <svg class="doodle-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
            <circle cx="12" cy="13" r="4"/>
          </svg>
          <span>Capture Snapshot</span>
        </button>
        <div class="device-settings-wrap">
          <button type="button" class="doodle-btn doodle-btn--compact" data-testid="device-settings-btn" aria-expanded="false" aria-haspopup="dialog">
            <svg class="doodle-icon" viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <circle cx="12" cy="12" r="3"/>
              <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z"/>
            </svg>
            <span>Devices</span>
          </button>
          <div class="doodle-card device-settings-popover is-hidden" data-testid="device-settings-popover" role="dialog" aria-label="Camera and Microphone Device Settings">
            <div class="device-popover-field">
              <label class="mono-label" for="camera-device-select">Camera</label>
              <select id="camera-device-select" class="device-select" data-testid="camera-device-select"></select>
            </div>
            <div class="device-popover-field">
              <label class="mono-label" for="mic-device-select">Microphone</label>
              <select id="mic-device-select" class="device-select" data-testid="mic-device-select"></select>
            </div>
            <p class="device-settings-note" data-role="device-settings-note">Select browser camera and microphone devices.</p>
          </div>
        </div>
      </div>

      <div class="audio-gate-pill" data-testid="audio-gate-pill" aria-label="Microphone Gate and Listening Mode">
        <div class="audio-gate-meter-wrap">
          <span class="audio-gate-dot" data-role="audio-gate-dot" aria-hidden="true"></span>
          <div class="audio-rms-track" aria-hidden="true">
            <div class="audio-rms-fill" data-role="audio-rms-fill"></div>
          </div>
          <span class="audio-gate-status" data-role="audio-gate-status">Listening</span>
        </div>
        <div class="mic-mode-group" role="group" aria-label="Listening Mode">
          <button type="button" class="doodle-btn doodle-btn--compact is-active" data-testid="mic-mode-continuous" aria-pressed="true">Always-On</button>
          <button type="button" class="doodle-btn doodle-btn--compact" data-testid="mic-mode-wake_word" aria-pressed="false">Wake "Mirror"</button>
          <button type="button" class="doodle-btn doodle-btn--compact" data-testid="mic-mode-push_to_talk" aria-pressed="false">Push-to-Talk</button>
        </div>
        <button type="button" class="doodle-btn doodle-btn--compact doodle-btn--primary ptt-hold-btn is-hidden" data-testid="ptt-hold-btn">
          Hold to Speak (Space)
        </button>
      </div>
    `;

    this.toolbarCameraBtn = controlsBar.querySelector('[data-testid="mirror-camera-btn"]') as HTMLButtonElement;
    this.voiceBtn = controlsBar.querySelector('[data-testid="voice-sim-btn"]') as HTMLButtonElement;
    this.voiceLabelEl = this.voiceBtn.querySelector('[data-role="voice-label"]') as HTMLElement;

    this.audioGatePillEl = controlsBar.querySelector('[data-testid="audio-gate-pill"]') as HTMLElement;
    this.audioGateDotEl = controlsBar.querySelector('[data-role="audio-gate-dot"]') as HTMLElement;
    this.audioRmsFillEl = controlsBar.querySelector('[data-role="audio-rms-fill"]') as HTMLElement;
    this.audioGateStatusEl = controlsBar.querySelector('[data-role="audio-gate-status"]') as HTMLElement;
    this.pttHoldBtn = controlsBar.querySelector('[data-testid="ptt-hold-btn"]') as HTMLButtonElement;

    for (const mode of ['continuous', 'wake_word', 'push_to_talk'] as const) {
      const btn = controlsBar.querySelector(`[data-testid="mic-mode-${mode}"]`) as HTMLButtonElement;
      btn.addEventListener('click', () => {
        this.setListeningMode(mode);
        this.callbacks.onSelectListeningMode(mode);
      });
      this.micModeBtns.set(mode, btn);
    }

    this.pttHoldBtn.addEventListener('pointerdown', (ev) => {
      ev.preventDefault();
      if (this.pttPointerDown) return;
      this.pttPointerDown = true;
      this.setPttVisualActive(true);
      this.callbacks.onPushToTalkChange(true);
    });
    const endPointerPtt = () => {
      if (!this.pttPointerDown) return;
      this.pttPointerDown = false;
      this.setPttVisualActive(false);
      this.callbacks.onPushToTalkChange(false);
    };
    this.pttHoldBtn.addEventListener('pointerup', endPointerPtt);
    this.pttHoldBtn.addEventListener('pointercancel', endPointerPtt);
    this.pttHoldBtn.addEventListener('pointerleave', endPointerPtt);

    this.deviceSettingsWrapEl = controlsBar.querySelector('.device-settings-wrap') as HTMLElement;
    this.deviceSettingsBtn = controlsBar.querySelector('[data-testid="device-settings-btn"]') as HTMLButtonElement;
    this.devicePopoverEl = controlsBar.querySelector('[data-testid="device-settings-popover"]') as HTMLElement;
    this.cameraSelectEl = controlsBar.querySelector('[data-testid="camera-device-select"]') as HTMLSelectElement;
    this.micSelectEl = controlsBar.querySelector('[data-testid="mic-device-select"]') as HTMLSelectElement;
    this.deviceNoteEl = controlsBar.querySelector('[data-role="device-settings-note"]') as HTMLElement;

    this.deviceSettingsBtn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      const willOpen = this.devicePopoverEl.classList.contains('is-hidden');
      this.devicePopoverEl.classList.toggle('is-hidden', !willOpen);
      this.deviceSettingsBtn.setAttribute('aria-expanded', String(willOpen));
      if (willOpen) {
        void Promise.resolve(this.callbacks.onOpenDeviceSettings()).then((devices) => {
          this.populateDevices(devices);
        });
      }
    });

    this.cameraSelectEl.addEventListener('change', () => {
      if (this.runtimeMode === 'local') return;
      this.callbacks.onSelectDevices({ videoDeviceId: this.cameraSelectEl.value });
    });
    this.micSelectEl.addEventListener('change', () => {
      if (this.runtimeMode === 'local') return;
      this.callbacks.onSelectDevices({ audioDeviceId: this.micSelectEl.value });
    });

    this.statusToastEl = document.createElement('div');
    this.statusToastEl.className = 'doodle-card status-toast is-hidden';
    this.statusToastEl.setAttribute('data-testid', 'status-toast');
    this.statusToastEl.setAttribute('role', 'status');
    this.statusToastEl.setAttribute('aria-live', 'polite');

    if (typeof window !== 'undefined') {
      window.addEventListener('keydown', this.handleKeyDown);
      window.addEventListener('keyup', this.handleKeyUp);
      window.addEventListener('blur', this.handleWindowBlur);
    }
    if (typeof document !== 'undefined') {
      document.addEventListener('click', this.handleDocumentClick);
    }

    this.toolbarCameraBtn.addEventListener('click', () => this.callbacks.onToggleCamera());
    this.voiceBtn.addEventListener('click', () => this.callbacks.onVoiceClick());
    controlsBar
      .querySelector('[data-testid="mirror-point-btn"]')
      ?.addEventListener('click', () => this.callbacks.onPointMode());
    controlsBar
      .querySelector('[data-testid="mirror-reset-3d"]')
      ?.addEventListener('click', () => this.callbacks.onReset3D());
    controlsBar
      .querySelector('[data-testid="mirror-clear-3d"]')
      ?.addEventListener('click', () => this.callbacks.onClear3D());
    controlsBar
      .querySelector('[data-testid="mirror-snapshot-btn"]')
      ?.addEventListener('click', () => this.callbacks.onSnapshot());

    this.toolbarSlotEl.appendChild(controlsBar);

    leftCol.append(this.mirrorStageEl, this.toolbarSlotEl);
    this.mainGridEl.appendChild(leftCol);
    this.mirrorStudioEl.append(hero, this.mainGridEl);

    main.appendChild(this.mirrorStudioEl);
    this.root.append(header, main, this.statusToastEl);
    mountEl.replaceChildren(this.root);
  }

  getMainContainer(): HTMLElement {
    return this.root.querySelector('.app-main') as HTMLElement;
  }

  setAtlasCount(count: number): void {
    const label = this.tabAtlasBtn.querySelector('span');
    if (label) {
      label.textContent = `3D Concept Atlas (${count})`;
    }
  }

  setView(view: AppView): void {
    const isMirror = view === 'mirror';
    this.mirrorStudioEl.classList.toggle('is-hidden', !isMirror);

    this.tabMirrorBtn.classList.toggle('is-active', isMirror);
    this.tabMirrorBtn.setAttribute('aria-pressed', String(isMirror));

    this.tabAtlasBtn.classList.toggle('is-active', !isMirror);
    this.tabAtlasBtn.setAttribute('aria-pressed', String(!isMirror));
  }

  setTheme(theme: MirrorTheme): void {
    document.body.dataset.theme = theme;
    const label = this.themeToggleBtn.querySelector('[data-role="theme-label"]');
    if (label) {
      label.textContent = theme === 'chalkboard' ? 'Ink Dark' : 'Ink Light';
    }
  }

  setCameraStatus(active: boolean): void {
    this.heroCameraBtn.classList.toggle('is-live', active);
    const heroLabel = this.heroCameraBtn.querySelector('[data-role="hero-camera-label"]');
    if (heroLabel) {
      heroLabel.textContent = active ? 'Camera Live · Stop' : 'Start Live Camera';
    }

    this.toolbarCameraBtn.classList.toggle('is-active', active);
    const tbLabel = this.toolbarCameraBtn.querySelector('[data-role="toolbar-camera-label"]');
    if (tbLabel) {
      tbLabel.textContent = active ? 'Stop Camera' : 'Start Camera';
    }
  }

  setSnapshotCount(count: number): void {
    this.snapshotCountEl.textContent = String(count);
  }

  setStageStatus(text: string): void {
    this.stageStatusPillEl.textContent = text;
  }

  setVoiceStatus(
    listening: boolean,
    _supported: boolean,
    label: string,
    mode: ListeningMode = this.currentListeningMode
  ): void {
    this.voiceBtn.classList.toggle('is-active', listening);
    this.voiceBtn.setAttribute('aria-pressed', String(listening));
    this.voiceBtn.title = label;
    if (!listening) {
      this.voiceLabelEl.textContent = 'Start Mic';
    } else if (mode === 'wake_word') {
      this.voiceLabelEl.textContent = 'Wake Mic On';
    } else if (mode === 'push_to_talk') {
      this.voiceLabelEl.textContent = 'PTT Mic Ready';
    } else {
      this.voiceLabelEl.textContent = 'Mic Always On';
    }
  }

  setRuntimeMode(mode: RuntimeEngineMode): void {
    this.runtimeMode = mode;
    const isWeb = mode === 'web';
    this.root.classList.toggle('is-web-mode', isWeb);
    this.root.classList.toggle('is-local-mode', !isWeb);
    this.mirrorStageEl.classList.toggle('is-web-mode', isWeb);
    this.mirrorStageEl.classList.toggle('is-local-mode', !isWeb);
    this.runtimeModeBadgeEl.textContent = isWeb ? 'Web Edge Engine' : 'Local Python Engine';

    this.cameraSelectEl.disabled = !isWeb;
    this.micSelectEl.disabled = !isWeb;
    this.deviceNoteEl.textContent = isWeb
      ? 'Select browser camera and microphone devices.'
      : 'Hardware devices are managed by the local Python server';
  }

  setBackendConnectionInfo(
    mode: RuntimeEngineMode,
    origin: string,
    configuredOrigin?: string | null
  ): void {
    const cleanOrigin = origin.trim();
    const displayUrl = cleanOrigin || configuredOrigin?.trim() || '';
    if (displayUrl && !this.backendUrlInputEl.value) {
      this.backendUrlInputEl.value = displayUrl;
    }

    if (mode === 'local') {
      let hostLabel = 'Same-Origin';
      if (cleanOrigin) {
        try {
          const host = new URL(cleanOrigin).host;
          hostLabel = host.endsWith('.trycloudflare.com') ? 'Tunnel Live' : host;
        } catch {
          hostLabel = 'Connected';
        }
      }
      const fullLabel = cleanOrigin || (typeof window !== 'undefined' ? window.location.origin : 'same-origin');
      this.runtimeModeBadgeEl.title = `Local Python Engine (${fullLabel})`;
      this.backendConnectLabelEl.textContent = hostLabel;
      this.backendConnectBtn.title = `Connected backend: ${fullLabel}`;
      this.backendConnectBtn.classList.add('is-active');
      this.backendStatusNoteEl.textContent = `Connected to ${fullLabel}`;
    } else {
      this.runtimeModeBadgeEl.title = 'Web Edge Engine (100% Online Browser Mode)';
      this.backendConnectLabelEl.textContent = 'Connect Backend';
      this.backendConnectBtn.title = 'Connect to a running mirror_server.py or Cloudflare tunnel URL';
      this.backendConnectBtn.classList.remove('is-active');
      this.backendStatusNoteEl.textContent = displayUrl
        ? `Unable to reach ${displayUrl}; running in Web Edge mode.`
        : '100% Online Web Mode — Camera, Hand Tracking, Whisper WASM & 220 3D models run locally in your browser.';
    }
  }

  setListeningMode(mode: ListeningMode): void {
    this.currentListeningMode = mode;
    for (const [key, btn] of this.micModeBtns.entries()) {
      const active = key === mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }
    const isPtt = mode === 'push_to_talk';
    this.pttHoldBtn.classList.toggle('is-hidden', !isPtt);
    if (!isPtt) {
      this.pttKeyDown = false;
      this.pttPointerDown = false;
      this.setPttVisualActive(false);
    }
  }

  updateAudioTelemetry(telemetry: AudioGateTelemetry): void {
    if (telemetry.mode !== this.currentListeningMode) {
      this.setListeningMode(telemetry.mode);
    }
    const normalized = Math.max(0, Math.min(1, telemetry.rms / Math.max(0.08, telemetry.onsetThreshold * 3.0)));
    this.audioRmsFillEl.style.width = `${Math.round(normalized * 100)}%`;
    this.audioGateDotEl.classList.toggle('is-speech', Boolean(telemetry.inSpeech));
    this.audioGatePillEl.classList.toggle('is-speech', Boolean(telemetry.inSpeech));
    if (telemetry.statusText) {
      this.audioGateStatusEl.textContent = telemetry.statusText;
    }
  }

  populateDevices(devices: MediaDeviceOption[]): void {
    const cams = devices.filter((d) => d.kind === 'videoinput');
    const mics = devices.filter((d) => d.kind === 'audioinput');
    const prevCam = this.cameraSelectEl.value;
    const prevMic = this.micSelectEl.value;

    this.cameraSelectEl.innerHTML = '';
    if (cams.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = this.runtimeMode === 'local' ? 'Camera Device 0' : 'Default Browser Camera';
      this.cameraSelectEl.appendChild(opt);
    } else {
      for (const cam of cams) {
        const opt = document.createElement('option');
        opt.value = cam.deviceId;
        opt.textContent = cam.label;
        this.cameraSelectEl.appendChild(opt);
      }
      if (prevCam && cams.some((c) => c.deviceId === prevCam)) {
        this.cameraSelectEl.value = prevCam;
      }
    }

    this.micSelectEl.innerHTML = '';
    if (mics.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = this.runtimeMode === 'local' ? 'Mic Device 0' : 'Default Browser Microphone';
      this.micSelectEl.appendChild(opt);
    } else {
      for (const mic of mics) {
        const opt = document.createElement('option');
        opt.value = mic.deviceId;
        opt.textContent = mic.label;
        this.micSelectEl.appendChild(opt);
      }
      if (prevMic && mics.some((m) => m.deviceId === prevMic)) {
        this.micSelectEl.value = prevMic;
      }
    }
  }

  showToast(message: string, level: 'info' | 'warn' | 'error' = 'info'): void {
    if (!message.trim()) return;
    if (this.toastTimer !== null) {
      clearTimeout(this.toastTimer);
      this.toastTimer = null;
    }
    this.statusToastEl.textContent = message;
    this.statusToastEl.dataset.level = level;
    this.statusToastEl.classList.remove('is-hidden');
    this.toastTimer = setTimeout(() => {
      this.statusToastEl.classList.add('is-hidden');
      this.toastTimer = null;
    }, 4000);
  }

  destroy(): void {
    if (this.toastTimer !== null) {
      clearTimeout(this.toastTimer);
      this.toastTimer = null;
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener('keydown', this.handleKeyDown);
      window.removeEventListener('keyup', this.handleKeyUp);
      window.removeEventListener('blur', this.handleWindowBlur);
    }
    if (typeof document !== 'undefined') {
      document.removeEventListener('click', this.handleDocumentClick);
    }
  }

  private setPttVisualActive(active: boolean): void {
    this.pttHoldBtn.classList.toggle('is-active', active);
    this.pttHoldBtn.setAttribute('aria-pressed', String(active));
    this.pttHoldBtn.textContent = active ? 'Recording… Release to Send' : 'Hold to Speak (Space)';
  }
}
