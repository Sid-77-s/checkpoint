import type { MirrorTheme } from '../types/mirror.js';

export type AppView = 'mirror' | 'atlas';

export interface AppShellCallbacks {
  onSwitchView: (view: AppView) => void;
  onToggleTheme: () => void;
  onVoiceClick: () => void;
  onToggleCamera: () => void;
  onPointMode: () => void;
  onReset3D: () => void;
  onClear3D: () => void;
  onSnapshot: () => void;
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
  private themeToggleBtn!: HTMLButtonElement;
  private snapshotCountEl!: HTMLElement;
  private heroCameraBtn!: HTMLButtonElement;
  private toolbarCameraBtn!: HTMLButtonElement;
  private voiceBtn!: HTMLButtonElement;
  private voiceLabelEl!: HTMLElement;

  private callbacks: AppShellCallbacks;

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
    this.themeToggleBtn = header.querySelector('[data-testid="theme-toggle"]') as HTMLButtonElement;
    this.snapshotCountEl = header.querySelector('[data-testid="snapshot-count"]') as HTMLElement;

    this.tabMirrorBtn.addEventListener('click', () => this.callbacks.onSwitchView('mirror'));
    this.tabAtlasBtn.addEventListener('click', () => this.callbacks.onSwitchView('atlas'));
    this.themeToggleBtn.addEventListener('click', () => this.callbacks.onToggleTheme());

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
      </div>
    `;

    this.toolbarCameraBtn = controlsBar.querySelector('[data-testid="mirror-camera-btn"]') as HTMLButtonElement;
    this.voiceBtn = controlsBar.querySelector('[data-testid="voice-sim-btn"]') as HTMLButtonElement;
    this.voiceLabelEl = this.voiceBtn.querySelector('[data-role="voice-label"]') as HTMLElement;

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
    this.root.append(header, main);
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

  setVoiceStatus(listening: boolean, _supported: boolean, label: string): void {
    this.voiceBtn.classList.toggle('is-active', listening);
    this.voiceBtn.setAttribute('aria-pressed', String(listening));
    this.voiceBtn.title = label;
    this.voiceLabelEl.textContent = listening ? 'Mic Always On' : 'Start Mic';
  }
}
