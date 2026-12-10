import type { MirrorAnchorMode, MirrorFeedStatus } from '../mirror/mirrorFeed.js';
import type {
  AnchorType,
  AudioGateTelemetry,
  BackendHardwareState,
  BackendNlpState,
  BackendPipelineEvent,
  BackendStateSnapshot,
  BackendTimelineEntry,
  BackendTranscriptEvent,
  BackendVisionState,
  ListeningMode,
  NormalizedVisionEvent,
  PipelineStepResult,
  TranscriptUpdate,
  VisualPlan,
} from '../types/mirror.js';

export type HudSubTab = 'hud' | 'anchors' | 'timeline' | 'snapshots';

export interface SnapshotItem {
  id: string;
  dataUrl: string;
  caption: string;
  timestampLabel: string;
}

export interface HudPanelCallbacks {
  onSelectAnchor: (mode: MirrorAnchorMode) => void;
  onQuickCommand: (cmd: string) => void;
  onToggleWebcam: () => void;
  onEnterPointMode: () => void;
}

export class HudPanel {
  readonly element: HTMLElement;
  private callbacks: HudPanelCallbacks;

  private mobileTabsEl!: HTMLElement;
  private hudSectionEl!: HTMLElement;
  private anchorsSectionEl!: HTMLElement;
  private timelineSectionEl!: HTMLElement;
  private snapshotsSectionEl!: HTMLElement;

  // HUD fields
  private transcriptTextEl!: HTMLElement;
  private transcriptBadgeEl!: HTMLElement;
  private intentEl!: HTMLElement;
  private entitiesEl!: HTMLElement;
  private corefEl!: HTMLElement;
  private actionEl!: HTMLElement;
  private conceptEl!: HTMLElement;
  private visualIdEl!: HTMLElement;
  private anchorEl!: HTMLElement;
  private reasonEl!: HTMLElement;
  private generationErrorEl!: HTMLElement;
  private confOverallBar!: HTMLElement;
  private confSemanticBar!: HTMLElement;
  private confReferenceBar!: HTMLElement;
  private confSpatialBar!: HTMLElement;
  private confOverallVal!: HTMLElement;
  private confSemanticVal!: HTMLElement;
  private confReferenceVal!: HTMLElement;
  private confSpatialVal!: HTMLElement;

  // Spatial Vision & Controls
  private anchorBtns = new Map<MirrorAnchorMode, HTMLButtonElement>();
  private leftGestureEl!: HTMLElement;
  private rightGestureEl!: HTMLElement;
  private webcamBtn!: HTMLButtonElement;
  private webcamBadgeEl!: HTMLElement;

  // Timeline & Snapshots
  private timelineListEl!: HTMLElement;
  private snapshotsGridEl!: HTMLElement;
  private snapshotsEmptyEl!: HTMLElement;
  private activeMobileTab: HudSubTab = 'hud';
  private hasActiveVisual = false;
  private currentActiveConcept: string | null = null;
  private currentActiveVisualId: string | null = null;
  private lastVisionState: BackendVisionState | null = null;
  private currentListeningMode: ListeningMode = 'continuous';
  private hasTranscriptText = false;

  constructor(callbacks: HudPanelCallbacks) {
    this.callbacks = callbacks;
    this.element = document.createElement('aside');
    this.element.className = 'hud-column';
    this.element.setAttribute('aria-label', 'NLP, Spatial Vision and Pipeline Inspector');

    this.buildDom();
    this.setMobileTab('hud');
  }

  private buildDom(): void {
    // Mobile Sub-Tab Switcher (hidden on Desktop >= 1024px)
    this.mobileTabsEl = document.createElement('div');
    this.mobileTabsEl.className = 'hud-mobile-tabs';
    const tabDefs: Array<{ id: HudSubTab; label: string }> = [
      { id: 'hud', label: 'HUD' },
      { id: 'anchors', label: 'Anchors' },
      { id: 'timeline', label: 'Timeline' },
      { id: 'snapshots', label: 'Snapshots' },
    ];
    for (const def of tabDefs) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'doodle-btn doodle-btn--compact hud-mobile-tab';
      btn.dataset.subtab = def.id;
      btn.textContent = def.label;
      btn.addEventListener('click', () => this.setMobileTab(def.id));
      this.mobileTabsEl.appendChild(btn);
    }

    // Card 1: NLP & Multimodal HUD
    this.hudSectionEl = document.createElement('section');
    this.hudSectionEl.className = 'doodle-card hud-card tape-top-left';
    this.hudSectionEl.dataset.section = 'hud';
    this.hudSectionEl.innerHTML = `
      <div class="card-header">
        <h2 class="card-title">NLP &amp; Multimodal HUD</h2>
        <span class="pill-badge" data-testid="hud-intent">idle · 0%</span>
      </div>
      <div class="hud-transcript-box">
        <div class="hud-transcript-head">
          <span class="mono-label">Transcript</span>
          <span class="status-tag" data-role="transcript-badge">[ready]</span>
        </div>
        <p class="mono-text hud-transcript-text" data-testid="hud-transcript">Listening via Whisper microphone…</p>
      </div>
      <div class="hud-meta-row">
        <div class="hud-meta-chip">
          <span class="mono-label">Entities</span>
          <span class="mono-value" data-role="entities">—</span>
        </div>
        <div class="hud-meta-chip">
          <span class="mono-label">Coref</span>
          <span class="mono-value" data-role="coref">—</span>
        </div>
      </div>
      <div class="plan-grid">
        <div class="plan-cell">
          <span class="mono-label">Action</span>
          <strong class="action-pill" data-testid="hud-action">NONE</strong>
        </div>
        <div class="plan-cell">
          <span class="mono-label">Concept</span>
          <strong class="mono-value" data-testid="hud-concept">—</strong>
        </div>
        <div class="plan-cell">
          <span class="mono-label">Visual ID</span>
          <span class="mono-value mono-truncate" data-testid="hud-visual-id">—</span>
        </div>
        <div class="plan-cell">
          <span class="mono-label">Anchor</span>
          <span class="mono-value" data-testid="hud-anchor">none</span>
        </div>
      </div>
      <div class="confidence-meters">
        <div class="meter-row">
          <span>Overall</span>
          <div class="meter-track"><div class="meter-fill" data-role="bar-overall"></div></div>
          <span class="mono-value" data-role="val-overall">0%</span>
        </div>
        <div class="meter-row">
          <span>Semantic</span>
          <div class="meter-track"><div class="meter-fill" data-role="bar-semantic"></div></div>
          <span class="mono-value" data-role="val-semantic">0%</span>
        </div>
        <div class="meter-row">
          <span>Reference</span>
          <div class="meter-track"><div class="meter-fill" data-role="bar-reference"></div></div>
          <span class="mono-value" data-role="val-reference">0%</span>
        </div>
        <div class="meter-row">
          <span>Spatial</span>
          <div class="meter-track"><div class="meter-fill" data-role="bar-spatial"></div></div>
          <span class="mono-value" data-role="val-spatial">0%</span>
        </div>
      </div>
      <div class="hud-reason-row">
        <span class="mono-label">Reason:</span>
        <span class="mono-text" data-testid="hud-reason">Ready for Whisper voice or Atlas summon.</span>
      </div>
      <div class="hud-error-banner is-hidden" data-testid="hud-generation-error" role="alert"></div>
    `;

    this.transcriptTextEl = this.hudSectionEl.querySelector('[data-testid="hud-transcript"]') as HTMLElement;
    this.transcriptBadgeEl = this.hudSectionEl.querySelector('[data-role="transcript-badge"]') as HTMLElement;
    this.intentEl = this.hudSectionEl.querySelector('[data-testid="hud-intent"]') as HTMLElement;
    this.entitiesEl = this.hudSectionEl.querySelector('[data-role="entities"]') as HTMLElement;
    this.corefEl = this.hudSectionEl.querySelector('[data-role="coref"]') as HTMLElement;
    this.actionEl = this.hudSectionEl.querySelector('[data-testid="hud-action"]') as HTMLElement;
    this.conceptEl = this.hudSectionEl.querySelector('[data-testid="hud-concept"]') as HTMLElement;
    this.visualIdEl = this.hudSectionEl.querySelector('[data-testid="hud-visual-id"]') as HTMLElement;
    this.anchorEl = this.hudSectionEl.querySelector('[data-testid="hud-anchor"]') as HTMLElement;
    this.reasonEl = this.hudSectionEl.querySelector('[data-testid="hud-reason"]') as HTMLElement;
    this.generationErrorEl = this.hudSectionEl.querySelector('[data-testid="hud-generation-error"]') as HTMLElement;

    this.confOverallBar = this.hudSectionEl.querySelector('[data-role="bar-overall"]') as HTMLElement;
    this.confSemanticBar = this.hudSectionEl.querySelector('[data-role="bar-semantic"]') as HTMLElement;
    this.confReferenceBar = this.hudSectionEl.querySelector('[data-role="bar-reference"]') as HTMLElement;
    this.confSpatialBar = this.hudSectionEl.querySelector('[data-role="bar-spatial"]') as HTMLElement;
    this.confOverallVal = this.hudSectionEl.querySelector('[data-role="val-overall"]') as HTMLElement;
    this.confSemanticVal = this.hudSectionEl.querySelector('[data-role="val-semantic"]') as HTMLElement;
    this.confReferenceVal = this.hudSectionEl.querySelector('[data-role="val-reference"]') as HTMLElement;
    this.confSpatialVal = this.hudSectionEl.querySelector('[data-role="val-spatial"]') as HTMLElement;

    // Card 2: Spatial Vision & 3D Controls
    this.anchorsSectionEl = document.createElement('section');
    this.anchorsSectionEl.className = 'doodle-card hud-card';
    this.anchorsSectionEl.dataset.section = 'anchors';
    this.anchorsSectionEl.innerHTML = `
      <div class="card-header">
        <h2 class="card-title">Spatial Anchors &amp; 3D</h2>
        <span class="status-tag" data-role="webcam-badge">Connecting…</span>
      </div>
      <div class="anchor-btn-grid">
        <button type="button" class="doodle-btn doodle-btn--compact is-active" data-testid="anchor-auto">Auto / Center</button>
        <button type="button" class="doodle-btn doodle-btn--compact" data-testid="anchor-hand">On Hand</button>
        <button type="button" class="doodle-btn doodle-btn--compact" data-testid="anchor-pointing">Pointing Target</button>
        <button type="button" class="doodle-btn doodle-btn--compact" data-testid="anchor-desk">On Desk</button>
      </div>
      <div class="vision-gesture-row">
        <span class="gesture-chip" data-role="left-gesture">L Hand: none</span>
        <span class="gesture-chip" data-role="right-gesture">R Hand: none</span>
      </div>
      <div class="vision-utility-row">
        <button type="button" class="doodle-btn doodle-btn--compact" data-role="point-spot-btn">Point at Spot</button>
        <button type="button" class="doodle-btn doodle-btn--compact" data-role="webcam-btn">Webcam Feed</button>
      </div>
      <div class="quick-anim-row" aria-label="Quick 3D Animation Controls">
        <button type="button" class="doodle-btn doodle-btn--compact" data-anim="Make it spin">Spin</button>
        <button type="button" class="doodle-btn doodle-btn--compact" data-anim="Make it bounce">Bounce</button>
        <button type="button" class="doodle-btn doodle-btn--compact" data-anim="Make it orbit">Orbit</button>
        <button type="button" class="doodle-btn doodle-btn--compact" data-anim="Pause the animation">Pause</button>
        <button type="button" class="doodle-btn doodle-btn--compact" data-anim="Resume the animation">Resume</button>
        <button type="button" class="doodle-btn doodle-btn--compact" data-anim="Stop the animation">Stop</button>
      </div>
    `;

    const modes: MirrorAnchorMode[] = ['auto', 'hand', 'pointing', 'desk'];
    for (const mode of modes) {
      const btn = this.anchorsSectionEl.querySelector(`[data-testid="anchor-${mode}"]`) as HTMLButtonElement;
      btn.addEventListener('click', () => this.callbacks.onSelectAnchor(mode));
      this.anchorBtns.set(mode, btn);
    }

    this.leftGestureEl = this.anchorsSectionEl.querySelector('[data-role="left-gesture"]') as HTMLElement;
    this.rightGestureEl = this.anchorsSectionEl.querySelector('[data-role="right-gesture"]') as HTMLElement;
    this.webcamBadgeEl = this.anchorsSectionEl.querySelector('[data-role="webcam-badge"]') as HTMLElement;
    this.webcamBtn = this.anchorsSectionEl.querySelector('[data-role="webcam-btn"]') as HTMLButtonElement;
    this.webcamBtn.addEventListener('click', () => this.callbacks.onToggleWebcam());

    const pointSpotBtn = this.anchorsSectionEl.querySelector('[data-role="point-spot-btn"]') as HTMLButtonElement;
    pointSpotBtn.addEventListener('click', () => this.callbacks.onEnterPointMode());

    this.anchorsSectionEl.querySelectorAll<HTMLButtonElement>('[data-anim]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cmd = btn.dataset.anim;
        if (cmd) this.callbacks.onQuickCommand(cmd);
      });
    });

    // Card 3: Pipeline Timeline
    this.timelineSectionEl = document.createElement('section');
    this.timelineSectionEl.className = 'doodle-card hud-card';
    this.timelineSectionEl.dataset.section = 'timeline';
    this.timelineSectionEl.innerHTML = `
      <div class="card-header">
        <h2 class="card-title">Pipeline Timeline</h2>
        <span class="mono-label">NLP → Fusion</span>
      </div>
      <ul class="timeline-list" data-role="timeline-list">
        <li class="timeline-empty">No commands yet — speak into your mic or summon from the 3D Atlas.</li>
      </ul>
    `;
    this.timelineListEl = this.timelineSectionEl.querySelector('[data-role="timeline-list"]') as HTMLElement;

    // Card 4: Polaroid Snapshot Strip
    this.snapshotsSectionEl = document.createElement('section');
    this.snapshotsSectionEl.className = 'doodle-card hud-card';
    this.snapshotsSectionEl.dataset.section = 'snapshots';
    this.snapshotsSectionEl.innerHTML = `
      <div class="card-header">
        <h2 class="card-title">Pinned Snapshots</h2>
        <span class="mono-label">Mirror + 3D + Doodle</span>
      </div>
      <p class="timeline-empty" data-role="snapshots-empty">Click "Pin Snapshot" to capture the Mirror Stage.</p>
      <div class="snapshots-strip" data-role="snapshots-grid"></div>
    `;
    this.snapshotsGridEl = this.snapshotsSectionEl.querySelector('[data-role="snapshots-grid"]') as HTMLElement;
    this.snapshotsEmptyEl = this.snapshotsSectionEl.querySelector('[data-role="snapshots-empty"]') as HTMLElement;

    this.element.append(
      this.mobileTabsEl,
      this.hudSectionEl,
      this.anchorsSectionEl,
      this.timelineSectionEl,
      this.snapshotsSectionEl
    );
  }

  setMobileTab(tab: HudSubTab): void {
    this.activeMobileTab = tab;
    this.mobileTabsEl.querySelectorAll<HTMLButtonElement>('.hud-mobile-tab').forEach((btn) => {
      const isActive = btn.dataset.subtab === tab;
      btn.classList.toggle('is-active', isActive);
      btn.setAttribute('aria-selected', String(isActive));
    });

    const map: Record<HudSubTab, HTMLElement> = {
      hud: this.hudSectionEl,
      anchors: this.anchorsSectionEl,
      timeline: this.timelineSectionEl,
      snapshots: this.snapshotsSectionEl,
    };
    for (const [key, sec] of Object.entries(map)) {
      sec.classList.toggle('is-mobile-active', key === this.activeMobileTab);
    }
  }

  updateTranscript(update: TranscriptUpdate | BackendTranscriptEvent): void {
    const text = update.text?.trim() ?? '';
    if (!text) {
      this.hasTranscriptText = false;
      this.transcriptTextEl.textContent = this.getIdleTranscriptPrompt();
      this.transcriptBadgeEl.textContent = '[ready]';
      this.transcriptBadgeEl.classList.remove('is-partial');
      return;
    }
    this.hasTranscriptText = true;
    this.transcriptTextEl.textContent = text;
    this.transcriptBadgeEl.textContent = update.is_partial ? '[partial]' : '[final]';
    this.transcriptBadgeEl.classList.toggle('is-partial', update.is_partial);
  }

  updateAudioTelemetry(telemetry: AudioGateTelemetry): void {
    if (this.currentListeningMode !== telemetry.mode) {
      this.currentListeningMode = telemetry.mode;
      if (!this.hasTranscriptText) {
        this.transcriptTextEl.textContent = this.getIdleTranscriptPrompt();
      }
    }
  }

  private getIdleTranscriptPrompt(): string {
    if (this.currentListeningMode === 'wake_word') {
      return 'Say "Mirror" followed by your command…';
    }
    if (this.currentListeningMode === 'push_to_talk') {
      return 'Hold Space or "Hold to Speak" to talk…';
    }
    return 'Listening via Whisper microphone…';
  }

  updateVisionStatus(status: MirrorFeedStatus, event?: NormalizedVisionEvent): void {
    for (const [mode, btn] of this.anchorBtns.entries()) {
      const active = status.anchorMode === mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }
    this.webcamBadgeEl.textContent = status.label;
    this.webcamBtn.textContent = status.webcamActive ? 'Stop Webcam' : 'Webcam Feed';
    this.webcamBtn.classList.toggle('is-active', status.webcamActive);

    if (event) {
      this.leftGestureEl.textContent = `L Hand: ${event.left_hand_gesture}`;
      this.rightGestureEl.textContent = `R Hand: ${event.right_hand_gesture}`;
    }
  }

  updateVisionFromBackend(vision: BackendVisionState, hardware?: BackendHardwareState): void {
    this.lastVisionState = vision;
    for (const [mode, btn] of this.anchorBtns.entries()) {
      const active = vision.anchor_mode === mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }
    this.leftGestureEl.textContent = `L Hand: ${vision.left_hand_gesture || 'none'}`;
    this.rightGestureEl.textContent = `R Hand: ${vision.right_hand_gesture || 'none'}`;
    this.anchorEl.textContent = this.resolveAnchorLabelFromVision(vision);

    if (hardware) {
      this.webcamBadgeEl.textContent = hardware.camera_label;
      this.webcamBtn.textContent = hardware.camera_active ? 'Stop Webcam' : 'Webcam Feed';
      this.webcamBtn.classList.toggle('is-active', hardware.camera_active);
    }
  }

  updateGenerationError(errorText?: string | null): void {
    const cleaned = errorText?.trim() ?? '';
    if (cleaned) {
      this.generationErrorEl.textContent = cleaned;
      this.generationErrorEl.classList.remove('is-hidden');
    } else {
      this.generationErrorEl.textContent = '';
      this.generationErrorEl.classList.add('is-hidden');
    }
  }

  updateFromBackendSnapshot(snapshot: BackendStateSnapshot): void {
    this.updateTranscript(snapshot.transcript);
    this.currentActiveConcept = snapshot.active_concept?.trim() || null;
    this.currentActiveVisualId = snapshot.active_visual_id?.trim() || null;
    this.hasActiveVisual = this.currentActiveConcept !== null;
    this.applyNlpAndPlan(
      snapshot.nlp,
      snapshot.plan,
      this.currentActiveConcept,
      this.currentActiveVisualId
    );
    this.updateGenerationError(snapshot.generation_error);
    this.updateVisionFromBackend(snapshot.vision, snapshot.hardware);
    this.renderTimeline(snapshot.timeline ?? []);
  }

  updateFromBackendPipeline(evt: BackendPipelineEvent): void {
    if (evt.utterance?.trim()) {
      this.transcriptTextEl.textContent = evt.utterance.trim();
      this.transcriptBadgeEl.textContent = '[final]';
      this.transcriptBadgeEl.classList.remove('is-partial');
    }

    if (evt.active_concept !== undefined) {
      this.currentActiveConcept = evt.active_concept?.trim() || null;
    } else if (evt.plan.action === 'REMOVE') {
      this.currentActiveConcept = null;
    } else if (evt.plan.action !== 'NONE') {
      this.currentActiveConcept = evt.plan.concept?.trim() || this.currentActiveConcept;
    }

    if (evt.active_visual_id !== undefined) {
      this.currentActiveVisualId = evt.active_visual_id?.trim() || null;
    } else if (evt.plan.action === 'REMOVE') {
      this.currentActiveVisualId = null;
    } else if (evt.plan.action !== 'NONE') {
      this.currentActiveVisualId = evt.plan.visual_id?.trim() || this.currentActiveVisualId;
    }

    this.hasActiveVisual = this.currentActiveConcept !== null;

    this.applyNlpAndPlan(
      evt.nlp,
      evt.plan,
      this.currentActiveConcept,
      this.currentActiveVisualId
    );

    if (evt.generation_error !== undefined) {
      this.updateGenerationError(evt.generation_error);
    } else if (evt.plan.action === 'CREATE' && this.currentActiveConcept) {
      this.updateGenerationError(null);
    } else if (evt.plan.action === 'REMOVE') {
      this.updateGenerationError(null);
    }

    const fallbackConcept =
      evt.active_concept !== undefined && evt.plan.action !== 'REMOVE'
        ? (evt.active_concept?.trim() || null)
        : (evt.plan.concept ?? null);

    const entry: BackendTimelineEntry = evt.timeline_entry ?? {
      id: evt.plan.event_id,
      timestamp: evt.plan.timestamp,
      action: evt.plan.action,
      intent: evt.nlp.intent || 'casual',
      concept: fallbackConcept,
      utterance: evt.utterance,
      source: evt.parser,
    };
    this.prependTimelineEntry(entry);
  }

  private resolveAnchorLabelFromVision(vision: BackendVisionState): AnchorType {
    if (!this.hasActiveVisual && vision.anchor_mode === 'auto') {
      return 'none';
    }
    if (vision.anchor_mode === 'hand') return 'hand';
    if (vision.anchor_mode === 'pointing') return 'pointing';
    if (vision.anchor_mode === 'desk') return 'world';
    const opp = vision.visual_opportunity;
    if (opp?.available) {
      if (opp.type === 'on_hand') return 'hand';
      if (opp.type === 'pointing_target') return 'pointing';
      return 'world';
    }
    return 'none';
  }

  private applyNlpAndPlan(
    nlp: BackendNlpState,
    plan: VisualPlan | null,
    activeConcept: string | null,
    activeVisualId: string | null
  ): void {
    const intentName = nlp?.intent && nlp.intent !== '—' ? nlp.intent : 'idle';
    const intentConf = Number.isFinite(nlp?.confidence) ? Math.round(nlp.confidence * 100) : 0;
    this.intentEl.textContent = `${intentName} · ${intentConf}%`;

    const ents = nlp?.entities ?? [];
    this.entitiesEl.textContent =
      ents.length > 0 ? ents.map((e) => `${e.name} (${e.status})`).join(', ') : '—';

    const corefs = nlp?.coreference_resolutions ?? [];
    this.corefEl.textContent =
      corefs.length > 0
        ? corefs.map((c) => `${c.text_reference}→${c.resolved_entity}`).join(', ')
        : '—';

    if (plan) {
      this.actionEl.textContent = plan.action;
      this.actionEl.dataset.action = plan.action;
      this.conceptEl.textContent = activeConcept ?? '—';
      this.visualIdEl.textContent = activeVisualId ?? '—';
      if (activeConcept !== null) {
        if (this.lastVisionState?.anchor_locked) {
          this.anchorEl.textContent = this.resolveAnchorLabelFromVision(this.lastVisionState);
        } else if (plan.spatial?.anchor_type && plan.spatial.anchor_type !== 'none') {
          this.anchorEl.textContent = plan.spatial.anchor_type;
        } else {
          this.anchorEl.textContent = this.lastVisionState
            ? this.resolveAnchorLabelFromVision(this.lastVisionState)
            : (plan.spatial?.anchor_type ?? 'none');
        }
      } else {
        this.anchorEl.textContent = this.lastVisionState
          ? this.resolveAnchorLabelFromVision(this.lastVisionState)
          : 'none';
      }
      this.reasonEl.textContent = plan.reason || 'Ready for Whisper voice or Atlas summon.';

      const conf = plan.confidence;
      this.setMeter(this.confOverallBar, this.confOverallVal, conf?.overall ?? 0);
      this.setMeter(this.confSemanticBar, this.confSemanticVal, conf?.semantic ?? 0);
      this.setMeter(this.confReferenceBar, this.confReferenceVal, conf?.reference ?? 0);
      this.setMeter(this.confSpatialBar, this.confSpatialVal, conf?.spatial ?? 0);
    } else {
      this.actionEl.textContent = 'NONE';
      this.actionEl.dataset.action = 'NONE';
      this.conceptEl.textContent = activeConcept ?? '—';
      this.visualIdEl.textContent = activeVisualId ?? '—';
      this.anchorEl.textContent = 'none';
      this.reasonEl.textContent = 'Ready for Whisper voice or Atlas summon.';
      this.setMeter(this.confOverallBar, this.confOverallVal, 0);
      this.setMeter(this.confSemanticBar, this.confSemanticVal, 0);
      this.setMeter(this.confReferenceBar, this.confReferenceVal, 0);
      this.setMeter(this.confSpatialBar, this.confSpatialVal, 0);
    }
  }

  private renderTimeline(entries: BackendTimelineEntry[]): void {
    this.timelineListEl.innerHTML = '';
    if (entries.length === 0) {
      const emptyLi = document.createElement('li');
      emptyLi.className = 'timeline-empty';
      emptyLi.textContent = 'No commands yet — speak into your mic or summon from the 3D Atlas.';
      this.timelineListEl.appendChild(emptyLi);
      return;
    }
    const visible = entries.slice(0, 18);
    for (const entry of visible) {
      this.timelineListEl.appendChild(this.buildTimelineItem(entry));
    }
  }

  private prependTimelineEntry(entry: BackendTimelineEntry): void {
    const emptyEl = this.timelineListEl.querySelector('.timeline-empty');
    if (emptyEl) emptyEl.remove();

    const existing = Array.from(this.timelineListEl.children).find(
      (el) => (el as HTMLElement).dataset.entryId === entry.id
    );
    if (existing) {
      existing.replaceWith(this.buildTimelineItem(entry));
      return;
    }

    this.timelineListEl.prepend(this.buildTimelineItem(entry));
    while (this.timelineListEl.children.length > 18) {
      this.timelineListEl.lastElementChild?.remove();
    }
  }

  private buildTimelineItem(entry: BackendTimelineEntry): HTMLElement {
    const li = document.createElement('li');
    li.className = 'timeline-item';
    li.dataset.entryId = entry.id;
    li.innerHTML = `
      <div class="timeline-row">
        <span class="timeline-action" data-action="${this.escapeHtml(entry.action)}">${this.escapeHtml(entry.action)}</span>
        <span class="timeline-intent">${this.escapeHtml(entry.intent || 'casual')}</span>
        <span class="timeline-concept">${this.escapeHtml(entry.concept ?? '—')}</span>
      </div>
      <div class="timeline-utterance">"${this.escapeHtml(entry.utterance || '')}"</div>
    `;
    return li;
  }

  updatePipelineResult(result: PipelineStepResult): void {
    const { nlpEvent, plan, utterance } = result;
    this.transcriptTextEl.textContent = utterance || '—';
    this.transcriptBadgeEl.textContent = '[final]';
    this.transcriptBadgeEl.classList.remove('is-partial');

    const topAct = nlpEvent?.speaker_activity[0];
    if (topAct) {
      this.intentEl.textContent = `${topAct.intent} · ${Math.round(topAct.confidence * 100)}%`;
    } else {
      this.intentEl.textContent = 'casual · 50%';
    }

    const ents = nlpEvent?.entities ?? [];
    this.entitiesEl.textContent =
      ents.length > 0 ? ents.map((e) => `${e.name} (${e.status})`).join(', ') : '—';

    const corefs = nlpEvent?.coreference_resolutions ?? [];
    this.corefEl.textContent =
      corefs.length > 0
        ? corefs.map((c) => `${c.text_reference}→${c.resolved_entity}`).join(', ')
        : '—';

    this.actionEl.textContent = plan.action;
    this.actionEl.dataset.action = plan.action;
    this.conceptEl.textContent = plan.concept ?? '—';
    this.visualIdEl.textContent = plan.visual_id ?? '—';
    this.anchorEl.textContent = plan.spatial?.anchor_type ?? 'none';
    this.reasonEl.textContent = plan.reason;

    const conf = plan.confidence;
    this.setMeter(this.confOverallBar, this.confOverallVal, conf?.overall ?? 0);
    this.setMeter(this.confSemanticBar, this.confSemanticVal, conf?.semantic ?? 0);
    this.setMeter(this.confReferenceBar, this.confReferenceVal, conf?.reference ?? 0);
    this.setMeter(this.confSpatialBar, this.confSpatialVal, conf?.spatial ?? 0);

    // Prepend timeline item
    const emptyEl = this.timelineListEl.querySelector('.timeline-empty');
    if (emptyEl) emptyEl.remove();

    const li = document.createElement('li');
    li.className = 'timeline-item';
    const intentName = topAct?.intent ?? 'casual';
    li.innerHTML = `
      <div class="timeline-row">
        <span class="timeline-action" data-action="${plan.action}">${plan.action}</span>
        <span class="timeline-intent">${intentName}</span>
        <span class="timeline-concept">${this.escapeHtml(plan.concept ?? '—')}</span>
      </div>
      <div class="timeline-utterance">"${this.escapeHtml(utterance)}"</div>
    `;
    this.timelineListEl.prepend(li);
    while (this.timelineListEl.children.length > 18) {
      this.timelineListEl.lastElementChild?.remove();
    }
  }

  addSnapshot(item: SnapshotItem): void {
    this.snapshotsEmptyEl.style.display = 'none';
    const fig = document.createElement('figure');
    fig.className = 'polaroid-card';
    fig.innerHTML = `
      <img src="${item.dataUrl}" alt="Mirror snapshot: ${this.escapeHtml(item.caption)}" />
      <figcaption>
        <strong>${this.escapeHtml(item.caption)}</strong>
        <span>${this.escapeHtml(item.timestampLabel)}</span>
      </figcaption>
    `;
    this.snapshotsGridEl.prepend(fig);
  }

  private setMeter(barEl: HTMLElement, valEl: HTMLElement, score: number): void {
    const pct = Math.max(0, Math.min(100, Math.round(score * 100)));
    barEl.style.width = `${pct}%`;
    valEl.textContent = `${pct}%`;
  }

  private escapeHtml(str: string): string {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }
}
