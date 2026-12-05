import { after, before, describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { MirrorClient } from '../../src/api/mirrorClient.js';
import { MirrorFeed } from '../../src/mirror/mirrorFeed.js';
import type {
  BackendPipelineEvent,
  BackendStateSnapshot,
  BackendVisionState,
  VisualPlan,
} from '../../src/types/mirror.js';
import { HudPanel } from '../../src/ui/hudPanel.js';

class MockClassList {
  private set = new Set<string>();
  constructor(initial = '') {
    for (const token of initial.split(/\s+/).filter(Boolean)) {
      this.set.add(token);
    }
  }
  add(...tokens: string[]): void {
    for (const t of tokens) if (t) this.set.add(t);
  }
  remove(...tokens: string[]): void {
    for (const t of tokens) this.set.delete(t);
  }
  contains(token: string): boolean {
    return this.set.has(token);
  }
  toggle(token: string, force?: boolean): boolean {
    if (force === true) {
      this.set.add(token);
      return true;
    }
    if (force === false) {
      this.set.delete(token);
      return false;
    }
    if (this.set.has(token)) {
      this.set.delete(token);
      return false;
    }
    this.set.add(token);
    return true;
  }
  toString(): string {
    return Array.from(this.set).join(' ');
  }
}

class MockElement {
  tagName: string;
  children: MockElement[] = [];
  parentNode: MockElement | null = null;
  attributes = new Map<string, string>();
  dataset: Record<string, string> = {};
  style: Record<string, string> = {};
  classList = new MockClassList();
  listeners = new Map<string, Set<(ev: unknown) => void>>();

  // HTMLImageElement properties
  src = '';
  alt = '';
  draggable = true;
  complete = true;
  naturalWidth = 0;
  naturalHeight = 0;
  type = '';

  private _textContent = '';

  constructor(tagName: string) {
    this.tagName = tagName.toUpperCase();
  }

  get className(): string {
    return this.classList.toString();
  }

  set className(val: string) {
    this.classList = new MockClassList(val);
  }

  get textContent(): string {
    return this._textContent;
  }

  set textContent(val: string) {
    this._textContent = val;
  }

  get lastElementChild(): MockElement | null {
    return this.children.length > 0 ? this.children[this.children.length - 1] : null;
  }

  set innerHTML(html: string) {
    this.children = [];
    this._textContent = '';
    if (!html.trim()) return;
    parseHtmlInto(html, this);
  }

  setAttribute(name: string, value: string): void {
    this.attributes.set(name, value);
    if (name === 'class') {
      this.classList = new MockClassList(value);
    } else if (name.startsWith('data-')) {
      const camel = name
        .slice(5)
        .replace(/-([a-z])/g, (_, ch: string) => ch.toUpperCase());
      this.dataset[camel] = value;
    }
  }

  getAttribute(name: string): string | null {
    if (name === 'class') return this.className;
    return this.attributes.get(name) ?? null;
  }

  appendChild<T extends MockElement>(child: T): T {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }

  append(...nodes: MockElement[]): void {
    for (const node of nodes) {
      this.appendChild(node);
    }
  }

  prepend(node: MockElement): void {
    node.parentNode = this;
    this.children.unshift(node);
  }

  remove(): void {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx >= 0) {
      this.parentNode.children.splice(idx, 1);
    }
    this.parentNode = null;
  }

  replaceWith(next: MockElement): void {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx >= 0) {
      next.parentNode = this.parentNode;
      this.parentNode.children[idx] = next;
      this.parentNode = null;
    }
  }

  addEventListener(type: string, cb: (ev: unknown) => void): void {
    let set = this.listeners.get(type);
    if (!set) {
      set = new Set();
      this.listeners.set(type, set);
    }
    set.add(cb);
  }

  removeEventListener(type: string, cb: (ev: unknown) => void): void {
    this.listeners.get(type)?.delete(cb);
  }

  querySelector(selector: string): MockElement | null {
    return this.querySelectorAll(selector)[0] ?? null;
  }

  querySelectorAll(selector: string): MockElement[] {
    const out: MockElement[] = [];
    const visit = (node: MockElement): void => {
      for (const child of node.children) {
        if (matchesSimpleSelector(child, selector)) {
          out.push(child);
        }
        visit(child);
      }
    };
    visit(this);
    return out;
  }
}

function matchesSimpleSelector(el: MockElement, selector: string): boolean {
  const attrEq = selector.match(/^\[([a-zA-Z0-9_-]+)="([^"]*)"\]$/);
  if (attrEq) {
    return el.getAttribute(attrEq[1]) === attrEq[2];
  }
  const attrPresence = selector.match(/^\[([a-zA-Z0-9_-]+)\]$/);
  if (attrPresence) {
    return el.attributes.has(attrPresence[1]);
  }
  if (selector.startsWith('.')) {
    return el.classList.contains(selector.slice(1));
  }
  return el.tagName.toLowerCase() === selector.toLowerCase();
}

function parseHtmlInto(html: string, root: MockElement): void {
  const stack: MockElement[] = [root];
  const tokenRe = /<\/([a-zA-Z0-9-]+)\s*>|<([a-zA-Z0-9-]+)([^>]*)>|([^<]+)/g;
  let match: RegExpExecArray | null;
  while ((match = tokenRe.exec(html)) !== null) {
    const [, closeTag, openTag, rawAttrs, text] = match;
    if (closeTag) {
      if (stack.length > 1) stack.pop();
      continue;
    }
    if (openTag) {
      const el = new MockElement(openTag);
      const attrRe = /([a-zA-Z0-9_-]+)\s*=\s*"([^"]*)"/g;
      let aMatch: RegExpExecArray | null;
      while ((aMatch = attrRe.exec(rawAttrs)) !== null) {
        el.setAttribute(aMatch[1], aMatch[2]);
      }
      stack[stack.length - 1].appendChild(el);
      const selfClosing = rawAttrs.trim().endsWith('/') || openTag.toLowerCase() === 'img';
      if (!selfClosing) {
        stack.push(el);
      }
      continue;
    }
    if (text && stack.length > 0) {
      const cleaned = text.trim();
      if (cleaned) {
        const current = stack[stack.length - 1];
        current.textContent = current.textContent ? `${current.textContent} ${cleaned}` : cleaned;
      }
    }
  }
}

class MockEventSource {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSED = 2;
  static instances: MockEventSource[] = [];

  readonly url: string;
  readyState = MockEventSource.CONNECTING;
  onopen: ((ev: unknown) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  private listeners = new Map<string, Array<(ev: MessageEvent<string>) => void>>();

  constructor(url: string) {
    this.url = url;
    MockEventSource.instances.push(this);
  }

  addEventListener(type: string, cb: (ev: MessageEvent<string>) => void): void {
    const list = this.listeners.get(type) ?? [];
    list.push(cb);
    this.listeners.set(type, list);
  }

  close(): void {
    this.readyState = MockEventSource.CLOSED;
  }

  emitOpen(): void {
    this.readyState = MockEventSource.OPEN;
    this.onopen?.({});
  }

  emitError(closed = false): void {
    if (closed) {
      this.readyState = MockEventSource.CLOSED;
    }
    this.onerror?.({});
  }

  emitEvent(type: string, payload: unknown): void {
    const list = this.listeners.get(type) ?? [];
    const ev = { data: JSON.stringify(payload) } as MessageEvent<string>;
    for (const cb of list) {
      cb(ev);
    }
  }
}

function makePlan(overrides: Partial<VisualPlan> = {}): VisualPlan {
  return {
    event_id: 'evt-1',
    timestamp: 1000,
    action: 'CREATE',
    visual_id: 'vis-1',
    concept: 'saturn',
    representation: { type: '3d', description: 'saturn' },
    semantic_state: null,
    spatial: { anchored: true, anchor_type: 'hand', anchor_id: 'hand' },
    animation: null,
    reason: 'Created visual',
    confidence: { overall: 0.9, semantic: 0.9, reference: 0.9, spatial: 0.9, opportunity: 0.9 },
    ...overrides,
  };
}

function makeVision(overrides: Partial<BackendVisionState> = {}): BackendVisionState {
  return {
    frame_id: 1,
    left_hand_gesture: 'none',
    right_hand_gesture: 'none',
    anchor_mode: 'auto',
    anchor_locked: false,
    pointing_spot: [0.68, 0.44],
    visual_opportunity: { available: false, type: null, bbox: null, center: null, region_label: null },
    ...overrides,
  };
}

function makeSnapshot(overrides: Partial<BackendStateSnapshot> = {}): BackendStateSnapshot {
  return {
    transcript: { text: '', is_partial: false, source: 'whisper', timestamp: 1000 },
    nlp: { intent: 'idle', confidence: 0, entities: [], coreference_resolutions: [], parser: 'none' },
    plan: null,
    active_concept: null,
    active_visual_id: null,
    vision: makeVision(),
    hardware: {
      camera_active: true,
      camera_label: 'Live Camera',
      mic_active: true,
      mic_label: 'Whisper Mic On',
    },
    timeline: [],
    ...overrides,
  };
}

describe('Magic Mirror Frontend State Sync & Stream Resilience', () => {
  const prevDocument = globalThis.document;
  const prevEventSource = globalThis.EventSource;
  const prevFetch = globalThis.fetch;

  before(() => {
    (globalThis as Record<string, unknown>).document = {
      createElement: (tag: string) => new MockElement(tag),
    };
    (globalThis as Record<string, unknown>).EventSource = MockEventSource;
  });

  after(() => {
    (globalThis as Record<string, unknown>).document = prevDocument;
    (globalThis as Record<string, unknown>).EventSource = prevEventSource;
    (globalThis as Record<string, unknown>).fetch = prevFetch;
  });

  it('HudPanel guards hud-concept and hud-visual-id against rejected concepts using active_concept', () => {
    const hud = new HudPanel({
      onSelectAnchor: () => {},
      onQuickCommand: () => {},
      onToggleWebcam: () => {},
      onEnterPointMode: () => {},
    });

    const conceptEl = hud.element.querySelector('[data-testid="hud-concept"]')!;
    const visualIdEl = hud.element.querySelector('[data-testid="hud-visual-id"]')!;
    const actionEl = hud.element.querySelector('[data-testid="hud-action"]')!;

    // 1. Rejected concept while idle: plan.concept is bogus, active_concept is explicitly null
    const rejectedEvent: BackendPipelineEvent = {
      utterance: 'Show me uhhh',
      parser: 'semantic',
      nlp: { intent: 'demonstrating', confidence: 0.7, entities: [], coreference_resolutions: [], parser: 'semantic' },
      plan: makePlan({ action: 'CREATE', concept: 'uhhh', visual_id: 'vis-bad' }),
      active_concept: null,
      active_visual_id: null,
    };
    hud.updateFromBackendPipeline(rejectedEvent);
    assert.equal(actionEl.textContent, 'CREATE');
    assert.equal(conceptEl.textContent, '—');
    assert.equal(visualIdEl.textContent, '—');

    // 2. Valid creation sets concept & visual_id
    hud.updateFromBackendPipeline({
      utterance: 'Show me saturn',
      parser: 'deterministic',
      nlp: { intent: 'demonstrating', confidence: 0.95, entities: [], coreference_resolutions: [], parser: 'deterministic' },
      plan: makePlan({ action: 'CREATE', concept: 'saturn', visual_id: 'vis-saturn' }),
      active_concept: 'saturn',
      active_visual_id: 'vis-saturn',
    });
    assert.equal(conceptEl.textContent, 'saturn');
    assert.equal(visualIdEl.textContent, 'vis-saturn');

    // 3. Rejected new concept while saturn is still active keeps saturn, never shows rejected concept
    hud.updateFromBackendPipeline({
      utterance: 'Show me blargh',
      parser: 'semantic',
      nlp: { intent: 'demonstrating', confidence: 0.6, entities: [], coreference_resolutions: [], parser: 'semantic' },
      plan: makePlan({ action: 'CREATE', concept: 'blargh', visual_id: 'vis-bad-2' }),
      active_concept: 'saturn',
      active_visual_id: 'vis-saturn',
    });
    assert.equal(conceptEl.textContent, 'saturn');
    assert.equal(visualIdEl.textContent, 'vis-saturn');

    // 4. Snapshot with active_concept: null also suppresses stale/rejected plan.concept
    hud.updateFromBackendSnapshot(
      makeSnapshot({
        plan: makePlan({ action: 'CREATE', concept: 'rejected_thing', visual_id: 'vis-nope' }),
        active_concept: null,
        active_visual_id: null,
      })
    );
    assert.equal(conceptEl.textContent, '—');
    assert.equal(visualIdEl.textContent, '—');

    // 5. Legacy pipeline payload without active_concept falls back to plan.concept and clears on REMOVE
    hud.updateFromBackendPipeline({
      utterance: 'Show me dog',
      parser: 'deterministic',
      nlp: { intent: 'demonstrating', confidence: 0.9, entities: [], coreference_resolutions: [], parser: 'deterministic' },
      plan: makePlan({ action: 'CREATE', concept: 'dog', visual_id: 'vis-dog' }),
    });
    assert.equal(conceptEl.textContent, 'dog');
    assert.equal(visualIdEl.textContent, 'vis-dog');

    hud.updateFromBackendPipeline({
      utterance: 'Remove it',
      parser: 'deterministic',
      nlp: { intent: 'instructing', confidence: 0.9, entities: [], coreference_resolutions: [], parser: 'deterministic' },
      plan: makePlan({ action: 'REMOVE', concept: 'dog', visual_id: 'vis-dog' }),
    });
    assert.equal(conceptEl.textContent, '—');
    assert.equal(visualIdEl.textContent, '—');
  });

  it('HudPanel.updateVisionFromBackend syncs hud-anchor per idle/active precedence, anchor buttons, and hand chips', () => {
    const hud = new HudPanel({
      onSelectAnchor: () => {},
      onQuickCommand: () => {},
      onToggleWebcam: () => {},
      onEnterPointMode: () => {},
    });

    const anchorEl = hud.element.querySelector('[data-testid="hud-anchor"]')!;
    const leftChip = hud.element.querySelector('[data-role="left-gesture"]')!;
    const rightChip = hud.element.querySelector('[data-role="right-gesture"]')!;
    const autoBtn = hud.element.querySelector('[data-testid="anchor-auto"]')!;
    const handBtn = hud.element.querySelector('[data-testid="anchor-hand"]')!;
    const deskBtn = hud.element.querySelector('[data-testid="anchor-desk"]')!;

    // Idle + anchor_mode === 'auto' keeps hud-anchor at 'none' even when hand opportunity is available
    hud.updateFromBackendSnapshot(makeSnapshot({ active_concept: null, active_visual_id: null }));
    hud.updateVisionFromBackend(
      makeVision({
        anchor_mode: 'auto',
        left_hand_gesture: 'raised_hand',
        right_hand_gesture: 'none',
        visual_opportunity: { available: true, type: 'on_hand' },
      })
    );
    assert.equal(anchorEl.textContent, 'none');
    assert.equal(leftChip.textContent, 'L Hand: raised_hand');
    assert.equal(rightChip.textContent, 'R Hand: none');
    assert.equal(autoBtn.classList.contains('is-active'), true);

    // Idle + explicit anchor_mode !== 'auto' still reflects explicit pin ('desk' -> 'world', 'hand' -> 'hand', 'pointing' -> 'pointing')
    hud.updateVisionFromBackend(makeVision({ anchor_mode: 'desk' }));
    assert.equal(anchorEl.textContent, 'world');
    assert.equal(deskBtn.classList.contains('is-active'), true);
    assert.equal(autoBtn.classList.contains('is-active'), false);

    hud.updateVisionFromBackend(makeVision({ anchor_mode: 'hand', right_hand_gesture: 'pointing' }));
    assert.equal(anchorEl.textContent, 'hand');
    assert.equal(handBtn.classList.contains('is-active'), true);
    assert.equal(rightChip.textContent, 'R Hand: pointing');

    hud.updateVisionFromBackend(makeVision({ anchor_mode: 'pointing' }));
    assert.equal(anchorEl.textContent, 'pointing');

    // Active visual present: 'auto' maps live visual_opportunity types accurately
    hud.updateFromBackendPipeline({
      utterance: 'Show me saturn',
      parser: 'deterministic',
      nlp: { intent: 'demonstrating', confidence: 0.95, entities: [], coreference_resolutions: [], parser: 'deterministic' },
      plan: makePlan({ action: 'CREATE', concept: 'saturn', visual_id: 'vis-saturn' }),
      active_concept: 'saturn',
      active_visual_id: 'vis-saturn',
    });

    hud.updateVisionFromBackend(
      makeVision({ anchor_mode: 'auto', visual_opportunity: { available: true, type: 'on_hand' } })
    );
    assert.equal(anchorEl.textContent, 'hand');

    hud.updateVisionFromBackend(
      makeVision({ anchor_mode: 'auto', visual_opportunity: { available: true, type: 'pointing_target' } })
    );
    assert.equal(anchorEl.textContent, 'pointing');

    hud.updateVisionFromBackend(
      makeVision({ anchor_mode: 'auto', visual_opportunity: { available: true, type: 'in_front_of_person' } })
    );
    assert.equal(anchorEl.textContent, 'world');

    hud.updateVisionFromBackend(
      makeVision({ anchor_mode: 'auto', visual_opportunity: { available: false, type: null } })
    );
    assert.equal(anchorEl.textContent, 'none');

    hud.updateVisionFromBackend(makeVision({ anchor_mode: 'desk' }));
    assert.equal(anchorEl.textContent, 'world');

    // Removing visual returns 'auto' to idle 'none'
    hud.updateFromBackendPipeline({
      utterance: 'Remove it',
      parser: 'deterministic',
      nlp: { intent: 'instructing', confidence: 0.95, entities: [], coreference_resolutions: [], parser: 'deterministic' },
      plan: makePlan({ action: 'REMOVE', concept: 'saturn', visual_id: 'vis-saturn' }),
      active_concept: null,
      active_visual_id: null,
    });
    hud.updateVisionFromBackend(
      makeVision({ anchor_mode: 'auto', visual_opportunity: { available: true, type: 'on_hand' } })
    );
    assert.equal(anchorEl.textContent, 'none');
  });

  it('HudPanel.applyNlpAndPlan preserves live/pinned vision anchor on non-anchor ANIMATE pipeline updates', () => {
    const hud = new HudPanel({
      onSelectAnchor: () => {},
      onQuickCommand: () => {},
      onToggleWebcam: () => {},
      onEnterPointMode: () => {},
    });

    const anchorEl = hud.element.querySelector('[data-testid="hud-anchor"]')!;

    // 1. Pinned pointing anchor (anchor_locked: true) is preserved on ANIMATE with spatial.anchor_type === 'none'
    hud.updateFromBackendPipeline({
      utterance: 'Show me saturn',
      parser: 'deterministic',
      nlp: { intent: 'demonstrating', confidence: 0.95, entities: [], coreference_resolutions: [], parser: 'deterministic' },
      plan: makePlan({
        action: 'CREATE',
        concept: 'saturn',
        visual_id: 'vis-saturn',
        spatial: { anchored: true, anchor_type: 'pointing', anchor_id: 'pointing' },
      }),
      active_concept: 'saturn',
      active_visual_id: 'vis-saturn',
    });
    hud.updateVisionFromBackend(
      makeVision({ anchor_mode: 'pointing', anchor_locked: true })
    );
    assert.equal(anchorEl.textContent, 'pointing');

    hud.updateFromBackendPipeline({
      utterance: 'Make it spin',
      parser: 'deterministic',
      nlp: { intent: 'instructing', confidence: 0.92, entities: [], coreference_resolutions: [], parser: 'deterministic' },
      plan: makePlan({
        action: 'ANIMATE',
        concept: 'saturn',
        visual_id: 'vis-saturn',
        spatial: { anchored: false, anchor_type: 'none', anchor_id: null },
        animation: { type: 'spin', speed: 1 },
      }),
      active_concept: 'saturn',
      active_visual_id: 'vis-saturn',
    });
    assert.equal(anchorEl.textContent, 'pointing');

    // 2. Auto anchor with live in_front_of_person opportunity falls back to 'world' on ANIMATE with anchor_type === 'none'
    hud.updateVisionFromBackend(
      makeVision({
        anchor_mode: 'auto',
        anchor_locked: false,
        visual_opportunity: { available: true, type: 'in_front_of_person' },
      })
    );
    assert.equal(anchorEl.textContent, 'world');

    hud.updateFromBackendPipeline({
      utterance: 'Make it spin',
      parser: 'deterministic',
      nlp: { intent: 'instructing', confidence: 0.92, entities: [], coreference_resolutions: [], parser: 'deterministic' },
      plan: makePlan({
        action: 'ANIMATE',
        concept: 'saturn',
        visual_id: 'vis-saturn',
        spatial: { anchored: false, anchor_type: 'none', anchor_id: null },
        animation: { type: 'spin', speed: 1 },
      }),
      active_concept: 'saturn',
      active_visual_id: 'vis-saturn',
    });
    assert.equal(anchorEl.textContent, 'world');
  });

  it('MirrorFeed.ensureStreaming recovers stalled streams without flickering healthy streams', () => {
    const container = new MockElement('div') as unknown as HTMLElement;
    const feed = new MirrorFeed(container);
    const img = feed.img as unknown as MockElement;
    const badge = (container as unknown as MockElement).querySelector('[data-testid="opportunity-badge"]')!;

    assert.equal(img.src, '/api/video/stream');

    // Paused / not yet active: ensureStreaming must not reconnect
    feed.ensureStreaming();
    assert.equal(img.src, '/api/video/stream');

    // Initial hardware active with already-healthy naturalWidth > 0: no flicker
    img.naturalWidth = 1280;
    img.naturalHeight = 720;
    feed.updateFromBackend(undefined, {
      camera_active: true,
      camera_label: 'Live Camera',
      mic_active: true,
      mic_label: 'Whisper Mic On',
    });
    assert.equal(img.src, '/api/video/stream');

    feed.ensureStreaming();
    assert.equal(img.src, '/api/video/stream');

    // Simulate stalled stream after switching back to mirror tab (naturalWidth === 0)
    img.naturalWidth = 0;
    img.naturalHeight = 0;
    feed.ensureStreaming();
    assert.match(img.src, /^\/api\/video\/stream\?t=\d+$/);

    // Concept badge hides on null and displays formatted text when active
    feed.setActiveConcept('water molecule');
    assert.equal(badge.textContent, 'Water Molecule');
    assert.equal(badge.classList.contains('is-hidden'), false);
    feed.setActiveConcept(null);
    assert.equal(badge.textContent, '');
    assert.equal(badge.classList.contains('is-hidden'), true);

    feed.destroy();
  });

  it('MirrorClient resyncs /api/state on EventSource reconnect and propagates active_concept on pipeline events', async () => {
    MockEventSource.instances = [];
    let fetchCount = 0;
    let nextSnapshot = makeSnapshot({ active_concept: null, active_visual_id: null });

    (globalThis as Record<string, unknown>).fetch = async () => {
      fetchCount += 1;
      return {
        ok: true,
        status: 200,
        json: async () => nextSnapshot,
      } as unknown as Response;
    };

    const snapshots: BackendStateSnapshot[] = [];
    const pipelineEvents: BackendPipelineEvent[] = [];
    const client = new MirrorClient({
      onSnapshot: (s) => snapshots.push(s),
      onPipeline: (p) => pipelineEvents.push(p),
    });

    client.connect();
    await new Promise((r) => setTimeout(r, 0));

    assert.equal(fetchCount, 1);
    assert.equal(snapshots.length, 1);
    assert.equal(MockEventSource.instances.length, 1);

    const es = MockEventSource.instances[0];
    // Initial onopen does not double-fetch
    es.emitOpen();
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(fetchCount, 1);

    // Pipeline event with rejected concept (active_concept: null) keeps latestState.active_concept === null
    es.emitEvent('pipeline', {
      utterance: 'Show me noise',
      parser: 'semantic',
      nlp: { intent: 'demonstrating', confidence: 0.7, entities: [], coreference_resolutions: [], parser: 'semantic' },
      plan: makePlan({ action: 'CREATE', concept: 'noise', visual_id: 'vis-noise' }),
      active_concept: null,
      active_visual_id: null,
    });
    assert.equal(pipelineEvents.length, 1);
    assert.equal(pipelineEvents[0].active_concept, null);
    assert.equal(client.getLatestState()?.active_concept, null);

    // Transient disconnect followed by native EventSource reconnect triggers /api/state resync
    nextSnapshot = makeSnapshot({
      active_concept: 'saturn',
      active_visual_id: 'vis-saturn',
    });
    es.emitError(false);
    assert.equal(client.isConnected(), false);
    es.emitOpen();
    await new Promise((r) => setTimeout(r, 0));

    assert.equal(client.isConnected(), true);
    assert.equal(fetchCount, 2);
    assert.equal(snapshots.length, 2);
    assert.equal(client.getLatestState()?.active_concept, 'saturn');

    client.disconnect();
  });

  it('MirrorClient prevents late postControl responses and out-of-order SSE vision events from overwriting newer vision state', async () => {
    MockEventSource.instances = [];

    const initialSnapshot = makeSnapshot({
      active_concept: 'saturn',
      active_visual_id: 'vis-saturn',
      vision: makeVision({
        seq: 1,
        frame_id: 1,
        anchor_mode: 'pointing',
        anchor_locked: true,
        visual_opportunity: { available: false, type: null, bbox: null, center: null, region_label: null },
      }),
    });

    const staleControlResponseSnapshot = makeSnapshot({
      active_concept: 'saturn',
      active_visual_id: 'vis-saturn',
      vision: makeVision({
        seq: 2,
        frame_id: 1,
        anchor_mode: 'auto',
        anchor_locked: false,
        visual_opportunity: { available: false, type: null, bbox: null, center: null, region_label: null },
      }),
    });

    const newerSseVision = makeVision({
      seq: 3,
      frame_id: 2,
      anchor_mode: 'auto',
      anchor_locked: false,
      visual_opportunity: { available: true, type: 'in_front_of_person', bbox: null, center: [0.5, 0.5], region_label: 'world' },
    });

    let resolveAnchorPost: ((value: Response) => void) | null = null;
    (globalThis as Record<string, unknown>).fetch = async (url: string, init?: RequestInit) => {
      if (url === '/api/state') {
        return {
          ok: true,
          status: 200,
          json: async () => initialSnapshot,
        } as unknown as Response;
      }
      if (url === '/api/mirror/anchor' && init?.method === 'POST') {
        return await new Promise<Response>((resolve) => {
          resolveAnchorPost = resolve;
        });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const snapshots: BackendStateSnapshot[] = [];
    const visions: BackendVisionState[] = [];
    const client = new MirrorClient({
      onSnapshot: (s) => snapshots.push(s),
      onVision: (v) => visions.push(v),
    });

    client.connect();
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(snapshots.length, 1);

    const es = MockEventSource.instances[0];
    es.emitOpen();

    // Start setAnchor('auto') HTTP request, which will resolve AFTER a newer SSE vision event arrives
    const anchorPromise = client.setAnchor('auto');

    // Newer SSE vision event (seq: 3) arrives first
    es.emitEvent('vision', newerSseVision);
    assert.equal(visions.length, 1);
    assert.equal(client.getLatestState()?.vision.seq, 3);
    assert.equal(client.getLatestState()?.vision.visual_opportunity.type, 'in_front_of_person');

    // Out-of-order stale SSE vision event (seq: 1) is ignored
    es.emitEvent('vision', initialSnapshot.vision);
    assert.equal(visions.length, 1);
    assert.equal(client.getLatestState()?.vision.seq, 3);

    // Now the late HTTP POST response resolves with stale vision (seq: 2)
    assert.ok(resolveAnchorPost !== null);
    resolveAnchorPost!({
      ok: true,
      status: 200,
      json: async () => ({ ok: true, state: staleControlResponseSnapshot }),
    } as unknown as Response);
    await anchorPromise;

    // latestState.vision and emitted snapshot keep the newer seq: 3 vision instead of regressing to seq: 2
    assert.equal(snapshots.length, 2);
    assert.equal(snapshots[1].vision.seq, 3);
    assert.equal(snapshots[1].vision.visual_opportunity.type, 'in_front_of_person');
    assert.equal(client.getLatestState()?.vision.seq, 3);
    assert.equal(client.getLatestState()?.vision.visual_opportunity.type, 'in_front_of_person');

    client.disconnect();
  });
});
